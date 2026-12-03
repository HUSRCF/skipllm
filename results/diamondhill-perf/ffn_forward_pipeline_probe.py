"""Measure sequence tiling across Gate/Up, SwiGLU and Down on DiamondHill."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from native_reader_wave64_swiglu import swiglu_forward
from rocblas_gemm_scan import Rocblas
from vocab_lt_scan import Gemm


def padded_weight(outputs, width, hidden):
    weight = torch.empty_strided((width, outputs), (1, width + 64), device=hidden.device, dtype=hidden.dtype)
    return weight.normal_(std=.02)


def activate(projected, active):
    count = active.numel()
    swiglu_forward[(count // 2048,)](projected, active, count, 2048, 2048, num_warps=8)


def error(output, reference):
    exact = torch.equal(output.view(torch.int16), reference.view(torch.int16))
    delta = output.float() - reference.float()
    return dict(exact=exact, relative_l2=float(delta.norm() / reference.float().norm()))


def build_projections(hidden, gate, down, packed, active, output, rows):
    return [
        (
            Gemm("gate-up", x, gate, gu, True, False),
            Gemm("down", a, down, y, True, False),
        )
        for x, gu, a, y in zip(*(t.split(rows) for t in (hidden, packed, active, output)))
    ]


def capture(run):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        run()
    return graph


def measure(rows, table, reverse, graph_replay):
    hidden = torch.randn((rows, 768), device="cuda", dtype=torch.bfloat16)
    packed = hidden.new_empty((rows, 4096))
    active = hidden.new_empty((rows, 2048))
    output = torch.empty_like(hidden)
    gate, down = padded_weight(4096, 768, hidden), padded_weight(768, 2048, hidden)
    full_gate, full_down = build_projections(hidden, gate, down, packed, active, output, rows)[0]

    def torch_mm(shape):
        torch.mm(shape.left, shape.right, out=shape.out)

    def baseline():
        torch_mm(full_gate)
        activate(packed, active)
        torch_mm(full_down)

    before = time_operator(baseline)
    reference = [t.clone() for t in (packed, active, output)]
    reference_fp32 = (check_fp32(packed, hidden, gate), check_fp32(output, active, down))
    control_graph = capture(baseline) if graph_replay else None
    graph_baseline_us = [time_operator(control_graph.replay)] if control_graph else []
    blas = Rocblas(32)
    consumer = torch.cuda.Stream()
    producer = torch.cuda.current_stream()
    with torch.cuda.stream(consumer):
        side_blas = Rocblas(32)

    def index(shape):
        return int(table[shape.signature()[:2]].removeprefix("Gemm_Rocblas_"))

    indices = (index(full_gate), index(full_down))
    chunks = [size for size in (512, 1024, 2048, 4096, 8192, 16384) if rows % size == 0]
    if graph_replay:
        chunks = [size for size in chunks if size >= 8192]
    candidates = []
    try:
        for size in reversed(chunks) if reverse else chunks:
            arms = build_projections(hidden, gate, down, packed, active, output, size)
            events = [torch.cuda.Event() for _ in arms]
            replay = [tuple(blas.args(arm) for arm in pair) for pair in arms]
            side_down = [side_blas.args(down_arm) for _, down_arm in arms]
            same_solutions = all(algorithm in blas.solutions(call) for algorithm, call in zip(indices, replay[0]))

            def pieces(schedule, backend):
                asynchronous = schedule in ("overlap", "overlap-activate")
                for i, (gate_arm, down_arm) in enumerate(arms):
                    if backend == "reference-index":
                        calls = replay[i]
                        blas.check(blas.launch(calls[0], indices[0]))
                    else:
                        torch_mm(gate_arm)
                    if schedule == "project-then-finish":
                        continue
                    if asynchronous:
                        events[i].record(producer)
                        with torch.cuda.stream(consumer):
                            consumer.wait_event(events[i])
                            activate(gate_arm.out, down_arm.left)
                            if schedule == "overlap":
                                if backend == "reference-index":
                                    side_blas.check(side_blas.launch(side_down[i], indices[1]))
                                else:
                                    torch_mm(down_arm)
                    else:
                        activate(gate_arm.out, down_arm.left)
                        if schedule == "streamed":
                            if backend == "reference-index":
                                blas.check(blas.launch(calls[1], indices[1]))
                            else:
                                torch_mm(down_arm)
                if schedule == "project-then-finish":
                    activate(packed, active)
                if asynchronous:
                    producer.wait_stream(consumer)
                if schedule in ("project-then-finish", "activate-early", "overlap-activate"):
                    torch_mm(full_down)

            configs = [("torch", mode) for mode in (
                "project-then-finish", "activate-early", "streamed", "overlap", "overlap-activate",
            )]
            if same_solutions:
                configs.extend(("reference-index", mode) for mode in (
                    "activate-early", "streamed", "overlap", "overlap-activate",
                ))
            if graph_replay:
                configs = [(backend, mode) for backend, mode in configs if backend == "reference-index"]
            for backend, schedule in configs[::-1] if reverse else configs:
                if schedule in ("overlap", "overlap-activate"):
                    consumer.wait_stream(producer)
                elapsed = time_operator(lambda: pieces(schedule, backend))
                result = dict(
                    rows_per_chunk=size, backend=backend, schedule=schedule, us=elapsed,
                    gate_up=error(packed, reference[0]), swiglu=error(active, reference[1]),
                    down=error(output, reference[2]),
                    gate_up_sample_fp32_l2=check_fp32(packed, hidden, gate),
                    down_sample_fp32_l2=check_fp32(output, active, down),
                )
                candidates.append(result)
                if graph_replay:
                    def schedule_in_graph():
                        if schedule in ("overlap", "overlap-activate"):
                            consumer.wait_stream(producer)
                        pieces(schedule, backend)

                    graph = capture(schedule_in_graph)
                    result["graph_us"] = time_operator(graph.replay)
                    result["graph_exact"] = all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                                                for a, b in zip((packed, active, output), reference))
                print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        side_blas.close()
        blas.close()
    if control_graph:
        graph_baseline_us.append(time_operator(control_graph.replay))
    return dict(rows=rows, baseline_us=[before, time_operator(baseline)], candidates=candidates,
                graph_baseline_us=graph_baseline_us,
                baseline_fp32_sample_l2=reference_fp32, rocblas=blas.path,
                torch=torch.__version__, hip=torch.version.hip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Could not load {args.table}")
    with args.table.open(newline="") as source:
        entries = {tuple(row[:2]): row[2] for row in csv.reader(source)}
    stream = torch.cuda.Stream()
    with torch.inference_mode(), torch.cuda.stream(stream):
        result = measure(args.rows, entries, args.reverse, args.graph)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

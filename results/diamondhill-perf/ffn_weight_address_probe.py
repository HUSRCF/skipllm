"""Test gfx90a Gate/Up weight pitch and allocation phase with one fixed solution."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from rocblas_gemm_scan import Rocblas
from vocab_lt_scan import Gemm


def measure(rows, tuning, reverse):
    hidden = torch.randn((rows, 768), device="cuda", dtype=torch.bfloat16)
    original = hidden.new_empty((4096, 768)).normal_(std=.02)
    output = hidden.new_empty((rows, 4096))
    storage = hidden.new_empty(4096 * 896 + 128 * 1024)

    def weight_view(pad, offset):
        return storage.as_strided(original.shape, (768 + pad, 1), offset)

    baseline_shape = Gemm("gate-up", hidden, weight_view(64, 0).T, output, True, False)
    configured = tuning[baseline_shape.signature()[:2]]
    index = int(configured.removeprefix("Gemm_Rocblas_"))
    baseline_shape.right.T.copy_(original)
    torch.mm(hidden, baseline_shape.right, out=output)
    reference = output.clone()
    baseline_fp32 = check_fp32(output, hidden, baseline_shape.right)
    blas = Rocblas(32)

    def prepare(pad, offset):
        matrix = weight_view(pad, offset)
        matrix.copy_(original)
        args = blas.args(Gemm("gate-up", hidden, matrix.T, output, True, False))
        return matrix, args

    def run(pad, offset):
        matrix, args = prepare(pad, offset)
        status = blas.launch(args, index)
        entry = dict(pad=pad, offset_bytes=2 * offset, status=status,
                     weight_ptr_mod_2m=matrix.data_ptr() % (2 * 2**20))
        if status == 0:
            entry.update(us=time_operator(lambda: blas.check(blas.launch(args, index))),
                         exact=torch.equal(reference.view(torch.int16), output.view(torch.int16)),
                         sampled_fp32_relative_l2=check_fp32(output, hidden, matrix.T, limit=None))
        return entry

    # All input vectors are still aligned to at least 16 bytes.
    pitches = (8, 16, 24, 32, 40, 48, 56, 72, 80, 88, 96, 104, 112, 120, 128)
    offsets = (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
    configs = [(pad, 0) for pad in pitches] + [(64, offset) for offset in offsets]
    try:
        baseline0 = run(64, 0)
        assert baseline0.get("exact"), baseline0
        candidates = []
        for config in configs[::-1] if reverse else configs:
            record = run(*config)
            candidates.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
        baseline1 = run(64, 0)
        exact_order = sorted((r for r in candidates if r.get("exact")), key=lambda r: r["us"])
        finalists = []
        top_pitch = [r for r in exact_order if r["offset_bytes"] == 0][:2]
        top_phase = [r for r in exact_order if r["pad"] == 64][:2]
        for record in (*top_pitch, *top_phase):
            pad, offset = record["pad"], record["offset_bytes"] // 2
            before = run(64, 0)
            first, second = run(pad, offset), run(pad, offset)
            after = run(64, 0)
            finalists.append(dict(baseline_us=[before["us"], after["us"]], readings=[first, second]))
        return dict(rows=rows, solution=index, rocblas=blas.path,
                    baseline=[baseline0, baseline1], baseline_fp32=baseline_fp32,
                    candidates=candidates, finalists=finalists)
    finally:
        blas.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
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
    with torch.inference_mode():
        result = measure(args.rows, entries, args.reverse)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

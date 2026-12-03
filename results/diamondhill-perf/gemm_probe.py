"""Tune BF16 projection GEMMs at the actual Native Reader and Qwen shapes."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
from torch.cuda import tunable
from torch.nn import functional as F

from native_reader_training_bench import configure_tunable


def time_operator(kernel):
    for _ in range(3):
        kernel()
    torch.cuda.synchronize()
    readings = []
    for _ in range(3):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(8):
            kernel()
        end.record()
        end.synchronize()
        readings.append(start.elapsed_time(end) * 1000 / 8)
    return statistics.median(readings)


def check_fp32(output, left, right, *, limit=.005):
    rows = torch.linspace(0, output.size(0) - 1, 31, device=output.device).long()
    cols = torch.linspace(0, output.size(1) - 1, 31, device=output.device).long()
    reference = left[rows].float() @ right[:, cols].float()
    error = float((output[rows[:, None], cols].float() - reference).norm() / reference.norm())
    if limit is not None and not error < limit:
        raise ValueError(f"GEMM differs from FP32 by {error}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tuning", type=Path, required=True)
    parser.add_argument("--workload", choices=("native", "ffn32", "web", "qwen-vocab"), required=True)
    parser.add_argument("--web-tokens", type=int, default=49152)
    parser.add_argument("--base-table", type=Path)
    parser.add_argument("--directions", nargs="+", choices=("forward", "dx", "dw"),
                        default=("forward", "dx", "dw"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError("Select one ROCm GCD")
    if args.workload == "web" and args.web_tokens < 1:
        parser.error("--web-tokens must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    configure_tunable(args)
    if args.base_table is not None and not tunable.read_file(str(args.base_table)):
        raise ValueError(f"Cannot load {args.base_table}")
    if args.workload in ("ffn32", "web"):
        tunable.set_max_tuning_duration(1)
        tunable.set_max_tuning_iterations(4)
        tunable.set_rotating_buffer_size(0)
    if args.workload == "web":
        tunable.tuning_enable(True)
    online = tunable.tuning_is_enabled()
    shapes = (("qwen-vocab", 4096, 1024, 248320),) if args.workload == "qwen-vocab" else (
        ("query", 16384, 768, 768), ("gate-up", 16384, 768, 4096), ("down", 16384, 2048, 768),
    )
    if args.workload == "ffn32":
        shapes = (("gate-up", 32768, 768, 4096), ("down", 32768, 2048, 768))
    elif args.workload == "web":
        shapes = tuple((name, args.web_tokens, width, output) for name, width, output in
                       (("query", 768, 768), ("kv", 768, 384), ("gate-up", 768, 4096), ("down", 2048, 768)))
    records = []
    for name, tokens, width, outputs in shapes:
        inputs = torch.randn((tokens, width), dtype=torch.bfloat16, device="cuda")
        weight = torch.randn((outputs, width), dtype=torch.bfloat16, device="cuda")
        grad = torch.randn((tokens, outputs), dtype=torch.bfloat16, device="cuda") * .01
        kernels = {"forward": (lambda: F.linear(inputs, weight), inputs, weight.T),
                   "dx": (lambda: grad @ weight, grad, weight),
                   "dw": (lambda: grad.T @ inputs, grad.T, inputs)}
        for direction in dict.fromkeys(args.directions):
            kernel, left, right = kernels[direction]
            print(f"Measuring {name} {direction}", flush=True)
            tunable.enable(False)
            reference = kernel()
            base = time_operator(kernel)
            tunable.enable(True)
            tunable.tuning_enable(online)
            print(f"Selecting {name} {direction} solution", flush=True)
            candidate = kernel()
            tunable.tuning_enable(False)
            delta = torch.zeros((), device=inputs.device)
            norm = torch.zeros_like(delta)
            for before, after in zip(reference.flatten().split(2**23),
                                     candidate.flatten().split(2**23), strict=True):
                base_part, part = before.float(), after.float()
                delta += (base_part - part).square().sum()
                norm += base_part.square().sum()
            error = float((delta / norm).sqrt())
            if not error < .015:
                raise ValueError(f"{name} {direction} changes GEMM output, relative L2 {error}")
            tuned = time_operator(kernel)
            row = dict(shape=name, dimensions=(tokens, width, outputs), direction=direction,
                       baseline_us=base, tuned_us=tuned, relative_l2=error)
            if args.workload in ("ffn32", "web"):
                row.update(baseline_fp32_relative_l2=check_fp32(reference, left, right),
                           tuned_fp32_relative_l2=check_fp32(candidate, left, right))
            records.append(row)
            print(json.dumps(row), flush=True)
            del reference, candidate
            args.out.write_text(json.dumps(dict(torch=str(torch.__version__), hip=torch.version.hip,
                                               tuning=str(args.tuning), rows=records), indent=2) + "\n")
            if args.workload == "web" and online:
                # Preserve completed shapes if a later search reaches its time limit.
                temporary = args.tuning.with_suffix(args.tuning.suffix + ".tmp")
                with temporary.open("w", newline="") as stream:
                    writer = csv.writer(stream, lineterminator="\n")
                    writer.writerows(("Validator", *row) for row in tunable.get_validators())
                    writer.writerows(tunable.get_results())
                temporary.replace(args.tuning)


if __name__ == "__main__":
    main()

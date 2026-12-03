"""Tune FineWeb vocabulary GEMMs with the training graph's physical logits stride."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator


def check_output(output, left, right):
    row_ids = torch.linspace(0, output.size(0) - 1, 41, device=output.device).long()
    col_ids = torch.linspace(0, output.size(1) - 1, 41, device=output.device).long()
    sample = output[row_ids[:, None], col_ids]
    reference = left[row_ids].float() @ right[:, col_ids].float()
    error = float((sample.float() - reference).norm() / reference.norm())
    if not error < .005:
        raise ValueError(f"GEMM differs from FP32 by {error:.6g}")
    return error


def probe(tokens, width, vocab, stride, padded, directions, quick):
    actual_vocab = stride if padded else vocab
    hidden = torch.randn((tokens, width), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((actual_vocab, width), device="cuda", dtype=torch.bfloat16) * .02
    logits = torch.empty_strided((tokens, actual_vocab), (stride, 1), device="cuda", dtype=torch.bfloat16)
    dlogits = torch.empty_like(logits, memory_format=torch.contiguous_format) if padded else torch.empty_strided(
        logits.shape, logits.stride(), device="cuda", dtype=torch.bfloat16,
    )
    dlogits.normal_(std=.01)
    cases = [
        ("forward", hidden, weight.T, logits),
        ("dh", dlogits, weight, torch.empty_like(hidden)),
        ("dw", dlogits.T, hidden, torch.empty_like(weight)),
    ]
    for name, left, right, output in cases:
        if name not in directions:
            continue

        def run():
            return torch.mm(left, right, out=output)

        tunable.enable(False)
        torch.backends.cuda.preferred_blas_library("default")
        baseline = time_operator(run)
        baseline_error = check_output(output, left, right)
        result = dict(tokens=tokens, vocab=actual_vocab, leading_dimension=stride, direction=name,
                      baseline_us=baseline, fp32_relative_l2=baseline_error)
        if quick:
            torch.backends.cuda.preferred_blas_library("cublaslt")
            result["hipblaslt_us"] = time_operator(run)
            result["hipblaslt_fp32_relative_l2"] = check_output(output, left, right)
            yield result
            continue

        tunable.enable(True)
        tunable.tuning_enable(True)
        print(f"Tuning {tokens} x {actual_vocab} {name}", flush=True)
        run()
        tunable.tuning_enable(False)
        optimized = time_operator(run)
        tuned_error = check_output(output, left, right)
        yield dict(**result, tuned_us=optimized, tuned_fp32_relative_l2=tuned_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--tokens", type=int, nargs="+", default=[16384, 32768])
    parser.add_argument("--padded", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--directions", nargs="+", choices=("forward", "dh", "dw"),
                        default=("forward", "dh", "dw"))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select a single ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    if not args.quick:
        if args.base is None or args.table is None:
            parser.error("Tuning requires --base and --table")
        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename(str(args.table))
        tunable.set_max_tuning_duration(1)
        tunable.set_max_tuning_iterations(4)
        tunable.set_rotating_buffer_size(0)
        if not tunable.read_file(str(args.base)):
            raise ValueError(f"Cannot load {args.base}")
    rows = []
    for tokens in args.tokens:
        for row in probe(tokens, 768, 50257, 50304, args.padded, args.directions, args.quick):
            rows.append(row)
            print(json.dumps(row), flush=True)
            args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

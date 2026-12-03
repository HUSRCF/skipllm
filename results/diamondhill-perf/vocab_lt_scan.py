"""Screen hipBLASLt algorithms at the training vocabulary or projection layout."""

import argparse
import csv
import ctypes as ct
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from web_vocab_gemm_probe import check_output


class Trial(ct.Structure):
    _fields_ = [("algorithm", ct.c_int), ("microseconds", ct.c_float), ("workspace", ct.c_uint64)]


@dataclass
class Gemm:
    name: str
    left: torch.Tensor
    right: torch.Tensor
    out: torch.Tensor
    transpose_a: bool
    transpose_b: bool

    def signature(self):
        op = ("t" if self.transpose_a else "n") + ("t" if self.transpose_b else "n")
        m, n, k = self.out.size(1), self.out.size(0), self.left.size(1)
        a, b = self.right, self.left
        lda, ldb, ldc = max(a.stride()), max(b.stride()), self.out.stride(0)
        return (f"GemmTunableOp_BFloat16_{op.upper()}", f"{op}_{m}_{n}_{k}_ld_{lda}_{ldb}_{ldc}",
                (m, n, k, self.transpose_a, self.transpose_b, lda, ldb, ldc))


def matrices(rows, width=768, vocab=50257, stride=50304):
    hidden = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((vocab, width), device="cuda", dtype=hidden.dtype) * .02
    logits = torch.empty_strided((rows, vocab), (stride, 1), device="cuda", dtype=hidden.dtype)
    dlogits = torch.empty_strided(logits.shape, logits.stride(), device="cuda", dtype=hidden.dtype).normal_(std=.01)
    return (Gemm("forward", hidden, weight.T, logits, True, False),
            Gemm("dh", dlogits, weight, torch.empty_like(hidden), False, False),
            Gemm("dw", dlogits.T, hidden, torch.empty_like(weight), False, True))


def projection_matrices(rows, *, qwen=False):
    shapes = (("query-gate", 1024, 4096), ("query-output", 2048, 1024),
              ("key-value", 1024, 512), ("gdn-qkv", 1024, 6144), ("gdn-z", 1024, 2048),
              ("gate-or-up", 1024, 3584), ("down", 3584, 1024)) if qwen else (
        ("query", 768, 768), ("kv", 768, 384), ("gate-up", 768, 4096), ("down", 2048, 768),
    )
    for name, width, output in shapes:
        hidden = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((output, width), device="cuda", dtype=hidden.dtype) * .02
        gradient = torch.randn((rows, output), device="cuda", dtype=hidden.dtype) * .01
        yield Gemm(f"{name}-forward", hidden, weight.T, torch.empty_like(gradient), True, False)
        yield Gemm(f"{name}-dx", gradient, weight, torch.empty_like(hidden), False, False)
        yield Gemm(f"{name}-dw", gradient.T, hidden, torch.empty_like(weight), False, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(16384, 8192))
    parser.add_argument("--algorithms", type=int, default=64)
    parser.add_argument("--all-algorithms", action="store_true",
                        help="Query the full solution list before filtering by shape and workspace")
    parser.add_argument("--workload", choices=("vocabulary", "projections", "qwen-vocabulary", "qwen-projections"),
                        default="vocabulary")
    parser.add_argument("--candidate-table", type=Path,
                        help="Replay a second Qwen projection table against the tuned base")
    args = parser.parse_args()
    if (not torch.version.hip or torch.cuda.device_count() != 1 or min(*args.rows, args.algorithms) < 1):
        parser.error("Select one ROCm GCD and positive sizes")
    if args.candidate_table and args.workload != "qwen-projections":
        parser.error("--candidate-table expects Qwen projection shapes")
    with args.base.open(newline="") as source:
        records = [row for row in csv.reader(source) if args.workload != "qwen-vocabulary" or row[0] == "Validator"]
    compared = {}
    if args.candidate_table:
        baseline_choices = {tuple(row[:2]): row[2] for row in records if row[0].startswith("GemmTunableOp_")}
        with args.candidate_table.open(newline="") as source:
            for row in csv.reader(source):
                key = tuple(row[:2])
                if row[0].startswith("GemmTunableOp_") and row[2] != baseline_choices.get(key):
                    compared[key] = int(row[2].removeprefix("Gemm_Hipblaslt_"))
    torch.manual_seed(379)
    torch.set_num_threads(1)
    qwen = args.workload.startswith("qwen-")
    use_tuned_reference = not qwen or args.candidate_table is not None
    tunable.enable(use_tuned_reference)
    tunable.tuning_enable(False)
    if use_tuned_reference and not tunable.read_file(str(args.base)):
        raise ValueError(f"Cannot load {args.base}")
    library = ct.CDLL(str(args.library.resolve()))
    scan = library.scan_vocab_gemm
    scan.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
    scan.restype = ct.c_int
    replay = None
    if qwen:
        torch.backends.cuda.preferred_blas_library("cublaslt")
        replay = library.replay_vocab_gemm
        replay.argtypes = scan.argtypes
        replay.restype = ct.c_int

    workspace = torch.empty(32 * 2**20, device="cuda", dtype=torch.uint8)
    results, selected = [], {}
    for rows in args.rows:
        if args.workload == "qwen-projections":
            workload = projection_matrices(rows, qwen=True)
        elif qwen:
            workload = matrices(rows, 1024, 248320, 248320)
            if rows in (4096, 6144):
                workload = workload[:1]
        else:
            workload = (matrices if args.workload == "vocabulary" else projection_matrices)(rows)
        for shape in workload:
            operation, params, dimensions = shape.signature()
            key = (operation, params)
            if args.candidate_table and key not in compared:
                continue
            gemm_args = (*dimensions, shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr(),
                         workspace.data_ptr(), workspace.numel(), torch.cuda.current_stream().cuda_stream)
            baseline_us = time_operator(lambda: torch.mm(shape.left, shape.right, out=shape.out))
            baseline_error = check_output(shape.out, shape.left, shape.right)
            baseline = shape.out.clone() if args.all_algorithms or qwen else None
            if args.candidate_table:
                candidates = (Trial * 1)()
                count = replay(*gemm_args, candidates, compared[key])
            else:
                candidates = (Trial * args.algorithms)()
                count = scan(*gemm_args, candidates, -args.algorithms if args.all_algorithms else args.algorithms)
            if count < 1:
                raise RuntimeError(f"No supported hipBLASLt algorithm for {shape.name} at {rows}")
            trials = [dict(index=r.algorithm, us=r.microseconds, workspace=r.workspace) for r in candidates[:count]]
            best = min(trials, key=lambda row: row["us"])
            error = check_output(shape.out, shape.left, shape.right)
            entry = dict(rows=rows, direction=shape.name, key=[operation, params], baseline_us=baseline_us,
                         baseline_fp32_relative_l2=baseline_error, best=best, best_fp32_relative_l2=error, trials=trials)
            if baseline is not None:
                entry["baseline_bitwise_match"] = torch.equal(baseline, shape.out)
            if qwen:
                checks = []
                limit = 16 if args.workload == "qwen-projections" else 6
                for trial in sorted(trials, key=lambda row: row["us"])[:limit]:
                    picked = Trial()
                    if replay(*gemm_args, ct.byref(picked), trial["index"]) != 1:
                        continue
                    checks.append({"index": picked.algorithm, "us": picked.microseconds,
                                   "bitwise_equal": torch.equal(baseline, shape.out),
                                   "sample_fp32_relative_l2": check_output(shape.out, shape.left, shape.right)})
                entry["replay"] = checks
                best = min((trial for trial in checks if trial["bitwise_equal"]),
                           key=lambda trial: trial["us"], default=None)
            if args.candidate_table:
                repeated_baseline_us = time_operator(lambda: torch.mm(shape.left, shape.right, out=shape.out))
                entry["repeated_baseline_us"] = repeated_baseline_us
                baseline_us = min(baseline_us, repeated_baseline_us)
            print(json.dumps({k: v for k, v in entry.items() if k != "trials"}), flush=True)
            results.append(entry)
            if best is not None and best["us"] < .985 * baseline_us:
                selected[key] = [f"Gemm_Hipblaslt_{best['index']}", best["us"] / 1000]
            if qwen:
                args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    with args.table.open("w", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        for row in records:
            key = tuple(row[:2])
            writer.writerow([*key, *selected.pop(key)] if key in selected else row)
        writer.writerows([*key, *value] for key, value in selected.items())
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

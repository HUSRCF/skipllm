"""Screen hipBLASLt solutions for GEMMs recorded by the 4B SFT replay."""

import argparse
import csv
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_lt_scan import Gemm, Trial


def vocab_records(sizes):
    hidden, vocab = 2560, 248320
    for rows in sizes:
        yield dict(kind="forward", rows=rows, left=[rows, hidden], left_stride=[hidden, 1],
                   right=[hidden, vocab], right_stride=[1, hidden], out_stride=[vocab, 1])
        yield dict(kind="dh", rows=rows, left=[rows, vocab], left_stride=[vocab, 1],
                   right=[vocab, hidden], right_stride=[hidden, 1], out_stride=[hidden, 1])
        yield dict(kind="dw", rows=rows, left=[vocab, rows], left_stride=[1, vocab],
                   right=[rows, hidden], right_stride=[hidden, 1], out_stride=[hidden, 1])


def operands(record, seed):
    torch.manual_seed(seed)
    options = dict(device="cuda", dtype=torch.bfloat16)
    left = torch.empty_strided(record["left"], record["left_stride"], **options).normal_(std=0.02)
    right = torch.empty_strided(record["right"], record["right_stride"], **options).normal_(std=0.04)
    out = torch.empty_strided((left.size(0), right.size(1)), record["out_stride"], **options)
    return Gemm("mm", left, right, out, right.stride(0) == 1, left.stride(0) == 1)


def arguments(gemm, workspace):
    return (*gemm.signature()[2], gemm.right.data_ptr(), gemm.left.data_ptr(), gemm.out.data_ptr(),
            workspace.data_ptr(), workspace.numel(), torch.cuda.current_stream().cuda_stream)


def compare(record, scan, replay, workspace, solutions, known_index=None):
    gemm = operands(record, 379)
    run_reference = lambda: torch.mm(gemm.left, gemm.right, out=gemm.out)
    baseline_us = time_operator(run_reference)
    ref = gemm.out.clone()
    args = arguments(gemm, workspace)
    if known_index is None:
        candidates = (Trial * solutions)()
        count = scan(*args, candidates, solutions)
        if count < 0 or count > solutions:
            raise RuntimeError(f"hipBLASLt scan failed for {gemm.signature()}: {count}")
        indices = [item.algorithm for item in sorted(candidates[:count], key=lambda trial: trial.microseconds)[:12]]
    else:
        indices = [known_index]
        count = 1

    results = []
    for index in indices:
        measured = Trial()
        if replay(*args, ct.byref(measured), index) == 1:
            results.append(dict(index=measured.algorithm, us=measured.microseconds,
                                bitwise_equal=torch.equal(ref.view(torch.int16), gemm.out.view(torch.int16))))
    repeated_us = time_operator(run_reference)
    best = min((r for r in results if r["bitwise_equal"]), key=lambda r: r["us"], default=None)
    selected = None
    if best is not None and best["us"] < 0.98 * min(baseline_us, repeated_us):
        check = operands(record, 419)
        torch.mm(check.left, check.right, out=check.out)
        check_ref = check.out.clone()
        measured = Trial()
        verified = replay(*arguments(check, workspace), ct.byref(measured), best["index"]) == 1
        best["second_input_bitwise_equal"] = verified and torch.equal(
            check_ref.view(torch.int16), check.out.view(torch.int16))
        if best["second_input_bitwise_equal"]:
            selected = best
    return dict(**record, signature=gemm.signature()[:2], baseline_us=baseline_us,
                repeated_baseline_us=repeated_us, candidates=count, replay=results, selected=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workload = parser.add_mutually_exclusive_group(required=True)
    workload.add_argument("--trace", type=Path)
    workload.add_argument("--vocab-rows", type=int, nargs="+")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--top-shapes", type=int, default=10)
    parser.add_argument("--solutions", type=int, default=96)
    shapes = parser.add_mutually_exclusive_group()
    shapes.add_argument("--trace-delta-gates", action="store_true",
                        help="Select the 32-output DeltaNet gate projections and their pullbacks")
    shapes.add_argument("--trace-backbone", action="store_true",
                        help="Select projections outside the vocabulary and DeltaNet gates")
    parser.add_argument("--base-table", type=Path, help="Use the current training GEMM table as the reference")
    parser.add_argument("--vocab-dw-index", type=int, help="Replay one known vocabulary weight-gradient algorithm")
    args = parser.parse_args()
    if args.vocab_dw_index is not None and not args.vocab_rows:
        parser.error("--vocab-dw-index requires --vocab-rows")
    if (args.trace_delta_gates or args.trace_backbone) and not args.trace:
        parser.error("Projection selection requires --trace")
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD for GEMM profiling")
    torch.set_num_threads(1)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(args.base_table is not None)
    tunable.tuning_enable(False)
    if args.base_table is not None and not tunable.read_file(str(args.base_table)):
        raise ValueError(f"Cannot load current training GEMM table {args.base_table}")
    library = ct.CDLL(str(args.library.resolve()))
    scan, replay = library.scan_vocab_gemm, library.replay_vocab_gemm
    for entry in (scan, replay):
        entry.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p,
                                                            ct.POINTER(Trial), ct.c_int]
        entry.restype = ct.c_int
    workspace = torch.empty(32 * 2**20, device="cuda", dtype=torch.uint8)
    if args.trace:
        trace = json.loads(args.trace.read_text())
        records = [shape for shape in trace["gemms"] if shape["op"] == "aten.mm.default"]
        if args.trace_delta_gates:
            records = [shape for shape in records if {32, 2560}.issubset(
                {shape["left"][0], shape["left"][1], shape["right"][1]})]
        if args.trace_backbone:
            records = [shape for shape in records if not {32, 248320}.intersection(
                {shape["left"][0], shape["left"][1], shape["right"][1]})]
        records = records[:args.top_shapes]
        if not records:
            raise ValueError(f"No matching GEMM shapes in {args.trace}")
    else:
        if min(args.vocab_rows) < 2:
            parser.error("Vocabulary GEMM replay needs at least two rows")
        records = vocab_records(dict.fromkeys(args.vocab_rows))
    results = []
    for record in records:
        if args.vocab_dw_index is not None and record["kind"] != "dw":
            continue
        result = compare(record, scan, replay, workspace, args.solutions, known_index=args.vocab_dw_index)
        results.append(result)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(result["signature"], result["baseline_us"], result["selected"], flush=True)

    validators = tunable.get_validators()
    with args.table.open("w", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerows(("Validator", key, value) for key, value in validators)
        for result in results:
            selected = result["selected"]
            if selected:
                writer.writerow((*result["signature"], f"Gemm_Hipblaslt_{selected['index']}", selected["us"] / 1000))


if __name__ == "__main__":
    main()

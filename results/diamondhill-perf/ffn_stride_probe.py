"""Measure the production FFN GEMMs with padded address strides on gfx90a."""

import argparse
import csv
import ctypes as ct
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from rocblas_gemm_scan import Rocblas, benchmark
from vocab_lt_scan import Trial, projection_matrices


def layout(tensor, extra, transposed=False, copy=True):
    rows = tensor.T if transposed else tensor
    new = torch.empty_strided(rows.shape, (rows.size(1) + extra, 1), device=rows.device, dtype=rows.dtype)
    if copy:
        new.copy_(rows)
    return new.T if transposed else new


def shape_for(shape, operand, pad):
    if operand == "left":
        return replace(shape, left=layout(shape.left, pad, shape.transpose_b), out=torch.empty_like(shape.out))
    if operand == "right":
        return replace(shape, right=layout(shape.right, pad, shape.transpose_a), out=torch.empty_like(shape.out))
    return replace(shape, out=layout(shape.out, pad, copy=False))


def sweep(shape, rows, index, blas):
    def incumbent():
        torch.mm(shape.left, shape.right, out=shape.out)

    before = time_operator(incumbent)
    reference = shape.out.clone()
    results = []
    for operand in ("left", "right", "out"):
        for pad in (16, 32, 64, 96, 128, 256):
            candidate = shape_for(shape, operand, pad)
            args = blas.args(candidate)
            status = blas.launch(args, index)
            if status == 0:
                elapsed = time_operator(lambda: blas.check(blas.launch(args, index)))
                result = {"operand": operand, "pad": pad, "us": elapsed,
                          "bitwise_equal": torch.equal(reference.view(torch.int16), candidate.out.view(torch.int16)),
                          "fp32_sample_relative_l2": check_fp32(candidate.out, candidate.left, candidate.right),
                          "leading_dimensions": candidate.signature()[2][-3:]}
            else:
                result = {"operand": operand, "pad": pad, "status": status}
            results.append(result)
    after = time_operator(incumbent)
    return {"rows": rows, "direction": shape.name, "baseline_us": [before, after],
            "solution": index, "candidates": results}


def scan_hipblaslt(shape, path):
    library = ct.CDLL(str(path.resolve()))
    scanner = library.scan_vocab_gemm
    scanner.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
    scanner.restype = ct.c_int
    baseline = time_operator(lambda: torch.mm(shape.left, shape.right, out=shape.out))
    reference = shape.out.clone()
    workspace = torch.empty(32 * 2**20, dtype=torch.uint8, device=shape.out.device)
    candidates = (Trial * 4096)()
    count = scanner(*shape.signature()[2], shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr(),
                    workspace.data_ptr(), workspace.numel(), torch.cuda.current_stream().cuda_stream,
                    candidates, -len(candidates))
    if count <= 0:
        raise RuntimeError(f"hipBLASLt returned {count} compatible solutions for {shape.signature()[:2]}")
    rankings = sorted(({"index": c.algorithm, "us": c.microseconds, "workspace": c.workspace}
                       for c in candidates[:count]), key=lambda row: row["us"])
    return {"signature": shape.signature()[:2], "baseline_us": baseline, "candidates": rankings,
            "best_is_bitwise_equal": torch.equal(reference.view(torch.int16), shape.out.view(torch.int16)),
            "best_sample_relative_l2": check_fp32(shape.out, shape.left, shape.right)}


def sweep_hipblaslt(shape, rows, index, path):
    replay = ct.CDLL(str(path.resolve())).replay_vocab_gemm
    replay.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
    replay.restype = ct.c_int
    workspace = torch.empty(32 * 2**20, dtype=torch.uint8, device=shape.out.device)

    def incumbent():
        torch.mm(shape.left, shape.right, out=shape.out)

    before = time_operator(incumbent)
    reference = shape.out.clone()
    results = []
    for pad in (0, 16, 32, 64, 96, 128, 256):
        candidate = shape_for(shape, "left", pad)
        timings = []
        for _ in range(2):
            record = Trial()
            status = replay(*candidate.signature()[2], candidate.right.data_ptr(), candidate.left.data_ptr(),
                            candidate.out.data_ptr(), workspace.data_ptr(), workspace.numel(),
                            torch.cuda.current_stream().cuda_stream, ct.byref(record), index)
            if status != 1:
                break
            timings.append(record.microseconds)
        results.append({"operand": "left", "pad": pad, "status": status} | (
            {"us": min(timings), "times_us": timings,
             "bitwise_equal": torch.equal(reference.view(torch.int16), candidate.out.view(torch.int16)),
             "fp32_sample_relative_l2": check_fp32(candidate.out, candidate.left, candidate.right),
             "leading_dimensions": candidate.signature()[2][-3:]} if timings else {}))
    after = time_operator(incumbent)
    return {"rows": rows, "direction": shape.name, "baseline_us": [before, after],
            "solution": index, "candidates": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, required=True, choices=(32768, 49152))
    parser.add_argument("--direction", choices=("gate-up-forward", "gate-up-dx", "gate-up-dw",
                                                 "down-forward", "down-dx", "down-dw"), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--counters", action="store_true")
    parser.add_argument("--counter-pad", type=int, default=0)
    parser.add_argument("--training-counters", action="store_true",
                        help="Replay the physical layouts of the current training configuration")
    parser.add_argument("--retune-pad", type=int, default=0)
    parser.add_argument("--lt-library", type=Path)
    parser.add_argument("--replay-lt-library", type=Path)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    shape = next(shape for shape in projection_matrices(args.rows) if shape.name == args.direction)
    if args.training_counters:
        if shape.name.endswith("-forward"):
            shape = shape_for(shape, "right", 64)
        for _ in range(5):
            torch.mm(shape.left, shape.right, out=shape.out)
        torch.cuda.synchronize()
        return
    if args.counters and args.counter_pad == 0:
        for _ in range(5):
            torch.mm(shape.left, shape.right, out=shape.out)
        torch.cuda.synchronize()
        return
    if args.lt_library:
        result = scan_hipblaslt(shape_for(shape, "right", args.retune_pad), args.lt_library)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        return
    with args.table.open() as table:
        indices = {tuple(row[:2]): row[2] for row in csv.reader(table)}
    index = indices[shape.signature()[:2]]
    if index.startswith("Gemm_Hipblaslt_") and args.replay_lt_library:
        result = sweep_hipblaslt(shape, args.rows, int(index.removeprefix("Gemm_Hipblaslt_")), args.replay_lt_library)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        return
    assert index.startswith("Gemm_Rocblas_")
    torch.mm(shape.left, shape.right, out=shape.out)
    blas = Rocblas(32)
    try:
        solution = int(index.removeprefix("Gemm_Rocblas_"))
        if args.counters:
            padded = shape_for(shape, "right", args.counter_pad)
            call = blas.args(padded)
            for _ in range(5):
                blas.check(blas.launch(call, solution))
            torch.cuda.synchronize()
            return
        if args.retune_pad:
            padded = shape_for(shape, "right", args.retune_pad)
            result = benchmark(padded, blas, indices[padded.signature()[:2]])
        else:
            result = sweep(shape, args.rows, solution, blas)
    finally:
        blas.close()
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

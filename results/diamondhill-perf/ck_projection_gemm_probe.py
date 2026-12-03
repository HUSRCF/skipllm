"""Bench explicitly compiled CK GEMMs against DiamondHill's TunableOp table."""

import argparse
import ctypes
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import projection_matrices


def load_library(path):
    function = ctypes.CDLL(str(path.resolve())).projection_ck_gemm
    function.argtypes = [ctypes.c_int] * 8 + [ctypes.c_void_p] * 4
    function.restype = ctypes.c_int
    return function


def launch(function, variant, left, right, output):
    layout = 2 if left.stride(0) == 1 else int(right.stride(0) == 1)
    args = (variant, layout, output.size(0), output.size(1), left.size(1),
            max(left.stride()), max(right.stride()), output.stride(0), left.data_ptr(),
            right.data_ptr(), output.data_ptr(), torch.cuda.current_stream().cuda_stream)
    return function(*args)


def measure_split(library, left, right, output, expected, variants):
    call = library.projection_ck_split_weight
    call.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 4
    call.restype = ctypes.c_int
    m, n = output.shape
    accum = output.new_empty(output.shape, dtype=torch.float32)
    pointers = (left.data_ptr(), right.data_ptr(), accum.data_ptr(), torch.cuda.current_stream().cuda_stream)
    results = []
    for variant in variants:
        for split in (2, 4, 8, 12, 16, 24, 32):
            def kernel():
                status = call(variant, m, n, left.size(1), split, *pointers)
                return status, None if status else accum.to(output.dtype)

            status, measured = kernel()
            if status:
                results.append(dict(variant=variant, split=split, status=status))
                continue
            fp32_error = check_fp32(measured, left, right)
            _, repeated = kernel()
            results.append(dict(variant=variant, split=split, us=time_operator(kernel), fp32_l2=fp32_error,
                                bitwise=torch.equal(measured, expected),
                                repeat_bitwise=torch.equal(measured, repeated)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--variants", type=int, nargs="+", default=range(7))
    parser.add_argument("--split-weight", action="store_true")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if (torch.cuda.device_count() != 1
            or not str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).startswith("gfx90a")):
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    function = ctypes.CDLL(str(args.library.resolve())) if args.split_weight else load_library(args.library)
    result = []
    for rows in args.rows:
        for problem in projection_matrices(rows):
            if args.only and problem.name not in args.only:
                continue
            if args.split_weight and not problem.name.endswith("-dw"):
                continue
            left, right, output = problem.left, problem.right, problem.out
            base = time_operator(lambda: torch.mm(left, right, out=output))
            expected = output.clone()
            base_error = check_fp32(expected, left, right)
            candidates = measure_split(function, left, right, output, expected, args.variants) if args.split_weight else []
            for variant in (() if args.split_weight else args.variants):
                def kernel():
                    return launch(function, variant, left, right, output)

                status = kernel()
                if status:
                    candidates.append(dict(variant=variant, status=status))
                    continue
                fp32_error = check_fp32(output, left, right)
                same = torch.equal(output, expected)
                us = time_operator(kernel)
                candidates.append(dict(variant=variant, us=us, fp32_l2=fp32_error, bitwise=same))
            best = min((candidate for candidate in candidates if "us" in candidate),
                       key=lambda item: item["us"], default=None)
            row = dict(name=problem.name, rows=rows, production_us=base, production_fp32_l2=base_error,
                       best=best, candidates=candidates)
            result.append(row)
            args.out.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

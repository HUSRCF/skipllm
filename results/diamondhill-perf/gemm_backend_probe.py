"""Compare built-in ROCm GEMM backends at the FineWeb training layouts."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import matrices, projection_matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--head", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        parser.error("Select one ROCm device")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    torch.backends.cuda.preferred_blas_library("default")
    tunable.set_filename("/dev/null")
    tunable.tuning_enable(False)
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot use tuning table {args.table}")
    report = []
    shapes = matrices if args.head else projection_matrices
    for size in args.rows:
        for shape in shapes(size):
            if args.only and shape.name not in args.only:
                continue

            def launch():
                return torch.mm(shape.left, shape.right, out=shape.out)

            torch.backends.cuda.preferred_blas_library("default")
            tunable.enable(True)
            reference_us = time_operator(launch)
            reference = shape.out.clone()
            tunable.enable(False)
            measurements = []
            for backend in ("default", "cublaslt", "ck"):
                try:
                    torch.backends.cuda.preferred_blas_library(backend)
                    us = time_operator(launch)
                    fp32_error = check_fp32(shape.out, shape.left, shape.right)
                    same = torch.equal(reference.view(torch.int16), shape.out.view(torch.int16))
                    measurements.append(dict(backend=backend, us=us, fp32_error=fp32_error, bitwise=same))
                except RuntimeError as error:
                    measurements.append(dict(backend=backend, error=str(error).splitlines()[0]))
            row = dict(name=shape.name, rows=size, signature=shape.signature()[:2], production_us=reference_us,
                       candidates=measurements)
            report.append(row)
            print(json.dumps(row), flush=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

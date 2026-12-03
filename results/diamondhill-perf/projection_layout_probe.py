"""Measure fixed Native Reader projection GEMMs with alternative weight storage."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable
from torch.nn import functional as F

from gemm_probe import check_fp32, time_operator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=32768)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(args.table)):
        raise ValueError(f"Cannot load {args.table}")
    rows = []
    for name, columns, outputs, count in (("q-or-out", 768, 768, 52), ("kv", 768, 384, 19),
                                          ("gate-up", 768, 4096, 26), ("down", 2048, 768, 26)):
        hidden = torch.randn(args.tokens, columns, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(outputs, columns, device="cuda", dtype=torch.bfloat16)
        upstream = torch.randn(args.tokens, outputs, device="cuda", dtype=torch.bfloat16)
        col_weight = weight.T.contiguous().T
        reference = {
            "forward": (lambda: F.linear(hidden, weight), hidden, weight.T),
            "dx": (lambda: upstream @ weight, upstream, weight),
            "dw": (lambda: upstream.T @ hidden, upstream.T, hidden),
        }
        transposed = {
            "forward": (lambda: F.linear(hidden, col_weight), hidden, col_weight.T),
            "dx": (lambda: upstream @ col_weight, upstream, col_weight),
            "dw": (lambda: (hidden.T @ upstream).T, upstream.T, hidden),
        }
        for direction in reference:
            measurements = {}
            for layout, (operation, left, right) in (("row_tuned", reference[direction]),
                                                     ("column", transposed[direction])):
                tunable.enable(layout == "row_tuned")
                for backend in (("default",) if layout == "row_tuned" else ("default", "cublaslt")):
                    torch.backends.cuda.preferred_blas_library(backend)
                    result = operation()
                    measurements[f"{layout}_{backend}"] = dict(us=time_operator(operation),
                                                               fp32_relative_l2=check_fp32(result, left, right))
            row = dict(shape=name, direction=direction, dimensions=(args.tokens, columns, outputs),
                       calls_per_update=count, measurements=measurements)
            rows.append(row)
            print(json.dumps(row), flush=True)
            args.out.write_text(json.dumps(dict(torch=str(torch.__version__), hip=torch.version.hip, rows=rows),
                                           indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

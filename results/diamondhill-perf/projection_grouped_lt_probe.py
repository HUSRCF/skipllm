"""Measure gfx90a HIPBLASLt grouped FFN weight gradients without physical stacking."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import Gemm, Trial


class WeightGradient(ct.Structure):
    _fields_ = [("width", ct.c_int), ("outputs", ct.c_int), ("inputs", ct.c_void_p),
                ("gradient", ct.c_void_p), ("weight", ct.c_void_p)]


def inputs(rows, layers):
    for layer in range(layers):
        for name, width, outputs in (("gate-up", 768, 4096), ("down", 2048, 768)):
            value = torch.randn((rows, width), dtype=torch.bfloat16, device="cuda")
            gradient = torch.randn((rows, outputs), dtype=torch.bfloat16, device="cuda") * .01
            yield Gemm(f"{name}-{layer}", gradient.T, value, value.new_empty((outputs, width)), False, True)


def measure(scanner, workspace, shapes, rows, limit, layout):
    def sequential():
        for shape in shapes:
            torch.mm(shape.left, shape.right, out=shape.out)

    first = time_operator(sequential)
    references = [shape.out.clone() for shape in shapes]
    problems = (WeightGradient * len(shapes))(*(WeightGradient(
        shape.out.size(1), shape.out.size(0), shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr(),
    ) for shape in shapes))
    trials = (Trial * limit)()
    count = scanner(problems, len(shapes), rows, workspace.data_ptr(), workspace.numel(),
                    torch.cuda.current_stream().cuda_stream, trials, limit)
    if count < 0:
        raise RuntimeError("The grouped weight-gradient scan failed")
    results = [{"index": row.algorithm, "us": row.microseconds, "workspace_bytes": row.workspace}
               for row in trials[:count]]
    checks = []
    if results:
        for shape, reference in zip(shapes, references, strict=True):
            checks.append({"shape": shape.name,
                           "bitwise_equal": torch.equal(reference.view(torch.int16), shape.out.view(torch.int16)),
                           "sample_fp32_relative_l2": check_fp32(shape.out, shape.left, shape.right)})
    return {"rows": rows, "group_size": len(shapes), "layout": layout,
            "sequential_us": [first, time_operator(sequential)],
            "grouped": results, "fastest_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise ValueError(f"Cannot load {args.table}")
    library = ct.CDLL(str(args.library.resolve()))
    scanner = library.scan_grouped_weight_gradients
    scanner.argtypes = [ct.POINTER(WeightGradient), ct.c_int, ct.c_int, ct.c_void_p, ct.c_uint64,
                        ct.c_void_p, ct.POINTER(Trial), ct.c_int]
    scanner.restype = ct.c_int
    workspace = torch.empty(256 * 2**20, device="cuda", dtype=torch.uint8)
    results = []
    for rows in (32768, 49152):
        shapes = tuple(inputs(rows, layers=4))
        cases = [("mixed", shapes[:count]) for count in (2, 4, 8)]
        cases.extend((("gate-up", shapes[::2]), ("down", shapes[1::2])))
        for layout, group in cases:
            record = measure(scanner, workspace, group, rows, limit=64, layout=layout)
            results.append(record)
            print(json.dumps(record, allow_nan=False), flush=True)
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

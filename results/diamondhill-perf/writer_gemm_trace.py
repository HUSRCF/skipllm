"""Identify full-update GEMM dispatches by tracing their training shapes separately."""

import argparse
import ctypes
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.cuda import tunable

from ddp_overlap_trace import interval, read_csv
from vocab_lt_scan import matrices, projection_matrices


def record(table):
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(table)):
        raise RuntimeError(f"Cannot load {table}")
    roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1")
    roctx.roctxRangePushA.argtypes = [ctypes.c_char_p]
    for rows, factory in ((32768, projection_matrices), (49152, projection_matrices), (16384, matrices)):
        for shape in factory(rows):
            torch.mm(shape.left, shape.right, out=shape.out)
            torch.cuda.synchronize()
            roctx.roctxRangePushA(f"gemm:{rows}:{shape.name}".encode())
            torch.mm(shape.left, shape.right, out=shape.out)
            torch.cuda.synchronize()
            roctx.roctxRangePop()


def summarize(shapes, update):
    kernel = next(shapes.rglob("*_kernel_trace.csv"))
    marker = kernel.with_name(kernel.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
    signatures = defaultdict(set)

    def key(row):
        fields = ("Kernel_Name", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z")
        return tuple(row[field] for field in fields)

    kernels = read_csv(kernel)
    for row in read_csv(marker):
        if row["Function"].startswith("gemm:"):
            start, end = interval(row)
            for launched in kernels:
                if start <= interval(launched)[0] < end:
                    signatures[key(launched)].add(row["Function"].removeprefix("gemm:"))
    update_kernel = next(update.rglob("*_kernel_trace.csv"))
    update_marker = update_kernel.with_name(update_kernel.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
    span, = [interval(row) for row in read_csv(update_marker) if row["Function"] == "training_step"]
    results = defaultdict(lambda: {"calls": 0, "ms": 0.0})
    for row in read_csv(update_kernel):
        name = row["Kernel_Name"]
        start, end = interval(row)
        if not span[0] <= start < span[1] or not (name.startswith("Cijk") or "gemm" in name.lower()):
            continue
        labels = signatures.get(key(row), ())
        label = ",".join(sorted(labels)) if labels else "unmatched"
        results[label]["calls"] += 1
        results[label]["ms"] += (end - start) / 1e6
    return dict(sorted(results.items(), key=lambda item: -item[1]["ms"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--shapes", type=Path)
    parser.add_argument("--update", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.table:
        record(args.table)
    else:
        args.out.write_text(json.dumps(summarize(args.shapes, args.update), indent=2) + "\n")

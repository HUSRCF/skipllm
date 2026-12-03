"""Compare BF16 projection and vocabulary GEMMs across both training devices."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import matrices, projection_matrices


def vocabulary(rows, compact):
    forward, hidden, weight = matrices(rows)
    if compact:
        forward.out = forward.out.contiguous()
        hidden.left = hidden.left.contiguous()
        weight.left = hidden.left.T
    return forward, hidden, weight


def measure(shape, rows, workload):
    def mm():
        torch.mm(shape.left, shape.right, out=shape.out)

    elapsed = time_operator(mm)
    error = check_fp32(shape.out, shape.left, shape.right)
    operations = 2 * shape.out.numel() * shape.left.size(1)
    return {"rows": rows, "workload": workload, "direction": shape.name, "us": elapsed,
            "tflops": operations / elapsed / 1e6, "fp32_sample_relative_l2": error,
            "leading_dimensions": shape.signature()[2][-3:]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or min(args.rows) <= 0:
        parser.error("Expose a single device and specify positive projection row counts")
    torch.manual_seed(379)
    if args.table:
        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.table)):
            raise RuntimeError(f"Cannot load {args.table}")
    compact_head = torch.version.hip is None
    result = {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "hip": torch.version.hip, "cuda": torch.version.cuda, "compact_head": compact_head, "operators": []}
    for rows in args.rows:
        result["operators"].extend(measure(shape, rows, "projection") for shape in projection_matrices(rows))
    result["operators"].extend(measure(shape, 16384, "vocabulary") for shape in vocabulary(16384, compact_head))
    args.out.write_text(json.dumps(result, indent=2) + "\n")

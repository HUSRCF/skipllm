"""Compare copying a separate vocabulary gradient with GEMM into its slice."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator


def measure(rows):
    gradient = torch.empty_strided((rows, 50257), (50304, 1), device="cuda", dtype=torch.bfloat16)
    gradient.normal_(std=.01)
    weight = torch.randn((50257, 768), device="cuda", dtype=torch.bfloat16) * .02
    hidden = weight.new_empty((3 * rows, weight.size(1)))
    destination = hidden[rows:2 * rows]

    def baseline():
        destination.copy_(gradient @ weight)

    def candidate():
        torch.mm(gradient, weight, out=destination)

    baseline()
    expected = destination.clone()
    candidate()
    return {"rows": rows, "mismatches": int((expected.view(torch.int16) != destination.view(torch.int16)).sum()),
            "baseline_us": time_operator(baseline), "direct_us": time_operator(candidate)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    result = [measure(rows) for rows in (8192, 16384)]
    args.out.write_text(json.dumps(result, indent=2) + "\n")

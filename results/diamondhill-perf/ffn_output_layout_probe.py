"""Test the transposed GEMM equation for the hot gfx90a FFN projections."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator


def measure(rows, inputs, outputs, kind):
    x = torch.randn(rows, inputs, device="cuda", dtype=torch.bfloat16)
    if kind.endswith("-dx"):
        rhs = torch.randn(inputs, outputs, device="cuda", dtype=torch.bfloat16) * .02
    else:
        rhs = (torch.randn(outputs, inputs, device="cuda", dtype=torch.bfloat16) * .02).T
    row_major = x.new_empty((rows, outputs))
    column_major = x.new_empty((outputs, rows)).T
    copied = torch.empty_like(row_major)

    def baseline():
        torch.mm(x, rhs, out=row_major)

    def transposed():
        torch.mm(rhs.T, x.T, out=column_major.T)

    def transposed_copy():
        transposed()
        copied.copy_(column_major)

    baseline()
    transposed()
    result = {"rows": rows, "kind": kind, "baseline_us": time_operator(baseline),
            "transposed_us": time_operator(transposed), "transposed_and_copy_us": time_operator(transposed_copy),
            "full_mismatches": int((row_major != column_major).sum()),
            "baseline_fp32_sample_l2": check_fp32(row_major, x, rhs),
            "transposed_fp32_sample_l2": check_fp32(column_major, x, rhs)}
    if kind == "gate-up-forward":
        trial = torch.empty_like(row_major)
        result["split"] = []
        for chunks in (2, 4):
            for axis, operands, target in (("rows", x.chunk(chunks, 0), trial.chunk(chunks, 0)),
                                           ("columns", rhs.chunk(chunks, 1), trial.chunk(chunks, 1))):
                def run():
                    for operand, output in zip(operands, target):
                        args = (operand, rhs) if axis == "rows" else (x, operand)
                        torch.mm(*args, out=output)

                elapsed = time_operator(run)
                result["split"].append({"chunks": chunks, "axis": axis, "us": elapsed,
                                        "mismatches": int((trial != row_major).sum())})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    results = [measure(rows, inputs, outputs, kind) for rows in (32768, 49152)
               for kind, inputs, outputs in (("gate-up-forward", 768, 4096), ("down-forward", 2048, 768),
                                             ("gate-up-dx", 4096, 768), ("down-dx", 768, 2048))]
    args.out.write_text(json.dumps(results, indent=2) + "\n")

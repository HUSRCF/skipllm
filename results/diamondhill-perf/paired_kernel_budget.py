"""Compare two ROCTx-marked FineWeb updates, including GEMM kernel and grid changes."""

import argparse
import json
from collections import Counter
from pathlib import Path

from ddp_overlap_trace import interval, read_csv
from web_kernel_budget import category, summarize


def measure(directory):
    traces = []
    for trace in sorted(directory.rglob("*_kernel_trace.csv")):
        budget = summarize(trace)
        if budget is not None:
            traces.append((trace, budget))
    if len(traces) != 1:
        raise ValueError(f"Expected one marked GPU timeline in {directory}, got {len(traces)}")
    trace, budget = traces[0]
    marker_path = trace.with_name(trace.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
    start, end = next(interval(row) for row in read_csv(marker_path) if row["Function"] == "training_step")
    moments, calls = Counter(), Counter()
    for row in read_csv(trace):
        begin, finish = interval(row)
        if start <= begin < end:
            kernel = row["Kernel_Name"]
            key = kernel, tuple(int(row[f"Grid_Size_{axis}"]) for axis in "XYZ")
            moments[key] += (finish - begin) / 1e6
            calls[key] += 1
    return budget, moments, calls


def compare(control, candidate):
    base, base_ms, base_calls = measure(control)
    change, change_ms, change_calls = measure(candidate)
    by_category = {}
    for name in sorted(base["by_category"].keys() | change["by_category"].keys()):
        left = base["by_category"].get(name, {"ms": 0, "calls": 0})
        right = change["by_category"].get(name, {"ms": 0, "calls": 0})
        by_category[name] = {"control": left, "candidate": right, "delta_ms": right["ms"] - left["ms"]}
    changes = []
    for kernel, grid in base_ms.keys() | change_ms.keys():
        key = kernel, grid
        changes.append({"kernel": kernel, "grid": grid, "category": category(kernel),
                        "control_ms": base_ms[key], "candidate_ms": change_ms[key],
                        "control_calls": base_calls[key], "candidate_calls": change_calls[key],
                        "delta_ms": change_ms[key] - base_ms[key]})
    changes.sort(key=lambda item: (-abs(item["delta_ms"]), item["kernel"], item["grid"]))
    return {"control": base, "candidate": change, "category_deltas": by_category,
            "largest_kernel_deltas": changes[:24]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = compare(args.control, args.candidate)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

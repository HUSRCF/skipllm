"""Count Writer RoPE and layout kernels in a captured Native Reader update."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    marker = path.with_name(path.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
    with marker.open() as stream:
        steps = [row for row in csv.DictReader(stream) if row["Function"] == "training_step"]
    if not steps:
        return None
    step, = steps
    begin, end = (int(step[name]) for name in ("Start_Timestamp", "End_Timestamp"))
    durations, calls = Counter(), Counter()
    with path.open() as stream:
        for row in csv.DictReader(stream):
            start = int(row["Start_Timestamp"])
            if not begin <= start < end:
                continue
            name = row["Kernel_Name"]
            durations[name] += int(row["End_Timestamp"]) - start
            calls[name] += 1
    return {"step_ms": (end - begin) / 1e6, "calls": sum(calls.values()), "names": [
        {"kernel": name, "calls": calls[name], "ms": elapsed / 1e6}
        for name, elapsed in durations.most_common() if name.startswith("serial_heads_dkv")
        or "cat_clone_mul_neg" in name or "cat_mul_split_sub" in name]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = [report for path in args.directory.rglob("*_kernel_trace.csv") if (report := summarize(path)) is not None]
    result, = reports
    args.out.write_text(json.dumps(result, indent=2) + "\n")

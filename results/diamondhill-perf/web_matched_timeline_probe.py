"""Compare GPU activity in matched FineWeb updates without double-counting overlap."""

import argparse
from collections import Counter
import csv
import gzip
from pathlib import Path
import json
from itertools import groupby

from web_kernel_budget import category


def classify(name):
    kind = category(name)
    if kind != "other":
        return kind
    if name.startswith("triton_poi_") and "_silu_" in name:
        return "swiglu"
    if name.startswith("triton_per_") and "_pow_" in name:
        if "_rsqrt_" in name or "_expand_mul_pow_sum_" in name:
            return "rms_norm"
    if "fused_adam" in name.lower():
        return "adamw"
    return kind


def rows(path):
    read = gzip.open if path.suffix == ".gz" else open
    with read(path, "rt") as stream:
        yield from csv.DictReader(stream)


def rocm_events(kernels, markers):
    update, = (row for row in rows(markers) if row["Function"] == "training_step")
    start, end = (int(update[f"{field}_Timestamp"]) for field in ("Start", "End"))
    selected = []
    for event in rows(kernels):
        begin, finish = (int(event[f"{field}_Timestamp"]) for field in ("Start", "End"))
        if start <= begin < end:
            selected.append((begin, min(end, finish), event["Kernel_Name"], event["Agent_Id"]))
    devices = {device for _, _, _, device in selected}
    if len(devices) != 1:
        raise ValueError(f"Expected one ROCm GCD, found {devices}")
    return [(a, b, n) for a, b, n, _ in selected], end - start


def cuda_events(path):
    with gzip.open(path, "rt") as stream:
        trace = json.load(stream)
    selected = [(round(row["ts"] * 1000), round((row["ts"] + row["dur"]) * 1000), row["name"])
                for row in trace["traceEvents"] if row.get("cat") == "kernel"]
    return selected, None


def measure(events, marked_ns):
    counts, work, concurrent = Counter(), Counter(), Counter()
    edges = []
    for start, end, name in events:
        kind = classify(name)
        if end <= start:
            continue
        counts[kind] += 1
        work[kind] += end - start
        edges.extend(((start, kind, 1), (end, kind, -1)))
    if not edges:
        raise ValueError("No GPU work in the selected update")
    edges.sort()
    previous = edges[0][0]
    active = Counter()
    for timestamp, changes in groupby(edges, key=lambda edge: edge[0]):
        concurrent[tuple(sorted(active))] += timestamp - previous
        for _, kind, change in changes:
            active[kind] += change
            if active[kind] == 0:
                del active[kind]
        previous = timestamp
    span = edges[-1][0] - edges[0][0]
    quiet = concurrent.pop((), 0)
    if active or quiet + sum(concurrent.values()) != span:
        raise ValueError("The GPU timeline did not close")
    categories = {
        kind: dict(calls=counts[kind], kernel_ms=work[kind] / 1e6,
                   exclusive_gpu_ms=concurrent[kind,] / 1e6,
                   overlapping_gpu_ms=sum(time for kinds, time in concurrent.items()
                                          if len(kinds) > 1 and kind in kinds) / 1e6)
        for kind in sorted(counts)
    }
    multi = {" + ".join(kinds): elapsed / 1e6 for kinds, elapsed in concurrent.most_common() if len(kinds) > 1}
    return dict(marked_step_ms=None if marked_ns is None else marked_ns / 1e6, kernel_span_ms=span / 1e6,
                gpu_busy_ms=(span - quiet) / 1e6, gap_inside_kernel_span_ms=quiet / 1e6,
                categories=categories, overlaps_ms=multi)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm-kernels", type=Path, required=True)
    parser.add_argument("--rocm-markers", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = dict(rocm=measure(*rocm_events(args.rocm_kernels, args.rocm_markers)),
                  cuda=measure(*cuda_events(args.cuda)))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

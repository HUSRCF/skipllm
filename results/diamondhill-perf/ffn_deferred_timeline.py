"""Measure GPU queue overlap during a marked FineWeb training update."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ddp_overlap_trace import duration, interval, read_csv, union
from web_kernel_budget import category


def intersect(left, right):
    total = 0
    i = j = 0
    while i < len(left) and j < len(right):
        start, stop = left[i]
        other_start, other_stop = right[j]
        total += max(0, min(stop, other_stop) - max(start, other_start))
        if stop <= other_stop:
            i += 1
        else:
            j += 1
    return total


def group(rows):
    totals = Counter()
    calls = Counter()
    for row in rows:
        key = category(row["Kernel_Name"])
        totals[key] += duration([interval(row)]) / 1e6
        calls[key] += 1
    return {name: dict(ms=value, calls=calls[name]) for name, value in totals.most_common()}


def terminal_kv_overlap(side_kv_rows, primary_busy, readers_per_bank):
    if readers_per_bank <= 0 or not side_kv_rows or len(side_kv_rows) % readers_per_bank:
        raise ValueError("The trace must include complete shared-bank pullbacks")
    side_kv = sorted(map(interval, side_kv_rows))
    terminal = side_kv[readers_per_bank - 1::readers_per_bank]
    calls = []
    for start, end in terminal:
        overlap = intersect([(start, end)], primary_busy)
        calls.append(dict(kernel_ms=(end - start) / 1e6, overlap_ms=overlap / 1e6,
                          exposed_ms=(end - start - overlap) / 1e6))
    return dict(readers_per_bank=readers_per_bank, bank_count=len(calls), terminal_calls=calls,
                terminal_kernel_ms=sum(row["kernel_ms"] for row in calls),
                terminal_overlap_ms=sum(row["overlap_ms"] for row in calls),
                terminal_exposed_ms=sum(row["exposed_ms"] for row in calls))


def parse(directory, *, reader_kv=False, readers_per_bank=None):
    if readers_per_bank is not None and not reader_kv:
        raise ValueError("Reader layers per bank require a Reader KV trace")
    traces = []
    for trace in sorted(directory.rglob("*_kernel_trace.csv")):
        markers = trace.with_name(trace.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
        if markers.is_file():
            cuts = [interval(row) for row in read_csv(markers) if row["Function"] == "training_step"]
            if cuts:
                traces.append((trace, cuts))
    if len(traces) != 1 or len(traces[0][1]) != 1:
        raise ValueError(f"Expected one marked training update in {directory}")
    trace, [(step_start, step_end)] = traces[0]
    rows = [row for row in read_csv(trace) if step_start <= interval(row)[0] < step_end]
    if not rows or len({row["Agent_Id"] for row in rows}) != 1:
        raise ValueError("Expected a single GPU with recorded launches")
    queues = defaultdict(list)
    for row in rows:
        queues[row["Queue_Id"]].append(row)
    busy = {queue: union(map(interval, kernels)) for queue, kernels in queues.items()}
    primary = max(queues, key=lambda queue: duration(busy[queue]))
    secondary = [row for queue, kernels in queues.items() if queue != primary for row in kernels]
    secondary_busy = union(map(interval, secondary))
    primary_busy = busy[primary]
    side_gemm_rows = [row for row in secondary if category(row["Kernel_Name"]) == "gemm"]
    side_gemm = union(map(interval, side_gemm_rows))
    primary_categories = defaultdict(list)
    for row in queues[primary]:
        primary_categories[category(row["Kernel_Name"])].append(interval(row))
    all_busy = union(map(interval, rows))
    report = dict(
        trace=trace.name, step_ms=(step_end - step_start) / 1e6, gpu_busy_ms=duration(all_busy) / 1e6,
        gpu_span_ms=(all_busy[-1][1] - all_busy[0][0]) / 1e6, all_categories=group(rows),
        queue_groups={queue: group(kernels) for queue, kernels in queues.items()}, primary_queue=primary,
        primary_ms=duration(primary_busy) / 1e6, secondary_ms=duration(secondary_busy) / 1e6,
        queue_overlap_ms=intersect(primary_busy, secondary_busy) / 1e6,
        secondary_gemm_ms=duration(side_gemm) / 1e6, secondary_gemm_count=len(side_gemm_rows),
        secondary_gemm_overlapped_ms=intersect(primary_busy, side_gemm) / 1e6,
        secondary_gemm_overlap_ms_by_category={
            name: intersect(union(windows), side_gemm) / 1e6
            for name, windows in primary_categories.items()
        },
    )
    if reader_kv:
        kv_rows = [row for row in rows if row["Kernel_Name"] == "serial_heads_dkv"]
        side_kv_rows = [row for row in kv_rows if row["Queue_Id"] != primary]
        side_kv = union(map(interval, side_kv_rows))
        report["reader_kv"] = dict(
            all_calls=len(kv_rows), side_calls=len(side_kv_rows), side_ms=duration(side_kv) / 1e6,
            all_ms=sum(duration([interval(row)]) for row in kv_rows) / 1e6,
            overlap_with_main_ms=intersect(side_kv, primary_busy) / 1e6,
            overlap_with_ffn_weight_ms=intersect(side_kv, side_gemm) / 1e6,
            overlap_with_main_by_category={name: intersect(side_kv, union(windows)) / 1e6
                                           for name, windows in primary_categories.items()},
        )
        if readers_per_bank is not None:
            report["reader_kv"]["terminal"] = terminal_kv_overlap(side_kv_rows, primary_busy, readers_per_bank)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--side-gemms", type=int, default=726)
    args = parser.parse_args()
    serial = parse(args.directory / "native-aot-isolated-ffn-grad")
    parallel = parse(args.directory / "native-aot-deferred-ffn-grad")
    if serial["secondary_gemm_count"] or parallel["secondary_gemm_count"] != args.side_gemms:
        raise RuntimeError("Unexpected secondary GEMM count in the profiled update")
    output = dict(serial=serial, parallel=parallel, step_ms_difference=parallel["step_ms"] - serial["step_ms"])
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

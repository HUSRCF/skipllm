"""Summarize the GPU kernels in one ROCTx-marked FineWeb training update."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from ddp_overlap_trace import duration, interval, read_csv, union


def category(name):
    if name.startswith("Cijk") or "gemm" in name.lower():
        return "gemm"
    if (name in ("attn_fwd", "bwd_kernel_dq", "bwd_kernel_dk_dv", "bwd_preprocess",
                 "packed_dkv", "serial_heads_dkv", "tiled_dq", "split_query", "make_delta", "packed_flash",
                 "grouped_aot")
            or "pytorch_flash::" in name or "ck_tile::FmhaFwdKernel" in name):
        return "attention"
    if name.startswith("swiglu_"):
        return "swiglu"
    if (("softmax" in name and "nll_loss" in name) or "packed_vocab_" in name
            or name.startswith(("packed_statistics(", "void fused_exact<"))):
        return "vocabulary_cross_entropy"
    if "rms_norm" in name:
        return "rms_norm"
    return "other"


def summarize(path):
    marker_path = path.with_name(path.name.replace("_kernel_trace.csv", "_marker_api_trace.csv"))
    if not marker_path.is_file():
        return None
    step = [interval(row) for row in read_csv(marker_path) if row["Function"] == "training_step"]
    if len(step) != 1:
        return None
    start, end = step[0]
    totals = Counter()
    calls = Counter()
    kernels = []
    for row in read_csv(path):
        begin, finish = interval(row)
        if not start <= begin < end:
            continue
        key = category(row["Kernel_Name"])
        totals[key] += (finish - begin) / 1e6
        calls[key] += 1
        kernels.append((begin, finish))
    if not totals:
        return None
    return dict(trace=path.name, step_ms=(end-start)/1e6, kernel_ms=sum(totals.values()),
                kernel_busy_ms=duration(union(kernels))/1e6,
                by_category={name: dict(ms=value, calls=calls[name]) for name, value in totals.most_common()})


def summarize_cuda(path):
    open_trace = gzip.open if path.suffix == ".gz" else open
    with open_trace(path, "rt") as source:
        trace = json.load(source)
    totals = Counter()
    calls = Counter()
    kernels = []
    for event in trace["traceEvents"]:
        if event.get("cat") != "kernel":
            continue
        elapsed = event["dur"]
        key = category(event["name"])
        totals[key] += elapsed / 1000
        calls[key] += 1
        kernels.append((event["ts"], event["ts"] + elapsed))
    if not kernels:
        raise ValueError("CUDA trace contains no GPU kernels")
    return dict(trace=path.name, kernel_ms=sum(totals.values()),
                kernel_busy_ms=duration(union(kernels))/1000,
                kernel_span_ms=(max(end for _, end in kernels)-min(start for start, _ in kernels))/1000,
                by_category={name: dict(ms=value, calls=calls[name]) for name, value in totals.most_common()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cuda-trace", action="store_true", help="Read a CUDA profiler JSON or JSON.gz")
    args = parser.parse_args()
    report = ([summarize_cuda(args.directory)] if args.cuda_trace else
              [result for path in sorted(args.directory.rglob("*_kernel_trace.csv"))
               if (result := summarize(path)) is not None])
    if not report:
        parser.error("No ROCTx-marked updates found")
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

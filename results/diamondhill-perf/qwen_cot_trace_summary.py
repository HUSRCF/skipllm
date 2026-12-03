"""Summarize GPU kernel time for marked CoT updates from rocprofv3 CSV files."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ddp_overlap_trace import duration, interval, read_csv, union


def family(name):
    lower = name.lower()
    if name.startswith("Cijk") or "gemm" in lower or "matmul" in lower:
        return "gemm"
    if "fusedadammathfunctor" in lower:
        return "fused_adam"
    if any(part in lower for part in ("attn_fwd", "bwd_kernel_dk_dv", "bwd_kernel_dq", "bwd_preprocess")):
        return "flash_attention"
    if lower.startswith(("chunk_", "prepare_wy_repr", "recompute_w_u", "causal_conv1d")):
        return "fla"
    return "other"


def summarize(kernel_path):
    stem = kernel_path.name.removesuffix("_kernel_trace.csv")
    sibling = lambda suffix: kernel_path.with_name(f"{stem}_{suffix}.csv")
    kernels = read_csv(kernel_path)
    markers = read_csv(sibling("marker_api_trace"))
    launches = {row["Correlation_Id"]: interval(row)[0] for row in read_csv(sibling("hip_api_trace"))}
    result = []
    for update in (row for row in markers if row["Function"].startswith("cot_update:")):
        begin, end = interval(update)
        counts, totals, operator_names = defaultdict(int), defaultdict(float), defaultdict(float)
        parts = defaultdict(list)
        for marker in markers:
            start, stop = interval(marker)
            if begin <= start and stop <= end and marker is not update:
                parts[marker["Function"]].append((start, stop))
        phase_ns = defaultdict(int)
        selected = []
        for row in kernels:
            dispatch = launches.get(row["Correlation_Id"])
            if dispatch is None or not begin <= dispatch < end:
                continue
            start, stop = interval(row)
            selected.append((start, stop))
            elapsed = stop - start
            name = row["Kernel_Name"]
            group = family(name)
            counts[group] += 1
            totals[group] += elapsed / 1e6
            operator_names[name] += elapsed / 1e6
            for phase, windows in parts.items():
                if any(left <= dispatch < right for left, right in windows):
                    phase_ns[phase] += elapsed
        if not selected:
            raise ValueError(f"No recorded kernels for {update['Function']}")
        result.append({"step": int(update["Function"].split(":")[1]),
                       "host_region_ms": (end - begin) / 1e6,
                       "gpu_busy_ms": duration(union(selected)) / 1e6,
                       "kernel_ms_by_family": totals,
                       "kernel_counts_by_family": counts,
                       "kernel_ms_by_phase": {phase: value / 1e6 for phase, value in phase_ns.items()},
                       "largest_kernels": sorted(operator_names.items(), key=lambda pair: -pair[1])[:12]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.kernels)
    if not report:
        raise ValueError("No marked CoT steps")
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

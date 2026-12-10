"""Screen BF16 GEMMs for 9B vocabulary, SwiGLU, and attention projections."""

import argparse
from collections import Counter
import csv
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from probe import HIP_DEVICES, ROOT, write_json


SCANS = {
    "vocab": [(rows, 4096, 248320) for rows in (64, 128, 256)],
    "wide": [(rows, 4096, 12288) for rows in (128, 256, 512, 1024)],
    "down": [(rows, 12288, 4096) for rows in (128, 256, 512, 1024)],
    "math-tail": [(rows, width, output) for rows in (192, 320)
                  for width, output in ((4096, 12288), (12288, 4096))],
}

SFT_EXTRA_SCANS = {
    "vocab-tails": [(rows, 4096, 248320) for rows in (44, 65, 75, 80, 90, 108, 111, 117)],
    # The 1024-position replay has 128 prompt positions and selects 269 decode positions.
    "interleaved-ffn": [(rows, width, output) for rows in (109, 118, 129, 397, 384, 448)
                        for width, output in ((4096, 12288), (12288, 4096))],
    "attention-qkv": [(rows, 4096, 8192) for rows in (192, 256, 320, 384, 397, 1024)],
    "attention-square": [(rows, 4096, 4096) for rows in (192, 256, 320, 384, 397, 1024)],
}


def gemm_records(rows, width, output):
    for kind, left, left_stride, right, right_stride, out_stride in (
        ("forward", [rows, width], [width, 1], [width, output], [1, width], [output, 1]),
        ("dh", [rows, output], [output, 1], [output, width], [width, 1], [width, 1]),
        ("dw", [output, rows], [1, output], [rows, width], [width, 1], [width, 1]),
    ):
        yield dict(op="aten.mm.default", kind=kind, rows=rows, left=left, left_stride=left_stride,
                   right=right, right_stride=right_stride, out_stride=out_stride)


def select_traced_shapes(trace_run, limit):
    shapes, times, calls = {}, Counter(), Counter()
    files = sorted(trace_run.glob("sft-probe-rank*.json"))
    if len(files) != len(HIP_DEVICES):
        raise ValueError("Expected GEMM traces from all four ranks")
    for path in files:
        trace = json.loads(path.read_text())["gemms"]
        if not trace:
            raise ValueError(f"Empty GEMM trace in {path}")
        for row in trace:
            left, right = row["left"], row["right"]
            ls, rs, out = row["left_stride"], row["right_stride"], row["out_stride"]
            if min(*left, *right) <= 1 or out[1] != 1 or min(ls) != 1 or min(rs) != 1:
                continue
            # Match the TunableOp key used by vocab_lt_scan.Gemm.
            op = ("t" if rs[0] == 1 else "n") + ("t" if ls[0] == 1 else "n")
            dimensions = right[1], left[0], left[1], max(rs), max(ls), out[0]
            key = f"{op}_{dimensions[0]}_{dimensions[1]}_{dimensions[2]}_ld_{dimensions[3]}_{dimensions[4]}_{dimensions[5]}"
            shape = {name: row[name] for name in ("op", "left", "left_stride", "right", "right_stride", "out_stride")}
            if shapes.setdefault(key, shape) != shape:
                raise ValueError(f"Conflicting traced layouts for {key}")
            times[key] += row["ms"]
            calls[key] += row["calls"]
    ranked = [dict(**shapes[key], trace_key=key, traced_ms=time, calls=calls[key])
              for key, time in times.most_common(limit)]
    if len(ranked) < len(HIP_DEVICES):
        raise ValueError("Insufficient traced GEMM shapes")
    groups = {f"trace-{i}": ranked[i::len(HIP_DEVICES)] for i in range(len(HIP_DEVICES))}
    return groups, dict(eligible_shapes=len(shapes), eligible_ms=times.total(), selected=ranked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workload", choices=("original", "sft-extra"), default="original")
    parser.add_argument("--merge-table", type=Path)
    parser.add_argument("--trace-run", type=Path, help="Use measured shapes instead of the synthetic grid")
    parser.add_argument("--top-shapes", type=int, default=96)
    parser.add_argument("--scanner", type=Path, default=Path(__file__).with_name("sft-gemm-scan.py"))
    args = parser.parse_args()
    if args.trace_run is not None and (args.merge_table is None or args.top_shapes < len(HIP_DEVICES)):
        parser.error("A traced scan requires the current GEMM table and at least four shapes")
    args.out.mkdir(parents=True)
    if args.trace_run is not None:
        scans, coverage = select_traced_shapes(args.trace_run, args.top_shapes)
        write_json(args.out / "coverage.json", coverage)
    else:
        grids = SFT_EXTRA_SCANS if args.workload == "sft-extra" else SCANS
        scans = {name: [record for dims in shapes for record in gemm_records(*dims)]
                 for name, shapes in grids.items()}
    lease_group = importlib.import_module("run-diamondhill").lease_group
    library = ROOT / "diamondhill-perf/runs/parity-lt-runtime-tuning/libtune.so"
    jobs = {}
    with lease_group(HIP_DEVICES):
        for device, (name, records) in zip(HIP_DEVICES, scans.items(), strict=True):
            trace = args.out / f"{name}-shapes.json"
            write_json(trace, {"gemms": records})
            env = {key: value for key, value in os.environ.items()
                   if key not in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(device)
            argv = [sys.executable, str(args.scanner.resolve(strict=True)),
                    "--trace", str(trace), "--top-shapes", str(len(records)), "--solutions", "64",
                    "--library", str(library), "--out", str(args.out / f"{name}.json"),
                    "--table", str(args.out / f"{name}.csv")]
            if args.trace_run is not None:
                argv.extend(("--base-table", str(args.merge_table.resolve(strict=True))))
            with (args.out / f"{name}.log").open("w") as log:
                jobs[name] = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        results = {label: process.wait() for label, process in jobs.items()}
    write_json(args.out / "progress.json", results)

    entries = {}
    for label, status in results.items():
        if status != 0:
            continue
        with (args.out / f"{label}.csv").open() as source:
            for row in csv.reader(source):
                key = tuple(row[:2])
                if key in entries and entries[key] != row:
                    raise ValueError(f"Inconsistent runtime or GEMM signatures for {key}")
                entries[key] = row
    kernels = sum(key[0] != "Validator" for key in entries)
    if args.merge_table is not None and kernels:
        with args.merge_table.open() as source:
            for row in csv.reader(source):
                key = tuple(row[:2])
                if key in entries and entries[key] != row:
                    if args.trace_run is None or row[0] == "Validator":
                        raise ValueError(f"The added table disagrees with the original on {key}")
                entries.setdefault(key, row)
    write_json(args.out / "summary.json", {
        "workload": "trace" if args.trace_run is not None else args.workload, "tuned_gemms": kernels,
        "total_gemms": sum(key[0] != "Validator" for key in entries),
    })
    if kernels:
        with (args.out / "tuned.csv").open("w") as destination:
            csv.writer(destination, lineterminator="\n").writerows(entries.values())
    if any(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Compare the matched single-GCD training runs and account for the GPU dispatch gaps."""

import csv
import io
import json
import runpy
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(ROOT.parent / "parity-dp4-rank-readiness" / "summarize.py"))["audit"]
RTX_4090_TPS = 49533.756
UPDATE_TOKENS = 524288


def dispatch_timeline():
    archive = ROOT.parent / "parity-writer-kv-rope" / "trace-baseline-379-hip2" / "kernel-trace.tar.gz"
    with tarfile.open(archive) as traces:
        member, = [entry for entry in traces.getmembers() if entry.name.endswith("_kernel_trace.csv")]
        windows = sorted((int(row["Start_Timestamp"]), int(row["End_Timestamp"]))
                         for row in csv.DictReader(io.TextIOWrapper(traces.extractfile(member))))
    busy = latest = 0
    for start, end in windows:
        busy += max(0, end - max(start, latest))
        latest = max(latest, end)
    span = latest - windows[0][0]
    return {"kernels": len(windows), "gpu_first_to_last_ms": span / 1e6, "busy_ms": busy / 1e6,
            "gaps_ms": (span - busy) / 1e6, "archive": str(archive.relative_to(ROOT.parent))}


def main():
    references = [
        ("211-ffn", ROOT / "update-8-211-hip4-control", ROOT / "update-8-211-hip4-staged"),
        ("379-ffn", ROOT / "update-8-379-hip6-control", ROOT / "update-8-379-hip6-staged"),
        ("379-all-projections", ROOT / "update-8-379-hip2-control-clean", ROOT / "update-8-379-hip2-staged-all"),
        ("211-native", ROOT / "update-8-211-hip4-control", ROOT / "update-8-211-hip4-native"),
        ("379-ffn-32", ROOT.parent / "parity-ffn-strides" / "train-32-padded-379-hip6",
         ROOT / "update-32-379-hip6-staged"),
    ]
    output = {"rtx_4090_tps": RTX_4090_TPS, "dispatch_timeline": dispatch_timeline(), "pairs": {}}
    for label, baseline, candidate in references:
        if not all((run / "done.json").exists() for run in (baseline, candidate)):
            continue
        a, b = (json.loads((run / "done.json").read_text()) for run in (baseline, candidate))
        output["pairs"][label] = {
            "baseline": str(baseline.relative_to(ROOT.parent)),
            "candidate": str(candidate.relative_to(ROOT.parent)),
            "baseline_tps": a["steady_tps"], "candidate_tps": b["steady_tps"],
            "throughput_delta_pct": 100 * (b["steady_tps"] / a["steady_tps"] - 1),
            "relative_to_rtx_4090_pct": 100 * b["steady_tps"] / RTX_4090_TPS,
            "current_update_seconds": UPDATE_TOKENS / b["steady_tps"],
            "rtx_4090_update_seconds": UPDATE_TOKENS / RTX_4090_TPS,
            "allocated_gib": [a["max_allocated_gib"], b["max_allocated_gib"]],
            "numerics": AUDIT(baseline, candidate),
        }
    (ROOT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()

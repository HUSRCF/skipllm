"""Summarize the full-update DP4 vocabulary synchronization trials, excluding audit steps."""

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STATE = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
METRICS = ("deep_ce", "short_ce", "router_bce", "grad_norm")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_state(reference, candidate):
    left, right = (read(run / "audit.json") for run in (reference, candidate))
    if left["step"] != right["step"]:
        raise ValueError("Compare audits from the same step")
    samples = list(zip(left["gradient_sample"], right["gradient_sample"], strict=True))
    curve = list(zip(lines(reference / "curve.jsonl"), lines(candidate / "curve.jsonl"), strict=True))
    assert all(a["step"] == b["step"] for a, b in curve)
    dev_left, dev_right = (lines(run / "dev.jsonl")[-1] for run in (reference, candidate))
    return {
        "step": left["step"],
        "matching_full_state": {name: left[name] == right[name] for name in STATE},
        "sample_gradient_relative_l2": math.sqrt(sum((a - b)**2 for a, b in samples)
                                                / sum(a**2 for a, _ in samples)),
        "max_training_deltas": {name: max(abs(a[name] - b[name]) for a, b in curve) for name in METRICS},
        "holdout_bpb_deltas": {name: dev_right[name] - dev_left[name]
                               for name in ("deep_bpb", "short_bpb", "threshold0_bpb")},
    }


def stats(rows):
    seconds = [row["seconds"] for row in rows]
    tokens = rows[0]["tokens"] // rows[0]["step"]
    return {"steps": [row["step"] for row in rows], "mean_step_ms": 1e3 * statistics.mean(seconds),
            "median_step_ms": 1e3 * statistics.median(seconds), "tokens_per_second": tokens / statistics.mean(seconds)}


def profile(path):
    steps = defaultdict(list)
    for row in read(path):
        steps[row["step"]].append(row)
    result = []
    for step, ranks in sorted(steps.items()):
        if len(ranks) != 4:
            raise ValueError(f"Update {step} has {len(ranks)} traced ranks")
        ready = [r["embedding_gradient_add_end_ns"] for r in ranks]
        last_collective = max(r["last_gradient_collective_end_ns"] for r in ranks)
        result.append({"step": step, "cross_rank_ready_gap_ms": (max(ready) - min(ready)) / 1e6,
                       "last_rank_to_collective_end_ms": (last_collective - max(ready)) / 1e6,
                       "overlap_pct_by_rank": [100 * r["overlap_fraction"] for r in ranks],
                       "collective_calls_by_rank": [r["collective_calls"] for r in ranks]})
    return result


def summarize(run):
    audit = read(run / "audit.json")
    done = read(run / "done.json")
    warmup = done["step"] - done["timed_steps"]
    rows = [r for r in lines(run / "curve.jsonl") if r["step"] > warmup and r["step"] != audit["step"]]
    report = stats(rows) | {"allocated_gib_per_gcd": done["max_allocated_gib"]}
    for line in (run / "step.log").read_text().splitlines():
        if line.startswith('{"vocab_overlap_audit"'):
            report["partition_audit"] = json.loads(line)
        if line.startswith('{"vocab_reduce_mode"'):
            report |= json.loads(line)
    if (run / "overlap.json").exists():
        report["profile"] = profile(run / "overlap.json")
    if report.get("vocab_reduce_mode") == "abba":
        by_step = {r["step"]: r for r in rows}
        slices = []
        early = []
        for start in range(warmup + 1, done["step"] - 2, 4):
            block = [by_step.get(step) for step in range(start, start + 4)]
            if all(row is not None for row in block):
                slices.extend((block[0], block[3]))
                early.extend((block[1], block[2]))
        report["late_slices"] = stats(slices)
        report["early_slices"] = stats(early)
        report["paired_block_savings_ms"] = [
            500 * sum(slices[i+j]["seconds"] - early[i+j]["seconds"] for j in range(2))
            for i in range(0, len(slices), 2)
        ]
    return report


def main():
    output = {"runs": {}, "paired": {}}
    for path in sorted(ROOT.glob("*/done.json")):
        run = path.parent
        output["runs"][run.name] = summarize(run)
    for names in (("run-default-a", "run-deferred", "run-few-ctas", "run-dda", "run-default-b"),
                  ("verify-early-audit", "verify-slice-audit"),
                  ("profile-control-trace", "profile-early-trace")):
        if names[0] not in output["runs"]:
            continue
        for name in names[1:]:
            if name in output["runs"]:
                output["paired"][name] = paired_state(ROOT / names[0], ROOT / name)
    (ROOT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()

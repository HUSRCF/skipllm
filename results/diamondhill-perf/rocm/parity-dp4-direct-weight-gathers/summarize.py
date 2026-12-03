"""Compare the FP32 collective schedules and their recorded training states."""

import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
STATE = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
TRAINING = ("step", "tokens", "deep_ce", "short_ce", "router_bce", "lr", "short_weight", "grad_norm")


def read(run, name):
    return json.loads((ROOT / run / f"{name}.json").read_text())


def records(run, name):
    return [json.loads(line) for line in (ROOT / run / f"{name}.jsonl").read_text().splitlines()]


def compare(reference, candidate):
    left, right = read(reference, "audit"), read(candidate, "audit")
    assert left["step"] == right["step"] and left["world"] == right["world"]
    before, after = records(reference, "curve"), records(candidate, "curve")
    assert len(before) == len(after)
    return {
        "complete_state_exact": {key: left[key] == right[key] for key in STATE},
        "measured_update": left["step"],
        "world": left["world"],
        "steps": len(before),
        "matching_training": all(all(a[key] == b[key] for key in TRAINING) for a, b in zip(before, after)),
        "matching_holdout": records(reference, "dev") == records(candidate, "dev"),
        "candidate_direct_weight_gathers_by_audit": right["direct_weight_gathers"],
    }


def timings(run):
    result = read(run, "done")
    return {key: result[key] for key in (
        "timed_steps", "steady_tps", "steady_wall_tps", "max_allocated_gib")}


def main():
    audit = compare("audit-overlap", "audit-overlap-direct")
    assert audit["candidate_direct_weight_gathers_by_audit"] > 0
    assert all(audit["complete_state_exact"].values())
    assert audit["matching_training"] and audit["matching_holdout"]

    abba = "timing-overlap-direct-abba"
    timed_steps = timings(abba)["timed_steps"]
    rows = records(abba, "curve")[-timed_steps:]
    assert len(rows) % 4 == 0 and rows[0]["step"] % 4 == 1
    direct = [row["seconds"] for row in rows if row["step"] % 4 in (2, 3)]
    original = [row["seconds"] for row in rows if row["step"] % 4 in (1, 0)]
    differences = [1000 * (mean(original[i:i + 2]) - mean(direct[i:i + 2]))
                   for i in range(0, len(direct), 2)]
    tokens = rows[1]["tokens"] - rows[0]["tokens"]
    metrics = compare("metrics-default-first", "metrics-overlap")
    assert all(metrics["complete_state_exact"].values())
    assert metrics["matching_training"] and metrics["matching_holdout"]
    default_first = timings("timing-default-first")
    default_last = timings("timing-default-last")
    default_tps = mean([default_first["steady_tps"], default_last["steady_tps"]])
    normal_holdout = records("timing-default-first", "dev")[-1]
    sharded_holdout = records(abba, "dev")[-1]
    metric_first = timings("metrics-default-first")
    metric_last = timings("metrics-default-last")
    metric_overlap = timings("metrics-overlap")
    metric_base_tps = mean([metric_first["steady_wall_tps"], metric_last["steady_wall_tps"]])
    output = {
        "dp4_sharded_weight_gathers": {
            "audit": audit,
            "default_first": default_first,
            "default_last": default_last,
            "default_repeat_audit": compare("timing-default-first", "timing-default-last"),
            "sharded_vs_default_audit": compare("timing-default-first", abba),
            "original_gather_tps": tokens / mean(original),
            "direct_gather_tps": tokens / mean(direct),
            "relative_change": mean(original) / mean(direct) - 1,
            "relative_direct_versus_default": tokens / mean(direct) / default_tps - 1,
            "paired_block_savings_ms": differences,
            "median_paired_savings_ms": median(differences),
            "updates_per_mode": len(direct),
            "holdout_versus_default": {key: sharded_holdout[key] - normal_holdout[key]
                                       for key in ("deep_bpb", "short_bpb", "threshold0_bpb")},
        },
        "dp2_metric_reduction": {
            "audit": metrics,
            "default_first": metric_first,
            "overlap": metric_overlap,
            "default_last": metric_last,
            "relative_overlap_wall_tps_change": metric_overlap["steady_wall_tps"] / metric_base_tps - 1,
        },
    }
    rendered = json.dumps(output, indent=2) + "\n"
    (ROOT / "summary.json").write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()

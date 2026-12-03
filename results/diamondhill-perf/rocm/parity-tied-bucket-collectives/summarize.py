"""Compare default and alternate oversized-bucket collectives on DiamondHill."""

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ("baseline-a", "reduce-broadcast", "scatter-gather", "split32", "baseline-b")
STATS = ("deep_ce", "short_ce", "router_bce", "grad_norm")
HASHES = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def gradient_error(audit, control):
    gradients = audit["gradient_sample"]
    reference = control["gradient_sample"]
    assert len(gradients) == len(reference)
    return math.sqrt(math.fsum((x - y)**2 for x, y in zip(gradients, reference))
                     / math.fsum(y**2 for y in reference))


def compare(name, base):
    path = ROOT / name
    done = json.loads((path / "done.json").read_text())
    audit = json.loads((path / "audit.json").read_text())
    curve = load_lines(path / "curve.jsonl")
    dev = load_lines(path / "dev.jsonl")
    control_curve, control_dev, control_audit = base
    assert len(curve) == len(control_curve) == 16
    assert len(dev) == len(control_dev) == 2
    assert all(all(a[k] == b[k] for k in ("step", "tokens", "lr", "short_weight"))
               for a, b in zip(curve, control_curve))
    assert audit["world"] == 8 and audit["step"] == 4
    if name in ("reduce-broadcast", "scatter-gather"):
        assert audit["large_bucket_collective"] == name and audit["large_bucket_calls"] == 4
    steps = [row["seconds"] for row in curve[4:]]
    assert len(steps) == done["timed_steps"]
    exact = {key: audit[key] == control_audit[key] for key in HASHES}
    return {
        "timed_steps": len(steps),
        "step_tps": done["steady_tps"],
        "wall_tps_including_eval": done["steady_wall_tps"],
        "median_step_ms": statistics.median(steps) * 1000,
        "peak_allocated_gib": done["max_allocated_gib"],
        "audit_exact_vs_baseline_a": exact,
        "gradient_sample_relative_l2": gradient_error(audit, control_audit),
        "max_training_delta": {
            key: max(abs(a[key] - b[key]) for a, b in zip(curve, control_curve)) for key in STATS
        },
        "identical_dev": dev == control_dev,
        "final_dev": dev[-1],
    }


def first_update():
    variants = ("baseline", "reduce-broadcast", "scatter-gather", "split32")
    audits = {mode: json.loads((ROOT / f"first-{mode}" / "audit.json").read_text()) for mode in variants}
    control = audits["baseline"]
    assert all(audit["step"] == 1 and audit["world"] == 8
               and audit["before_sha256"] == control["before_sha256"] for audit in audits.values())
    return {mode: {"same_clipped_gradient": audit["gradient_sha256"] == control["gradient_sha256"],
                   "relative_l2_clipped_gradient_sample": gradient_error(audit, control),
                   "same_updated_weights": audit["after_sha256"] == control["after_sha256"],
                   "same_adamw_moments": audit["moment_sha256"] == control["moment_sha256"]}
            for mode, audit in audits.items()}


if __name__ == "__main__":
    baseline = ROOT / RUNS[0]
    control = (load_lines(baseline / "curve.jsonl"), load_lines(baseline / "dev.jsonl"),
               json.loads((baseline / "audit.json").read_text()))
    runs = {name: compare(name, control) for name in RUNS}
    mean = statistics.mean(runs[name]["step_tps"] for name in (RUNS[0], RUNS[-1]))
    for result in runs.values():
        result["step_tps_change_percent_vs_baseline_mean"] = (result["step_tps"] / mean - 1) * 100
    report = {"baseline_mean_tps": mean, "runs": runs}
    if (ROOT / "first-split32" / "done.json").is_file():
        report["first_update_audit"] = first_update()
    collective_modes = ("all-reduce", "reduce-broadcast", "reduce-scatter-all-gather", "broadcast")
    if (ROOT / "micro" / "broadcast.json").is_file():
        report["collectives_microbenchmark"] = {
            mode: json.loads((ROOT / "micro" / f"{mode}.json").read_text()) for mode in collective_modes
        }
    output = json.dumps(report, indent=2) + "\n"
    (ROOT / "summary.json").write_text(output)
    print(output, end="")

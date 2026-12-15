"""Cross-check paired supervision and the two hardware probe windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text())


def curve(folder):
    return [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()]


def summarize(path, schedule):
    design = load(path / "design.json")
    benchmark = load(path / "benchmark.json")
    rows = curve(path)
    if len(rows) != design["total_steps"] or [row["step"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Incomplete or repeated probe steps in {path}")
    if (design["frozen_schedule_sha256"] != schedule or design["world"] != 8
            or design["schedule_world"] != 4 or not design["split_replay_ranks"]
            or design["math_questions_per_step"] != 64 or design["fineweb_rows_per_step"] != 4):
        raise ValueError(f"Frozen data or rank geometry differs in {path}")
    fields = ("grad_norm", "math_deep_ce", "math_inter_ce", "math_short_kl", "fineweb_4096_ce", "route_loss")
    if not all(math.isfinite(row[field]) for field in fields for row in rows):
        raise ValueError(f"Non-finite losses or gradients in {path}")
    if rows[-1]["fineweb_supervised_tokens"] != len(rows) * 4 * 4096:
        raise ValueError(f"Replay exposure count differs in {path}")
    steps = benchmark["timed_steps"]
    total = benchmark["seconds"]
    step_seconds = [right["wall_sec"] - left["wall_sec"]
                    for left, right in zip(rows[-steps - 1:-1], rows[-steps:], strict=True)]
    return design, rows, {
        "first_update_offset": design["benchmark_start_offset"], "timed_updates": steps,
        "seconds_per_update": total / steps, "timed_wall_seconds": total,
        "median_update_seconds": median(step_seconds), "slowest_update_seconds": max(step_seconds),
        "peak_reserved_gib": benchmark["max_reserved_gib"], "peak_allocated_gib": benchmark["max_allocated_gib"],
        "benchmark_sha256": hashlib.sha256((path / "benchmark.json").read_bytes()).hexdigest(),
        "curve_sha256": hashlib.sha256((path / "curve.jsonl").read_bytes()).hexdigest(),
    }


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("primary", type=Path)
parser.add_argument("stress", type=Path)
parser.add_argument("schedule", type=Path)
parser.add_argument("code_manifest", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--chunk", type=int, required=True)
args = parser.parse_args()

schedule_sha256 = hashlib.sha256(args.schedule.read_bytes()).hexdigest()
design, primary_rows, primary = summarize(args.primary, schedule_sha256)
stress_design, _, stress = summarize(args.stress, schedule_sha256)
if primary["first_update_offset"] != 0 or stress["first_update_offset"] <= 0:
    raise ValueError("The two probe windows must span distinct updates")
for field in ("math_pad_to_multiple", "batch_fixed_tails", "fused_9b_sft", "mode",
              "layer_checkpoint_threshold", "pipelined_adamw_gib"):
    if design.get(field) != stress_design.get(field):
        raise ValueError(f"Probe settings differ for {field}")
reference = curve(args.reference)
token_fields = ("math_supervised_tokens", "fineweb_supervised_tokens")
same_tokens = all(old[key] == new[key] for old, new in zip(reference, primary_rows) for key in token_fields)
first_ce_fields = ("math_deep_ce", "math_inter_ce", "math_short_ce", "math_short_kl", "fineweb_4096_ce", "route_loss")
first_ce_differences = {key: primary_rows[0][key] - reference[0][key] for key in first_ce_fields}
first_relative_grad_norm = primary_rows[0]["grad_norm"] / reference[0]["grad_norm"] - 1
mean_seconds = (primary["timed_wall_seconds"] + stress["timed_wall_seconds"]) / (
    primary["timed_updates"] + stress["timed_updates"])
max_gib = max(primary["peak_reserved_gib"], stress["peak_reserved_gib"])
passed = (same_tokens and max(map(abs, first_ce_differences.values())) <= .025
          and abs(first_relative_grad_norm) <= .02 and mean_seconds <= 16.0
          and max(primary["seconds_per_update"], stress["seconds_per_update"]) <= 17.0 and max_gib < 59.0)
result = {
    "passed": passed, "primary": primary, "long_context_probe": stress,
    "mean_seconds_per_update": mean_seconds, "peak_reserved_gib": max_gib,
    "same_supervision_token_counts": same_tokens, "first_ce_differences": first_ce_differences,
    "first_grad_norm_relative_difference": first_relative_grad_norm,
    "schedule_sha256": schedule_sha256,
    "code_manifest_sha256": hashlib.sha256(args.code_manifest.read_bytes()).hexdigest(),
    "recipe": {
        "chunk": args.chunk, "math_pad": design["math_pad_to_multiple"],
        "layer_checkpoint": design.get("layer_checkpoint_threshold", 640),
        "optimizer_gib": design["pipelined_adamw_gib"],
        "batch_tails": design["batch_fixed_tails"],
    },
}
args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
print(json.dumps(result, indent=2, allow_nan=False))
raise SystemExit(0 if passed else 42)

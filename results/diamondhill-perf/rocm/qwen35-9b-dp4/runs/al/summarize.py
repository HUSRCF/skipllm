"""Verify paired 4096-token updates and summarize the new checkpoint threshold."""

from collections import Counter
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def verify_arm(root, name, threshold):
    path = root / name
    assert (root / f"{name}.exit").read_text().strip() == "0"
    design = read(path / "design.json")
    assert design["layer_checkpoint_threshold"] == 1024
    assert design.get("checkpoint_interleaved_threshold") == threshold
    assert design["context"] == 4096 and design["pipelined_adamw_gib"] == 9
    widths = Counter()
    recomputed = 0
    for rank in range(design["world"]):
        rows = read(path / f"benchmark-middle-rank-{rank}.json")
        assert sum(row["calls"] for row in rows) == 54
        for row in rows:
            if threshold is None:
                assert row["recomputed"] == (row["sequence"] > 1024)
            else:
                assert row["recomputed"] == (row["gathered"] > threshold)
            widths[row["sequence"], row["gathered"]] += row["calls"]
            if row["recomputed"]:
                recomputed += row["calls"]
    return read(path / "benchmark.json"), widths, recomputed


def match(before, after):
    omitted = {"wall_sec", "memory_gib"}

    def curve(root):
        return [{key: val for key, val in json.loads(line).items() if key not in omitted}
                for line in (root / "curve.jsonl").read_text().splitlines()]

    first, second = [read(path / "benchmark.json") for path in (before, after)]
    design_before, design_after = [read(path / "design.json") for path in (before, after)]
    for config in (design_before, design_after):
        config.pop("checkpoint_interleaved_threshold", None)
        config.pop("retain_replay_vocab_rows", None)
    assert design_before == design_after
    assert all(first[key] == second[key] for key in ("timed_steps", "input_tokens", "supervised_tokens"))
    assert curve(before) == curve(after)
    for step in (0, 4):
        name = f"subval-step-{step}.json"
        assert read(before / name) == read(after / name)
    assert first["sampled_weights_sha256"] == second["sampled_weights_sha256"]
    full = "full_weights_sha256"
    if full in first and full in second:
        assert first[full] == second[full]
        assert first["parameter_bytes"] == second["parameter_bytes"] > 17_000_000_000
        return first[full]
    return None


def main():
    root, prior = (Path(arg) for arg in sys.argv[1:])
    assert (root / "overall-threshold").read_text().strip() == "0"
    before, before_widths, before_recomputed = verify_arm(root, "normal-before", None)
    after, after_widths, after_recomputed = verify_arm(root, "normal-after", None)
    tuned, tuned_widths, tuned_recomputed = verify_arm(root, "normal-1536", 1536)
    stress, stress_widths, stress_recomputed = verify_arm(root, "stress-1536", 1536)
    assert before_widths == tuned_widths == after_widths
    assert before_recomputed == after_recomputed == 24 and tuned_recomputed == 0
    assert before_widths[4096, 1318] == 24
    full_sha = match(root / "normal-before", root / "normal-1536")
    assert full_sha == match(root / "normal-after", root / "normal-1536")
    stress_prior = prior / "4096-stress-all-budget9"
    match(stress_prior, root / "stress-1536")
    stress_before = read(stress_prior / "benchmark.json")
    normal_reference = (before["seconds"] + after["seconds"]) / 2
    stress_prev_recomputed = sum(calls for (seq, _), calls in stress_widths.items() if seq > 1024)
    assert stress_prev_recomputed > stress_recomputed > 0
    summary = dict(
        normal=dict(before=before, candidate=tuned, after=after, same_curve_and_validation=True,
                    same_full_weight_hash=full_sha, saved_checkpoints=before_recomputed-tuned_recomputed,
                    vs_control_mean=normal_reference / tuned["seconds"],
                    vs_faster_control=min(before["seconds"], after["seconds"]) / tuned["seconds"]),
        stress=dict(reference=stress_before, candidate=stress, same_curve_validation_and_sampled_weights=True,
                    saved_checkpoints=stress_prev_recomputed-stress_recomputed,
                    retained_checkpoints=stress_recomputed,
                    vs_existing_reference=stress_before["seconds"] / stress["seconds"]),
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

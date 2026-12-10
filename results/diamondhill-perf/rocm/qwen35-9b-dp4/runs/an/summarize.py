"""Compare replay-cache capacity with two fresh controls and exact model states."""

import json
from pathlib import Path
import re
import sys


def read(path):
    return json.loads(path.read_text())


def load_arm(root, name, rows):
    run = root / name
    assert (root / f"{name}.exit").read_text().strip() == "0"
    design = read(run / "design.json")
    assert design.pop("retain_replay_vocab_rows") == rows
    assert design["context"] == 4096 and design["pipelined_adamw_gib"] == 9
    bench = read(run / "benchmark.json")
    assert bench["timed_steps"] == 4 and bench["parameter_bytes"] > 17_000_000_000
    curve = [json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in curve] == list(range(1, 7))
    excluded = {"wall_sec", "memory_gib"}
    verified = dict(
        design=design,
        curve=[{key: value for key, value in row.items() if key not in excluded} for row in curve],
        subval=[read(run / f"subval-step-{step}.json") for step in (0, 6)],
        benchmark={key: bench[key] for key in (
            "timed_steps", "input_tokens", "supervised_tokens", "full_weights_sha256",
        )},
    )
    replay = []
    for rank in range(design["world"]):
        samples = read(run / f"benchmark-replay-memory-rank-{rank}.json")
        assert [(row["step"], row["microbatch"]) for row in samples] == [
            (step, micro) for step in range(3, 7) for micro in (0, 1)
        ]
        replay.extend(samples)
    memory = {key: max(row[key] for row in replay) / 2**30 for key in ("allocated", "reserved")}
    step_seconds = [round(current["wall_sec"] - previous["wall_sec"], 2)
                    for previous, current in zip(curve[1:-1], curve[2:], strict=True)]
    return dict(rows_per_path=rows, end_of_replay_forward_gib=memory, benchmark=bench,
                rank0_timed_step_seconds=step_seconds), verified


def main():
    root = Path(sys.argv[1])
    assert (root / "overall-full-cache").read_text().strip() == "0"
    baseline_before, expected = load_arm(root, "half-before", 2048)
    baseline_after, expected_after = load_arm(root, "half-after", 2048)
    assert expected == expected_after, "The two controls must be numerically identical"
    full_oom = (root / "full.exit").read_text().strip() != "0"
    if full_oom:
        assert re.search(r"OutOfMemoryError|(?:HIP|CUDA) out of memory", (root / "full.log").read_text(), re.I)
    candidate, actual = (load_arm(root, "three-quarters", 3072) if full_oom else
                         load_arm(root, "full", 4096))
    first, last, tested = (arm["benchmark"]["seconds"] for arm in (baseline_before, baseline_after, candidate))
    before_steps, after_steps, tested_steps = (
        arm["rank0_timed_step_seconds"] for arm in (baseline_before, baseline_after, candidate)
    )
    paired_step_savings = [round((a+b)/2-c, 3) for a, b, c in zip(
        before_steps, after_steps, tested_steps, strict=True,
    )]
    result = dict(
        full_oom=full_oom, baseline_before=baseline_before, candidate=candidate, baseline_after=baseline_after,
        speed_vs_control_mean=(first+last)/2/tested, speed_vs_faster_control=min(first,last)/tested,
        rank0_seconds_saved_per_paired_step=paired_step_savings,
        same_configuration=expected["design"] == actual["design"],
        same_step_metrics=expected["curve"] == actual["curve"],
        same_validation=expected["subval"] == actual["subval"],
        same_workload_and_full_weights=expected["benchmark"] == actual["benchmark"],
    )
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

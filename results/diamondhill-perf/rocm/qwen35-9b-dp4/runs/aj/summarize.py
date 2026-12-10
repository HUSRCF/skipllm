"""Check context coverage, completed updates, and the paired replay benchmark."""

import json
import math
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_text())


def arm_results(root, label, variant, *, name=None):
    if name is None:
        name = f"{label}-all"
        if (root / f"{name}.exit").read_text().strip() != "0":
            name += "-budget7"
    assert (root / f"{name}.exit").read_text().strip() == "0"
    path = root / name
    design = read(path / "design.json")
    bench = read(path / "benchmark.json")
    records = [json.loads(line) for line in (path / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in records] == [1, 2, 3, 4]
    context = int(label.split("-")[0])
    assert design["context"] == context and design["zero_parameter_sync"] == "all-gather"
    assert all(math.isfinite(row[f"fineweb_{context}_ce"]) and math.isfinite(row["grad_norm"])
               for row in records)
    assert records[-1]["fineweb_supervised_tokens"] == context * 8 * 4
    assert bench["timed_steps"] == 3
    sample = [record for update in variant for micro in update for record in micro]
    assert records[-1]["math_supervised_tokens"] == sum(row["supervised"] for row in sample)
    shapes = {
        "long_math_examples": sum(row["length"] == context for row in sample),
        "math_max_supervised": max(row["supervised"] for row in sample),
        "math_max_length": max(row["length"] for row in sample),
    }
    summary = dict(name=name, steps=4, context=context, seconds_per_timed_step=bench["seconds"] / 3,
                   **shapes, **bench)
    return summary, records


def compare_width(root, label, reference, ref_records, *, official=False):
    name = f"{label}-width-official" if official else f"{label}-width"
    trial = root / ("official" if official else "width") / name
    status = int((trial.parent / f"{name}.exit").read_text())
    if status:
        return {"exit": status}
    bench = read(trial / "benchmark.json")
    reference_path = root / reference["name"]
    records = [json.loads(line) for line in (trial / "curve.jsonl").read_text().splitlines()]
    omit = {"wall_sec", "memory_gib"}
    metrics = [{key: value for key, value in row.items() if key not in omit} for row in records]
    reference_metrics = [{key: value for key, value in row.items() if key not in omit} for row in ref_records]
    for key in ("timed_steps", "input_tokens", "supervised_tokens"):
        assert bench[key] == reference[key]
    config = read(trial / "design.json")
    if official:
        assert config.pop("checkpoint_interleaved_by_width") is True
    assert config == read(reference_path / "design.json")
    return dict(
        exit=0, **bench,
        throughput_ratio=bench["input_tokens_per_second"] / reference["input_tokens_per_second"],
        equal_step_metrics=metrics == reference_metrics,
        equal_sampled_weights=(bench["sampled_weights_sha256"] == reference["sampled_weights_sha256"]),
        equal_heldout=all(read(trial / f"subval-step-{step}.json") ==
                          read(reference_path / f"subval-step-{step}.json") for step in (0, 4)),
    )


def main():
    root = Path(sys.argv[1])
    plan = read(root / "math-shape-plan.json")
    results = {key: arm_results(root, key, rows) for key, rows in plan.items()}
    assert plan["1024"] == plan["2048"]
    assert results["2048-stress"][0]["long_math_examples"] > 0
    assert results["2048-stress"][0]["math_max_supervised"] > 1536
    summary = {key: result for key, (result, _) in results.items()}
    summary["matched_replay"] = {
        "step_time_ratio_2048_vs_1024": (summary["2048"]["seconds_per_timed_step"]
                                        / summary["1024"]["seconds_per_timed_step"]),
        "input_throughput_ratio_2048_vs_1024": (summary["2048"]["input_tokens_per_second"]
                                               / summary["1024"]["input_tokens_per_second"]),
    }
    if (root / "width-finished").is_file():
        summary["gather_width"] = {key: compare_width(root, key, *results[key])
                                   for key in ("2048", "2048-stress")}
    if (root / "official-finished").is_file():
        summary["official_gather_width"] = compare_width(root, "2048", *results["2048"], official=True)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

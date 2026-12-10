"""Verify the 4096 math vocabulary experiment on all four ranks."""

from collections import Counter
import importlib.util
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-preflight").read_text().strip() == "0"
    assert (root / "overall-train").read_text().strip() == "0"
    schedule = read(root / "schedule.json")
    cases = [row for rank in range(4) for row in read(root / f"tail-{rank}.json")]
    fast = read(root / "fast-sizes.json")
    assert sorted(map(int, schedule["chunks"])) == sorted(row["rows"] for row in cases)
    assert fast == sorted(row["rows"] for row in cases if not row["bits_different"] and not row["spilled_registers"]
                          and row["fused"]["median_ms"] < row["stock"]["median_ms"])
    reader = load_module("reader", root.parent / "ao/summarize.py")
    phase = load_module("phase", root.parent / "ar/summarize.py")
    metric = load_module("metric", root.parent / "ay/summarize.py")
    candidate, actual = reader.load_arm(root, "fused", 0, verify_writer=False)
    reference, expected = reader.load_arm(root, "reference", 0, verify_writer=False)
    prior, prior_values = reader.load_arm(root.parent / "ay", "reference", 0, verify_writer=False)
    assert prior_values == expected
    assert actual["config"].pop("fused_math_vocab_chunk_sizes") == fast
    assert expected["config"] == actual["config"]

    counts = Counter()
    upper_bound = Counter({int(k): v for k, v in schedule["chunks"].items()})
    for rank in range(actual["config"]["world"]):
        loaded = Counter({int(k): v for k, v in read(root / "fused" /
                                                   f"benchmark-fused-math-rank-{rank}.json").items()})
        assert loaded and set(loaded) <= set(fast)
        counts.update(loaded)
    for row in schedule["microbatches"]:
        assert row["rank"] in range(4) and row["step"] in range(2, 7)
        assert all(size >= 1 for size in row["chunk_rows"])
    assert counts[128] > 0 and sum(counts.values()) - counts[128] > 0
    assert all(value <= upper_bound[size] for size, value in counts.items())
    # Each eligible math microbatch publishes one stock GEMM plus ordered additions.
    assert sum(counts.values()) <= sum(upper_bound.values()) - len(schedule["microbatches"])

    for arm, data in (("fused", candidate), ("reference", reference)):
        data["median_stage_ms"] = phase.stage_times(root / arm, actual["config"]["world"], range(3, 7))
    for key in ("input_tokens", "supervised_tokens"):
        assert actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
    same = {key: actual[key] == expected[key] for key in expected}
    summary = dict(
        preflight=dict(shapes=len(cases), fast_exact_shapes=len(fast), fast_row_sizes=fast,
                       shapes_with_numerical_differences=sum(row["bits_different"] > 0 for row in cases),
                       full_chunk=next(row for row in cases if row["rows"] == 128),
                       eligible_math_microbatches=len(schedule["microbatches"]),
                       ordered_additions=sum(upper_bound.values()) - len(schedule["microbatches"]),
                       observed_fused_additions=sum(counts.values()), fused_full_chunks=counts[128],
                       fused_tail_chunks=sum(counts.values()) - counts[128]),
        candidate=candidate, reference=reference, prior=prior, same=same,
        max_step_deltas=metric.compare_metrics(expected["metrics"], actual["metrics"]),
        final_validation_deltas={
            key: actual["validation"][-1][key] - value
            for key, value in expected["validation"][-1].items() if isinstance(value, float)
        },
        speed_vs_reference=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
        speed_vs_prior=prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

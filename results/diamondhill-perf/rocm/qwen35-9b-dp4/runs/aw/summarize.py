"""Verify SwiGLU operator parity and matched DP4 updates."""

import importlib.util
import json
from pathlib import Path
import sys


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(sys.argv[1])
    assert (root / "overall-operators").read_text().strip() == "0"
    assert (root / "overall-train").read_text().strip() == "0"
    chosen = ["direct", 4096, 8]
    operators = []
    for index in range(4):
        trial = read(root / f"part-{index}.json")
        matched = [r for r in trial["candidates"] if r["config"] == chosen]
        assert len(matched) == 1
        selected, = matched
        assert all(v["bit_differences"] == 0 for v in selected["parity"].values())
        operators.append(dict(shape=trial["shape"], exhaustive_finite=trial["exhaustive_finite"],
                              stock_ms=trial["stock_ms"], selected=selected))

    helper = import_file("reader", root.parent / "ao/summarize.py")
    phases = import_file("phase", root.parent / "ar/summarize.py")
    reference, expected = helper.load_arm(root, "reference", 0, verify_writer=False)
    prior, previous = helper.load_arm(root.parent / "av", "fused-cli", 0, verify_writer=False)
    assert expected == previous
    candidate, measured = helper.load_arm(root, "fused", 0, verify_writer=False)
    assert measured["config"].pop("fused_eager_swiglu") == dict(block=4096, waves=8, minimum_length=1024)
    assert expected["config"] == measured["config"]
    assert expected["config"]["fused_replay_vocab_gradient"]
    assert all(expected["workload_and_weights"][key] == measured["workload_and_weights"][key]
               for key in ("input_tokens", "supervised_tokens"))
    candidate["same_metrics"] = measured["metrics"] == expected["metrics"]
    candidate["same_validation"] = measured["validation"] == expected["validation"]
    candidate["same_full_weights"] = measured["workload_and_weights"] == expected["workload_and_weights"]
    ranks = measured["config"]["world"]
    counts = [read(root / "fused" / f"benchmark-fused-swiglu-rank-{rank}.json") for rank in range(ranks)]
    for rank in counts:
        assert set(rank) == {"1318", "4096"} and all(v > 0 for v in rank.values())
    candidate["calls_by_length_per_rank"] = counts
    candidate["speed_vs_reference"] = reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"]
    candidate["speed_vs_prior"] = prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"]
    for name, arm in (("fused", candidate), ("reference", reference)):
        arm["median_stage_ms"] = phases.stage_times(root / name, ranks, range(3, 7))
    report = dict(operators=operators, candidate=candidate, reference=reference, prior=prior)
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Verify long-sequence RMSNorm parity and same-workload timing."""

import importlib.util
import json
from pathlib import Path
import sys


def load_module(name, path):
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
    operators = []
    selected = (["full", 512, 4], ["full", 2048, 8], ["full", 2048, 8], ["full", 512, 4])
    for index, config in enumerate(selected):
        trial = read(root / f"part-{index}.json")
        fused, = (r for r in trial["candidates"] if r["config"] == config)
        assert all(metric["bit_differences"] == 0 for metric in fused["parity"].values())
        operators.append(dict(shape=trial["shape"], stress=trial["stress"],
                              stock_ms=trial["stock_ms"], selected=fused))

    helper = load_module("reader", root.parent / "ao/summarize.py")
    phases = load_module("phase", root.parent / "ar/summarize.py")
    reference, expected = helper.load_arm(root, "reference", 0, verify_writer=False)
    prior, previous = helper.load_arm(root.parent / "aw", "reference", 0, verify_writer=False)
    assert expected == previous
    candidate, measured = helper.load_arm(root, "fused", 0, verify_writer=False)
    assert measured["config"].pop("fused_eager_rms") == dict(long=[512, 4], mid=[2048, 8], minimum_length=1024)
    assert expected["config"] == measured["config"]
    assert expected["config"]["fused_replay_vocab_gradient"]
    assert all(expected["workload_and_weights"][key] == measured["workload_and_weights"][key]
               for key in ("input_tokens", "supervised_tokens"))
    candidate["same_metrics"] = measured["metrics"] == expected["metrics"]
    candidate["same_validation"] = measured["validation"] == expected["validation"]
    candidate["same_full_weights"] = measured["workload_and_weights"] == expected["workload_and_weights"]
    ranks = measured["config"]["world"]
    counts = [read(root / "fused" / f"benchmark-fused-rms-rank-{rank}.json") for rank in range(ranks)]
    for rank in counts:
        assert set(rank) == {"1318", "4096"} and all(v > 0 for v in rank.values())
    candidate["calls_by_length_per_rank"] = counts
    candidate["speed_vs_reference"] = reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"]
    candidate["speed_vs_prior"] = prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"]
    candidate["end_forward_saved_allocated_gib"] = (
        reference["end_of_replay_forward_gib"]["allocated"]
        - candidate["end_of_replay_forward_gib"]["allocated"]
    )
    for name, arm in (("fused", candidate), ("reference", reference)):
        arm["median_stage_ms"] = phases.stage_times(root / name, ranks, range(3, 7))
    record = dict(operators=operators, candidate=candidate, reference=reference, prior=prior)
    (root / "summary.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

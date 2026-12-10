"""Verify 9B Writer pairing coverage, timing and effect on training values."""

from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import re
import sys


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text())


def compare_metrics(baseline, candidate):
    maxima = defaultdict(float)
    for a, b in zip(baseline, candidate, strict=True):
        assert a.keys() == b.keys()
        for key, value in a.items():
            if isinstance(value, float):
                maxima[key] = max(maxima[key], abs(b[key] - value))
            else:
                assert value == b[key], key
    return dict(maxima)


def main():
    root = Path(sys.argv[1])
    schedule = read(root / "schedule.json")
    assert (root / "overall-math-pairs").read_text().strip() == "0"
    if schedule["timed_pairs"] == 0:
        (root / "summary.json").write_text(json.dumps(dict(schedule=schedule), indent=2) + "\n")
        return
    helper = load_module("reader", root.parent / "ao/summarize.py")
    phase = load_module("phase", root.parent / "ar/summarize.py")
    prior, prior_values = helper.load_arm(root.parent / "ax", "reference", 0, verify_writer=False)
    reference, expected = helper.load_arm(root, "reference", 0, verify_writer=False)
    assert prior_values == expected
    assert reference["benchmark"]["writer_pairs"] == 0
    ranks = expected["config"]["world"]
    reference["median_stage_ms"] = phase.stage_times(root / "reference", ranks, range(3, 7))
    status = int((root / "paired-writer.exit").read_text())
    if status:
        errors = [line.strip()[:1200] for line in (root / "paired-writer.log").read_text().splitlines()
                  if re.search(r"out of memory", line, re.I)]
        assert errors
        candidate = {"oom": True, "errors": list(dict.fromkeys(errors))}
    else:
        candidate, actual = helper.load_arm(root, "paired-writer", 0, verify_writer=False)
        assert actual["config"].pop("pair_equal_writer") is True
        assert actual["config"].pop("scheduled_writer_pairs") == sum(len(r["pairs"]) for r in schedule["records"])
        assert expected["config"].pop("pair_equal_writer") is False
        assert expected["config"].pop("scheduled_writer_pairs") == 0
        assert actual["config"] == expected["config"]
        assert candidate["benchmark"]["writer_pairs"] == schedule["timed_pairs"]
        assert all(actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
                   for key in ("input_tokens", "supervised_tokens"))
        candidate["starts_with_same_validation"] = expected["validation"][0] == actual["validation"][0]
        candidate["same_metrics"] = actual["metrics"] == expected["metrics"]
        candidate["same_final_validation"] = actual["validation"][-1] == expected["validation"][-1]
        candidate["same_full_weights"] = actual["workload_and_weights"] == expected["workload_and_weights"]
        candidate["max_step_deltas"] = compare_metrics(expected["metrics"], actual["metrics"])
        candidate["final_validation_deltas"] = {
            key: actual["validation"][-1][key] - value
            for key, value in expected["validation"][-1].items() if isinstance(value, float)
        }
        candidate["median_stage_ms"] = phase.stage_times(root / "paired-writer", ranks, range(3, 7))
        candidate["speed_vs_reference"] = reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"]
        candidate["speed_vs_prior"] = prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"]
        candidate["oom"] = False
    summary = dict(schedule=schedule, candidate=candidate, reference=reference, prior=prior)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

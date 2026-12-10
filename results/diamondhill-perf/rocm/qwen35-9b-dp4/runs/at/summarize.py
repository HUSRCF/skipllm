"""Compare checkpoint grouping with the prior and a fresh single-layer reference."""

import importlib.util
import json
from pathlib import Path
import re
from statistics import median
import sys


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired_replay_memory(root, reference, candidate, ranks):
    def read(folder, rank):
        path = root / folder / f"benchmark-replay-memory-rank-{rank}.json"
        rows = json.loads(path.read_text())
        return {(row["step"], row["microbatch"]): row["allocated"] for row in rows}

    savings = []
    for rank in range(ranks):
        original, grouped = read(reference, rank), read(candidate, rank)
        assert original.keys() == grouped.keys()
        savings.extend((original[key] - grouped[key]) / 2**30 for key in original)
    return dict(points=len(savings), minimum_gib=min(savings), median_gib=median(savings), maximum_gib=max(savings))


def main():
    root = Path(sys.argv[1])
    helper = load_module("reader", root.parent / "ao/summarize.py")
    phases = load_module("phases", root.parent / "ar/summarize.py")
    assert (root / "overall-ckpt-group").read_text().strip() == "0"
    before, first = helper.load_arm(root.parent / "as", "reference", 0, verify_writer=False)
    reference, expected = helper.load_arm(root, "reference", 0, verify_writer=False)
    assert expected["config"].pop("checkpoint_group_size") == 1
    assert expected == first
    reference["median_stage_ms"] = phases.stage_times(root / "reference", expected["config"]["world"], range(3, 7))

    if (root / "group-2.exit").read_text().strip() == "0":
        candidate, actual = helper.load_arm(root, "group-2", 0, verify_writer=False)
        assert actual["config"].pop("checkpoint_group_size") == 2
        assert actual["config"] == expected["config"]
        assert all(actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
                   for key in ("input_tokens", "supervised_tokens"))
        candidate["same_metrics"] = actual["metrics"] == expected["metrics"]
        candidate["same_validation"] = actual["validation"] == expected["validation"]
        candidate["same_full_weights"] = actual["workload_and_weights"] == expected["workload_and_weights"]
        candidate["median_stage_ms"] = phases.stage_times(root / "group-2", actual["config"]["world"], range(3, 7))
        candidate["end_forward_paired_memory_savings"] = paired_replay_memory(
            root, "reference", "group-2", actual["config"]["world"],
        )
        controls = [arm["benchmark"]["seconds"] for arm in (before, reference)]
        seconds = candidate["benchmark"]["seconds"]
        candidate["speed_vs_current_reference"] = controls[1] / seconds
        candidate["speed_vs_reference_mean"] = sum(controls) / len(controls) / seconds
        candidate["speed_vs_faster_reference"] = min(controls) / seconds
        candidate["oom"] = False
    else:
        log = (root / "group-2.log").read_text()
        errors = [line.strip()[:1200] for line in log.splitlines()
                  if re.search(r"out of memory", line, re.I)]
        assert errors
        candidate = {"oom": True, "errors": list(dict.fromkeys(errors))}
    report = dict(group_size=2, minimum_grouped_sequence=4096, candidate=candidate,
                  previous_reference=before, current_reference=reference,
                  cpu=helper.read(root / "cpu-parity.json"))
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

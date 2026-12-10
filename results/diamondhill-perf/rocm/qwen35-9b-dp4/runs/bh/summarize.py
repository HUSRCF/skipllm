"""Validate the lifetime-managed stream against both earlier SFT arms."""

import importlib.util
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-lifetime").read_text().strip() == "0"
    probes = []
    for rank in range(4):
        row, = read(root / f"overlap-{rank}.json")
        assert row["bitwise_equal"] and row["depth"] == 1 and row["cloned_upstream"]
        probes.append(row)
    spec = importlib.util.spec_from_file_location("production_summary", root.parent / "be/summarize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    arms = {}
    expected = None
    for name, directory in (("lifetime", root), ("overlap", root.parent / "bg"), ("paired", root.parent / "bg")):
        result, exact = module.load(directory, name, True)
        if name != "paired":
            assert exact["config"].pop("replay_weight_stream_depth") == 1
            counts = [read(directory / name / f"benchmark-side-stream-rank-{rank}.json") for rank in range(4)]
            assert counts == [dict(calls=470, depth=1)] * 4
        if expected is None:
            expected = exact
        else:
            assert exact == expected
        arms[name] = result
    baseline = arms["paired"]["benchmark"]["seconds"]
    summary = dict(
        operator=dict(serial_ms=median(row["single_ms"] for row in probes),
                      lifetime_ms=median(row["overlap_ms"] for row in probes), bitwise_equal=True),
        arms=arms, bitwise_equal=True,
        ratio_vs_paired={name: baseline / entry["benchmark"]["seconds"] for name, entry in arms.items()},
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

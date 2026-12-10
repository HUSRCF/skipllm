"""Verify DeltaNet intermediate reuse on DiamondHill, by operator and full update."""

from collections import defaultdict
import importlib.util
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def median_timings(probes):
    return {
        arm: {key: median(record["timings"][arm][key] for record in probes)
              for key in probes[0]["timings"][arm]}
        for arm in ("stock", "reuse")
    }


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-gdn").read_text().strip() == "0"
    assert (root / "overall-train").read_text().strip() == "0"
    probes = defaultdict(list)
    for rank in range(4):
        probe = read(root / f"gdn-{rank}.json")
        assert probe["rank"] == rank and probe["cases"] == 6 and probe["bitwise_equal"]
        assert len(probe["samples"]["stock"]) == len(probe["samples"]["reuse"]) == 14
        probes[probe["length"]].append(probe)
    assert set(probes) == {1318, 4096} and all(len(rows) == 2 for rows in probes.values())
    reader = load_module("reader", root.parent / "ao/summarize.py")
    phase = load_module("phase", root.parent / "ar/summarize.py")
    candidate, actual = reader.load_arm(root, "reuse", 0, verify_writer=False)
    reference, expected = reader.load_arm(root, "reference", 0, verify_writer=False)
    prior, previous = reader.load_arm(root.parent / "az", "reference", 0, verify_writer=False)
    assert previous == expected
    assert actual["config"].pop("reuse_checkpoint_gdn") is True
    assert actual["config"] == expected["config"]
    ranks = range(actual["config"]["world"])
    calls = {}
    for rank in ranks:
        counts = read(root / "reuse" / f"benchmark-gdn-reuse-rank-{rank}.json")
        assert counts.get("4096", 0) > 0
        assert counts.get("1318", 0) > 0
        calls[rank] = counts
        assert not (root / "reference" / f"benchmark-gdn-reuse-rank-{rank}.json").exists()
    assert list(calls.values()).count(calls[0]) == len(calls)
    for arm, data in (("reuse", candidate), ("reference", reference)):
        data["median_stage_ms"] = phase.stage_times(root / arm, len(ranks), range(3, 7))
    for key in ("input_tokens", "supervised_tokens"):
        assert actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
    summary = dict(
        operators={length: median_timings(group) for length, group in sorted(probes.items())},
        reuse_calls_by_rank=calls,
        candidate=candidate, reference=reference, previous_reference=prior,
        equality={key: actual[key] == expected[key] for key in expected},
        speed_vs_reference=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
        speed_vs_previous_reference=prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

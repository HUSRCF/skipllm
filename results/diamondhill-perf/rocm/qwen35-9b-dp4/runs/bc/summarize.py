"""Verify paired vocabulary updates against the single-tile DP4 reference."""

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


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-probe").read_text().strip() == "0"
    assert (root / "overall-training").read_text().strip() == "0"
    scans = [row for rank in range(4) for row in read(root / f"scan-{rank}.json")]
    assert len(scans) == len({tuple(row["tile"]) for row in scans}) == 28
    report = dict(templates=len(scans), scan_exact=sum(row.get("bits_different") == 0 for row in scans))
    tile_file = root / "tile.json"
    if not tile_file.exists():
        (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        return
    tile = read(tile_file)
    for row in tile["ranks"]:
        assert row["tile"] == tile["tile"] and row["bits_different"] == row["spills"] == 0
        assert row["elements"] == 248_320 * 4096 and row["ratio"] > 1.02
    assert len(tile["ranks"]) == 4
    tile["reference_ms"] = median(row["reference_ms"] for row in tile["ranks"])
    tile["candidate_ms"] = median(row["candidate_ms"] for row in tile["ranks"])
    cpu_cases = read(root / "cpu-order.json")
    assert all(row["exact"] for row in cpu_cases) and [row["chunks"] for row in cpu_cases] == list(range(1, 10))

    reader = load_module("reader", root.parent / "ao/summarize.py")
    phase = load_module("phase", root.parent / "ar/summarize.py")
    candidate, actual = reader.load_arm(root, "paired", 0, verify_writer=False)
    reference, expected = reader.load_arm(root, "reference", 0, verify_writer=False)
    prior, previous = reader.load_arm(root.parent / "bb", "reference", 0, verify_writer=False)
    assert previous == expected
    assert actual["config"].pop("paired_replay_vocab_tile") == tile["tile"]
    assert actual["config"] == expected["config"]
    for key in ("input_tokens", "supervised_tokens"):
        assert actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
    for arm, info in (("paired", candidate), ("reference", reference)):
        for rank in range(actual["config"]["world"]):
            singles = read(root / arm / f"benchmark-fused-replay-rank-{rank}.json")
            assert [(row["step"], row["microbatch"], row["fused_calls"]) for row in singles] == [
                (step, micro, 1 if arm == "paired" else 95) for step in range(2, 7) for micro in range(2)]
            if arm == "paired":
                pairs = read(root / arm / f"benchmark-replay-pair-rank-{rank}.json")
                assert [(row["step"], row["microbatch"], row["pairs"]) for row in pairs] == [
                    (step, micro, 47) for step in range(2, 7) for micro in range(2)]
        info["median_stage_ms"] = phase.stage_times(root / arm, actual["config"]["world"], range(3, 7))
    report.update(
        operator=tile, cpu_order_cases=len(cpu_cases), pairs_per_replay_microbatch=47,
        tail_additions_per_replay_microbatch=1,
        equality={key: actual[key] == expected[key] for key in expected},
        candidate=candidate, reference=reference, previous_reference=prior,
        speed_vs_reference=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
        speed_vs_previous=prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

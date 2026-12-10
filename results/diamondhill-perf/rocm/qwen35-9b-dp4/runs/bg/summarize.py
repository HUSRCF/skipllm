"""Check full replay-gradient overlap parity, lifetime and throughput."""

import importlib.util
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-probe").read_text().strip() == "0"
    assert (root / "overall-training").read_text().strip() == "0"

    raw = [read(root / f"overlap-{rank}.json") for rank in range(4)]
    assert all(len(rows) == 6 and all(row["bitwise_equal"] for row in rows) for rows in raw)
    operators = {}
    for cloned in (False, True):
        variants = {}
        for depth in (1, 2, 4):
            rows = [row for gpu in raw for row in gpu if row["depth"] == depth and row["cloned_upstream"] == cloned]
            assert len(rows) == 4 and all(row["head_elements"] == 248_320 * 4096 for row in rows)
            variants[depth] = dict(
                single_ms=median(row["single_ms"] for row in rows),
                overlap_ms=median(row["overlap_ms"] for row in rows),
                median_speed_ratio=median(row["speed_ratio"] for row in rows),
                max_extra_bytes=max(row["overlap_peak_additional_bytes"] - row["single_peak_additional_bytes"]
                                    for row in rows),
            )
        operators["cloned" if cloned else "resident"] = variants

    spec = importlib.util.spec_from_file_location("production_summary", root.parent / "be/summarize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    candidate, actual = module.load(root, "overlap", True)
    control, expected = module.load(root, "paired", True)
    prior, previous = module.load(root.parent / "bf", "final", True)
    assert actual["config"].pop("replay_weight_stream_depth") == 1
    assert expected == previous
    assert actual["config"] == expected["config"]
    assert all(actual["values"][key] == expected["values"][key] for key in ("input_tokens", "supervised_tokens"))
    counts = [read(root / "overlap" / f"benchmark-side-stream-rank-{rank}.json")
              for rank in range(expected["config"]["world"])]
    assert counts == [dict(calls=470, depth=1)] * 4
    summary = dict(
        operators=operators, dispatch=counts,
        exact={key: actual[key] == expected[key] for key in expected},
        candidate=candidate, reference=control, prior=prior,
        speed_vs_reference=control["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
        speed_vs_prior=prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

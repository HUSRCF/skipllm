"""Verify grouped vocabulary dX dispatch and the matched 4096 update."""

import importlib.util
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parent
    for phase in ("probe", "confirm", "training"):
        assert (root / f"overall-{phase}").read_text().strip() == "0"
    confirmations = [row for rank in range(4) for row in read(root / f"confirm-{rank}.json")]
    assert len(confirmations) == 12 and all(row["parity"]["different"] == 0 for row in confirmations)
    for rank in range(4):
        scan = read(root / f"dx-{rank}.json")
        assert scan["rank"] == rank and scan["lt"]["scanned"] > 0
    cpu = read(root / "cpu-grouped-dx.json")
    assert len(cpu) == 5 and all(row["exact"] for row in cpu)
    spec = importlib.util.spec_from_file_location("production_summary", root.parent / "be/summarize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    candidate, actual = module.load(root, "grouped", True)
    control, expected = module.load(root, "paired", True)
    prior, previous = module.load(root.parent / "bf", "final", True)
    assert actual["config"].pop("grouped_replay_dx") is True
    assert actual["config"] == expected["config"]
    assert expected == previous
    assert all(actual["values"][key] == expected["values"][key] for key in ("input_tokens", "supervised_tokens"))
    counts = [read(root / "grouped" / f"benchmark-dx-rank-{rank}.json")
              for rank in range(expected["config"]["world"])]
    assert all(row["pairs"] * 2 + row["tails"] == 960 and row["pairs"] > 0 for row in counts)
    summary = dict(
        operator=dict(confirmed_cases=len(confirmations), cpu_order_cases=len(cpu),
                      separate_ms=median(row["separate_ms"] for row in confirmations),
                      paired_ms=median(row["paired_ms"] for row in confirmations)),
        dx_counts=counts,
        exact={key: actual[key] == expected[key] for key in expected},
        candidate=candidate, reference=control, prior=prior,
        speed_vs_reference=control["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
        speed_vs_prior=prior["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

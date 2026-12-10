"""Verify bounded replay projection storage against the two recent controls."""

import importlib.util
import json
from pathlib import Path
import sys


def main():
    root, baselines = (Path(arg) for arg in sys.argv[1:])
    script = Path(__file__).resolve().parents[1] / "al" / "summarize.py"
    spec = importlib.util.spec_from_file_location("threshold_summary", script)
    comparison = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(comparison)
    attempts = {}
    result = None
    for cap in (2048, 1024):
        name = f"cache-{cap}"
        status = root / f"{name}.exit"
        if not status.is_file():
            break
        attempts[str(cap)] = int(status.read_text())
        if attempts[str(cap)] != 0:
            continue
        candidate = root / name
        values = [comparison.read(candidate / f"benchmark-replay-rank-{rank}.json") for rank in range(4)]
        assert all(row["rows_per_loss_per_microbatch"] == cap and row["cached_rows"] == cap * 24 for row in values)
        report = comparison.read(candidate / "benchmark.json")
        first, last = [baselines / name for name in ("normal-before", "normal-after")]
        h = comparison.match(first, candidate)
        assert h == comparison.match(last, candidate)
        before, after = [comparison.read(path / "benchmark.json") for path in (first, last)]
        control = (before["seconds"] + after["seconds"]) / 2
        result = dict(rows_per_loss_per_microbatch=cap, cached_rows_per_rank=values[0]["cached_rows"],
                      candidate=report, vs_control_mean=control / report["seconds"],
                      vs_faster_control=min(before["seconds"], after["seconds"]) / report["seconds"],
                      same_metrics_validation_and_full_weights=True)
        official_status = root / "official.exit"
        if official_status.is_file():
            assert official_status.read_text().strip() == "0"
            official = root / "official"
            assert comparison.read(official / "design.json")["retain_replay_vocab_rows"] == cap
            assert comparison.match(first, official) == comparison.match(candidate, official) == h
            result["official"] = comparison.read(official / "benchmark.json")
            result["official_vs_control_mean"] = control / result["official"]["seconds"]
            result["official_vs_faster_control"] = min(before["seconds"], after["seconds"]) / result["official"]["seconds"]
        break
    terminal = int((root / "overall-cache").read_text())
    assert (terminal == 0) == (result is not None)
    (root / "summary.json").write_text(json.dumps(dict(attempts=attempts, result=result), indent=2) + "\n")


if __name__ == "__main__":
    main()

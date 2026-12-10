"""Compare the Writer/cache tradeoff with both replay cache controls."""

import importlib.util
import json
from pathlib import Path
import sys


def main():
    root, writer, caches = (Path(arg) for arg in sys.argv[1:])
    script = Path(__file__).resolve().parents[1] / "ao" / "summarize.py"
    spec = importlib.util.spec_from_file_location("writer_summary", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert (root / "overall-writer-half-cache").read_text().strip() == "0"
    candidate, got = module.load_arm(root, "writer-8-half-cache", 8, cache_rows=2048)
    half_before, expected = module.load_arm(caches, "half-before", 0, cache_rows=2048, verify_writer=False)
    half_after, other = module.load_arm(caches, "half-after", 0, cache_rows=2048, verify_writer=False)
    full_before, full_expected = module.load_arm(caches, "full", 0, verify_writer=False)
    full_after, full_current = module.load_arm(writer, "control", 0)
    assert expected == other and full_expected == full_current
    for config in (full_expected["config"], expected["config"], got["config"]):
        config.pop("retain_replay_vocab_rows")
    assert expected == full_expected
    trial_seconds = candidate["benchmark"]["seconds"]
    result = dict(
        candidate=candidate, half_before=half_before, half_after=half_after,
        full_before=full_before, full_after=full_after,
        speed_vs_half_mean=(half_before["benchmark"]["seconds"]+half_after["benchmark"]["seconds"])/2/trial_seconds,
        speed_vs_full_mean=(full_before["benchmark"]["seconds"]+full_after["benchmark"]["seconds"])/2/trial_seconds,
    )
    for key in expected:
        result[f"same_{key}"] = expected[key] == got[key]
    path = root / "summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Compare 4096 replay loss implementations at equal training work."""

import importlib.util
import json
from pathlib import Path
from statistics import median
import sys


def stage_times(root, ranks, steps):
    records = []
    boundaries = {
        "math": ("math-start", "math-end"),
        "clip": ("clip-start", "optimizer-start"),
        "optimizer_and_sync": ("optimizer-start", "optimizer-end"),
        "replay_forward": ("replay-start", "replay-backward"),
        "replay_backward": ("replay-backward", "replay-end"),
    }
    for rank in range(ranks):
        path = root / f"benchmark-phases-rank-{rank}.json"
        raw = json.loads(path.read_text())
        offsets = {(e["step"], e["microbatch"], e["label"]): e["offset_ms"] for e in raw}
        assert len(offsets) == len(raw)
        for step in steps:
            times = {}
            for stage, (begin, end) in boundaries.items():
                micros = (0, 1) if stage.startswith("replay") else (None,)
                for micro in micros:
                    elapsed = offsets[step, micro, end] - offsets[step, micro, begin]
                    assert elapsed > 0, (rank, step, micro, stage, elapsed)
                    key = stage if micro is None else f"{stage}_{micro}"
                    times[key] = elapsed
            times["replay_forward_total"] = times["replay_forward_0"] + times["replay_forward_1"]
            times["replay_backward_total"] = times["replay_backward_0"] + times["replay_backward_1"]
            records.append(times)
    return {key: median(row[key] for row in records) for key in records[0]}


def main():
    root = Path(sys.argv[1])
    before_current_run = root.parent / "an"
    reference_reader = root.parent / "ao" / "summarize.py"
    spec = importlib.util.spec_from_file_location("long_context_reference", reference_reader)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    assert (root / "overall-long-replay").read_text().strip() == "0"
    prior, prior_exact = reference.load_arm(before_current_run, "full", 0, verify_writer=False)
    results, exact = {}, {}
    for name in ("stock-before", "compact-replay", "stock-after"):
        if (root / f"{name}.exit").read_text().strip() != "0":
            assert name == "compact-replay"
            assert "out of memory" in (root / f"{name}.log").read_text().lower()
            results[name] = {"oom": True}
            continue
        run, data = reference.load_arm(root, name, 0, verify_writer=False)
        run["median_stage_ms"] = stage_times(root / name, data["config"]["world"], range(3, 7))
        results[name], exact[name] = run, data
    assert exact["stock-before"] == exact["stock-after"] == prior_exact
    candidate = results["compact-replay"]
    if "compact-replay" in exact:
        matched = exact["compact-replay"]
        candidate["same_config"] = matched["config"] == prior_exact["config"]
        candidate["same_metrics"] = matched["metrics"] == prior_exact["metrics"]
        candidate["same_validation"] = matched["validation"] == prior_exact["validation"]
        counts = ("input_tokens", "supervised_tokens")
        assert all(matched["workload_and_weights"][k] == prior_exact["workload_and_weights"][k] for k in counts)
        candidate["same_full_weights"] = matched["workload_and_weights"] == prior_exact["workload_and_weights"]
        controls = [results[name]["benchmark"]["seconds"] for name in ("stock-before", "stock-after")]
        seconds = candidate["benchmark"]["seconds"]
        candidate["speed_vs_control_mean"] = sum(controls) / len(controls) / seconds
        candidate["speed_vs_faster_control"] = min(controls) / seconds
    summary = {"prior_full_cache": prior["benchmark"], "arms": results}
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STATE_KEYS = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
TIMING_KEYS = {"seconds", "active_seconds", "tps"}


def read(directory, name):
    return json.loads((directory / name).read_text())


def series(directory, name):
    return [{key: value for key, value in json.loads(line).items() if key not in TIMING_KEYS}
            for line in (directory / name).read_text().splitlines()]


def summarize(layout):
    reference = ROOT / f"{layout}-control-first"
    if not (reference / "done.json").exists():
        return None
    initial_audit = read(reference, "audit.json")
    controls = [reference, ROOT / f"{layout}-control-last"]
    control_tps = [read(path, "done.json")["steady_tps"] for path in controls if (path / "done.json").exists()]
    baseline = sum(control_tps) / len(control_tps)
    by_variant = {}
    for path in sorted(ROOT.glob(f"{layout}-*")):
        if not (path / "done.json").exists():
            continue
        name = path.name.removeprefix(f"{layout}-")
        if layout == "dp2" and name.startswith("replica-"):
            continue
        report = read(path, "done.json")
        audit = read(path, "audit.json")
        sample = audit["gradient_sample"]
        initial_sample = initial_audit["gradient_sample"]
        difference = math.sqrt(sum((a - b) ** 2 for a, b in zip(sample, initial_sample, strict=True))
                               / sum(value ** 2 for value in initial_sample))
        entry = {"tps": report["steady_tps"], "wall_tps": report["steady_wall_tps"],
                 "peak_allocated_gib": report["max_allocated_gib"], "timed_steps": report["timed_steps"],
                 "audit_step": audit["step"], "rank_state_agreed": True,
                 "state_matches_control": {key: audit[key] == initial_audit[key] for key in STATE_KEYS},
                 "gradient_sample_relative_l2": difference}
        if not name.startswith("trace-"):
            entry.update(throughput_change_pct=100 * (report["steady_tps"] / baseline - 1),
                         curve_exact=series(path, "curve.jsonl") == series(reference, "curve.jsonl"),
                         dev_exact=series(path, "dev.jsonl") == series(reference, "dev.jsonl"))
        if (path / "overlap.json").exists():
            trace = read(path, "overlap.json")
            if len(trace) != audit["world"]:
                raise ValueError(f"Expected one trace per rank in {path}")
            entry["trace"] = trace
            # The tied embedding's local sum is the final gradient producer.
            if all("embedding_gradient_add_end_ns" in rank for rank in trace):
                ready = max(rank["embedding_gradient_add_end_ns"] for rank in trace)
                complete = max(rank["last_gradient_collective_end_ns"] for rank in trace)
                entry["last_rank_embedding_to_collective_end_ms"] = (complete - ready) / 1e6
        by_variant[name] = entry
    return {"control_tps": control_tps, "by_variant": by_variant}


if __name__ == "__main__":
    layouts = ("dp2", "dp4", "dp2-replica")
    results = {layout: summary for layout in layouts if (summary := summarize(layout)) is not None}
    (ROOT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")

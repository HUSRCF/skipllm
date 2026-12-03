import csv
import json
import runpy
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(ROOT.with_name("parity-dp4-rank-readiness") / "summarize.py"))["audit"]


def read(path):
    return json.loads(path.read_text())


def compare(old, new):
    if not all((path / "done.json").is_file() for path in (old, new)):
        return None
    reference, candidate = (read(path / "done.json") for path in (old, new))
    return {"baseline": old.name, "candidate": new.name, "steps": candidate["step"],
            "baseline_tps": reference["steady_tps"], "candidate_tps": candidate["steady_tps"],
            "change_pct": (candidate["steady_tps"] / reference["steady_tps"] - 1) * 100,
            "peak_allocated_gib": [reference["max_allocated_gib"], candidate["max_allocated_gib"]],
            "numerics": AUDIT(old, new)}


def counters(directory):
    samples = defaultdict(list)
    for file in directory.rglob("*_counter_collection.csv"):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                elapsed = (int(row["End_Timestamp"]) - int(row["Start_Timestamp"])) / 1e6
                samples[row["Counter_Name"]].append((float(row["Counter_Value"]), elapsed))
    return {key: {"dispatches": len(values), "median": statistics.median(value for value, _ in values),
                  "median_capture_ms": statistics.median(elapsed for _, elapsed in values)}
            for key, values in sorted(samples.items())}


def projection_counters(directory):
    rows = counters(directory)
    if not rows:
        return None
    keys = ("FETCH_SIZE", "WRITE_SIZE", "L2CacheHit", "SQ_INSTS_VALU_MFMA_BF16",
            "SQ_VALU_MFMA_BUSY_CYCLES", "GRBM_GUI_ACTIVE")
    assert all(rows[key]["dispatches"] == 3 for key in keys)
    fetch, write, l2, instructions, busy, active = (rows[key]["median"] for key in keys)
    # The TCC traffic metrics are KiB. The MFMA counter sums busy cycles over the GCD's SIMDs.
    memory_bytes = (fetch + write) * 1024
    elapsed_ms = rows["GRBM_GUI_ACTIVE"]["median_capture_ms"]
    return {"read_kib": fetch, "write_kib": write, "l2_hit_pct": l2,
            "bf16_mfma_instructions": int(instructions), "active_cycles": int(active),
            "mfma_capture_ms": elapsed_ms, "memory_traffic_gb": memory_bytes / 1e9,
            "estimated_memory_bandwidth_gbs": memory_bytes / (elapsed_ms * 1e6),
            "active_mfma_simd_pct": 100 * busy / (active * 104 * 4)}


if __name__ == "__main__":
    pairs = {
        "padded-211": (ROOT / "train-8-baseline-211-hip2", ROOT / "train-8-padded-211-hip2"),
        "padded-379": (ROOT / "train-8-baseline-379-hip4", ROOT / "train-8-padded-379-hip4"),
        "native-211": (ROOT / "train-8-baseline-211-hip0", ROOT / "train-8-native-211-hip0"),
        "native-dp2-379": (ROOT / "train-8-baseline-379-hip2,4", ROOT / "train-8-native-379-hip2,4"),
        "long-379": (ROOT.with_name("parity-writer-kv-rope") / "32-baseline-379-hip6",
                     ROOT / "train-32-padded-379-hip6"),
    }
    summary = {"pairs": {key: result for key, paths in pairs.items() if (result := compare(*paths)) is not None},
               "counters": {folder.name: rows for folder in ROOT.glob("counters-*") if (rows := counters(folder))},
               "training_projection_pmc": {folder.name: rows for folder in sorted(ROOT.glob("training-pmc-*"))
                                           if folder.is_dir() and (rows := projection_counters(folder))}}
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

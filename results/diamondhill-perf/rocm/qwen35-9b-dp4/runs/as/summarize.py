"""Check a traced GEMM table and the paired 4096 training updates."""

from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text())


def read_table(path):
    with path.open() as source:
        rows = list(csv.reader(source))
    table = {tuple(row[:2]): row[2:] for row in rows if row[0] != "Validator"}
    assert len(table) == sum(row[0] != "Validator" for row in rows)
    return table


def analyze_scan(root):
    traces = sorted((root / "replay-trace").glob("sft-probe-rank*.json"))
    assert len(traces) == 4
    times_per_rank = []
    for path in traces:
        events = read_json(path)["gemms"]
        assert {event["phase"] for event in events} == {"forward", "backward"}
        times = defaultdict(float)
        for event in events:
            assert event["calls"] > 0 and event["ms"] > 0
            times[event["phase"]] += event["ms"]
        times_per_rank.append(dict(times))
    coverage = read_json(root / "scan/coverage.json")
    selected = coverage["selected"]
    assert len({row["trace_key"] for row in selected}) == len(selected)
    scan_paths = sorted((root / "scan").glob("trace-?.json"))
    scans = [row for path in scan_paths for row in read_json(path)]
    assert len(scan_paths) == 4 and len(scans) == len(selected)
    assert {row["trace_key"] for row in scans} == {row["trace_key"] for row in selected}
    improved = [row for row in scans if row["selected"] is not None]
    for row in improved:
        solution = row["selected"]
        assert solution["bitwise_equal"] and solution["second_input_bitwise_equal"]
        assert solution["us"] < 0.98 * min(row["baseline_us"], row["repeated_baseline_us"])
    original = read_table(root / "base-table.csv")
    tuned_path = root / "scan/tuned.csv"
    tuned = read_table(tuned_path) if tuned_path.is_file() else original
    updates = {key for key in tuned if tuned[key] != original.get(key)}
    assert updates == {tuple(row["signature"]) for row in improved}
    changed_algorithms = sum(tuned[key][0] != original[key][0] for key in updates & original.keys())
    savings_us = sum(row["calls"] * (min(row["baseline_us"], row["repeated_baseline_us"])
                                      - row["selected"]["us"]) for row in improved)
    record = dict(
        eligible_shapes=coverage["eligible_shapes"], scanned_shapes=len(scans),
        traced_coverage=sum(row["traced_ms"] for row in selected) / coverage["eligible_ms"],
        faster_bitwise_shapes=len(improved), new_entries=len(updates - original.keys()),
        changed_algorithms=changed_algorithms, total_entries=len(tuned),
        median_traced_mm_ms={phase: median(row[phase] for row in times_per_rank)
                             for phase in ("forward", "backward")},
        estimated_mm_savings_per_rank_ms=savings_us / len(traces) / 1000,
    )
    return record


def paired_measurement(root):
    reader = load_module("bench_reader", root.parent / "ao/summarize.py")
    phase = load_module("phases", root.parent / "ar/summarize.py")
    before, expected_before = reader.load_arm(root.parent / "ar", "compact-replay", 0, verify_writer=False)
    reference, expected = reader.load_arm(root, "reference", 0, verify_writer=False)
    assert expected_before == expected
    reference["median_stage_ms"] = phase.stage_times(root / "reference", expected["config"]["world"], range(3, 7))
    records = dict(previous_reference=before, current_reference=reference)
    if (root / "tuned.exit").read_text().strip() != "0":
        assert "out of memory" in (root / "tuned.log").read_text().lower()
        records["tuned"] = {"oom": True}
        return records
    candidate, measured = reader.load_arm(root, "tuned", 0, verify_writer=False)
    for data, path in ((expected, root / "base-table.csv"), (measured, root / "scan/tuned.csv")):
        assert data["config"].pop("gemm_table_sha256") == hashlib.sha256(path.read_bytes()).hexdigest()
    assert measured["config"] == expected["config"]
    assert all(measured["workload_and_weights"][key] == expected["workload_and_weights"][key]
               for key in ("input_tokens", "supervised_tokens"))
    candidate["same_metrics"] = measured["metrics"] == expected["metrics"]
    candidate["same_validation"] = measured["validation"] == expected["validation"]
    candidate["same_full_weights"] = measured["workload_and_weights"] == expected["workload_and_weights"]
    candidate["median_stage_ms"] = phase.stage_times(root / "tuned", measured["config"]["world"], range(3, 7))
    controls = [run["benchmark"]["seconds"] for run in (before, reference)]
    seconds = candidate["benchmark"]["seconds"]
    candidate["speed_vs_current_reference"] = controls[1] / seconds
    candidate["speed_vs_reference_mean"] = sum(controls) / len(controls) / seconds
    candidate["speed_vs_faster_reference"] = min(controls) / seconds
    records["tuned"] = candidate
    return records


def main():
    root = Path(sys.argv[1])
    assert (root / "overall-trace").read_text().strip() == "0"
    assert (root / "overall-tune").read_text().strip() == "0"
    scan = analyze_scan(root)
    paired = paired_measurement(root) if scan["faster_bitwise_shapes"] else None
    summary = dict(scan=scan, paired=paired)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Summarize timed replay operators and causal-convolution variants."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def measure_events(root):
    folder = root / "event-profile" / "events"
    assert read(folder / "design.json")["fused_9b_sft"]
    records = read(folder / "replay-operator-events.json")
    names = {"conv-forward", "conv-backward", "gdn-forward", "gdn-backward", "replay-forward", "replay-backward"}
    phases = {}
    for micro in range(2):
        events = [row for row in records if row["microbatch"] == micro]
        assert {row["name"] for row in events} == names
        groups = defaultdict(list)
        for row in events:
            groups[row["name"]].append(row["ms"])
        assert len(groups["replay-forward"]) == len(groups["replay-backward"]) == 1
        phases[micro] = {
            name: dict(calls=len(samples), ms=sum(samples), median_call_ms=median(samples))
            for name, samples in groups.items()
        }
        for name in ("conv-forward", "gdn-forward"):
            lengths = Counter(row["length"] for row in events if row["name"] == name)
            assert set(lengths) == {4096, 1318}
            phases[micro][name]["lengths"] = lengths
    return phases


def measure_convolution(root):
    grouped = defaultdict(list)
    for rank in range(4):
        readings = json.loads((root / f"conv-{rank}.json").read_text())
        for row in readings:
            grouped[row["length"], row["order"], tuple(row["tile"])].append(row)
    results = []
    for (length, order, tile), cases in sorted(grouped.items()):
        assert {row["kind"] for row in cases} == {"projected", "contiguous", "varied_scale"}
        timed, = (row for row in cases if row["kind"] == "projected")
        results.append(dict(
            length=length, order=order, tile=tile, bit_exact=all(row["bit_differences"] == 0 for row in cases),
            max_value_differences=max(row["value_differences"] for row in cases),
            max_abs=max(row["max_abs"] for row in cases),
            stock_ms=timed["stock_ms"], candidate_ms=timed["candidate_ms"],
        ))
    assert len(results) == 60
    cpu = json.loads((root / "conv-cpu.json").read_text())
    assert len(cpu) == 64 and all(row["exact"] for row in cpu)
    exact_by_length = {ql: [row for row in results if row["length"] == ql and row["bit_exact"]]
                       for ql in sorted({row["length"] for row in results})}
    exact_best = {ql: min(cases, key=lambda row: row["candidate_ms"]) if cases else None
                  for ql, cases in exact_by_length.items()}
    return dict(cpu_cases=len(cpu), measurements=results, fastest_bit_exact=exact_best)


def measure_rounding(root, name):
    cases = read(root / name)
    assert len(cases) == 12
    scores = Counter()
    for case in cases:
        scores.update(case["mismatch"])
    return dict(cases=len(cases), sites=sum(row["tested_sites"] for row in cases),
                mismatches=dict(scores.most_common()), none_matched=sum(row["no_reduction_matched"] for row in cases))


def measure_exact(root):
    parts = [row for rank in range(4) for row in read(root / f"conv-exact-{rank}.json")]
    assert len(parts) == 180
    exact = defaultdict(list)
    for record in parts:
        exact[record["length"], tuple(record["tile"]), record["direct_rounding"]].append(record)
    outputs = []
    for (length, tile, direct), records in sorted(exact.items()):
        timed, = (row for row in records if row["paired_ms"])
        controls = timed["paired_ms"][::3]
        candidates = timed["paired_ms"][1:3]
        outputs.append(dict(
            length=length, tile=tile, direct_rounding=direct, tested=len(records),
            bit_differences=sum(row["bit_differences"] for row in records),
            value_differences=sum(row["value_differences"] for row in records),
            stock_ms=median(controls), candidate_ms=median(candidates),
        ))
    best = {}
    for length in sorted({row["length"] for row in outputs}):
        # The 64x32 tile was checked with both independent seeds.
        passing = [row for row in outputs if row["length"] == length and row["tested"] == 6
                   and not row["bit_differences"]]
        best[length] = min(passing, key=lambda row: row["candidate_ms"]) if passing else None
    return dict(measurements=outputs, fastest_bit_exact_retested=best)


def main():
    root = Path(__file__).resolve().parent
    for filename in ("overall-conv", "overall-rounding", "overall-exact", "event-profile/overall-events"):
        assert (root / filename).read_text().strip() == "0"
    phases = measure_events(root)
    conv = measure_convolution(root)
    precision = measure_rounding(root, "conv-rounding.json")
    exact = measure_exact(root)
    report = dict(phases=phases, fp32_convolution=conv, rounding=precision, fp64_convolution=exact)
    if (root / "conv-rounding-expanded.json").is_file():
        report["expanded_rounding"] = measure_rounding(root, "conv-rounding-expanded.json")
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

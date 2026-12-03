"""Combine vocabulary layout scans, isolated runtimes and matched training pairs."""

from collections import defaultdict
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
STATE = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
TRAINING = ("step", "tokens", "deep_ce", "short_ce", "router_bce", "lr", "short_weight", "grad_norm")


def load(run, name="operators"):
    return json.loads((ROOT / run / f"{name}.json").read_text())


def summarize_layout(run):
    groups = defaultdict(list)
    for row in load(run):
        groups[(row["rows"], row["stride"])].append(row)
    result = []
    for (rows, stride), values in sorted(groups.items()):
        assert {row["direction"] for row in values} == {"forward", "dh", "dw"}
        result.append(dict(rows=rows, stride=stride, default_us=sum(row["default_us"] for row in values),
                           default_mismatches=sum(row["default_mismatches"] for row in values),
                           best_screened_lt_us=sum(row["best_lt"]["us"] for row in values)
                           if all(row["best_lt"] is not None for row in values) else None))
    return result


def compare_runs(reference, variant):
    baseline, candidate = [load(run, "done") for run in (reference, variant)]
    left, right = [load(run, "audit") for run in (reference, variant)]
    assert baseline["step"] == candidate["step"]
    reference_design, candidate_design = [load(run, "design") for run in (reference, variant)]
    candidate_design.pop("packed_vocab_forward_chunk", None)
    assert reference_design == candidate_design
    x, y = left["gradient_sample"], right["gradient_sample"]
    assert len(x) == len(y)
    dev, train = ([list(map(json.loads, (ROOT / run / name).read_text().splitlines()))
                   for run in (reference, variant)] for name in ("dev.jsonl", "curve.jsonl"))
    a, b = [rows[-1] for rows in dev]
    return dict(reference=reference, variant=variant, reference_tps=baseline["steady_tps"],
                candidate_tps=candidate["steady_tps"],
                relative_speed_change=candidate["steady_tps"] / baseline["steady_tps"] - 1,
                reference_max_gib=baseline["max_allocated_gib"], candidate_max_gib=candidate["max_allocated_gib"],
                steps=baseline["step"], exact_first_update={key: left[key] == right[key] for key in STATE},
                first_gradient_sample_l2=math.sqrt(sum((u - v) ** 2 for u, v in zip(x, y)) / sum(u * u for u in x)),
                exact_recorded_training=len(train[0]) == len(train[1]) and
                all(all(first[key] == second[key] for key in TRAINING) for first, second in zip(*train)),
                exact_recorded_dev=dev[0] == dev[1],
                holdout_deltas={key: b[key] - a[key] for key in ("deep_bpb", "short_bpb", "threshold0_bpb")})


def version_report():
    result = {}
    for run in sorted(ROOT.glob("version-*")):
        if (run / "operators.json").is_file():
            data = load(run.name)
            if run.name.endswith(("tuned32", "tuned48")):
                expected = 12
            elif run.name.endswith("tuned-head"):
                expected = 3
            else:
                expected = 24 if run.name.endswith("replay-projections") else 27
            result[run.name] = dict(libraries=data["libraries"], direction_count=len(data["operators"]),
                                    complete=len(data["operators"]) == expected,
                                    sums_us={workload: sum(op["us"] for op in data["operators"]
                                                          if op["workload"] == workload)
                                             for workload in ("projection", "vocabulary")})
        elif (run / "operators.log").is_file():
            lines = (run / "operators.log").read_text().splitlines()
            result[run.name] = {"complete": False, "last_log_line": lines[-1] if lines else None}
    return result


def weighted_release_comparison(projection_only=False):
    if projection_only:
        old_name, new_name = "version-incumbent-replay-projections", "version-rocm102-gemm-replay-projections"
        expected = 24
    else:
        old_name, new_name = "version-incumbent-repeat", "version-rocm102-gemm-replay-tuned"
        expected = 27
    if not all((ROOT / run / "operators.json").is_file() for run in (old_name, new_name)):
        return None
    old, new = [{tuple(op["key"]): op for op in load(run)["operators"]} for run in (old_name, new_name)]
    if len(old) != expected or len(new) != expected:
        return None
    if old.keys() != new.keys():
        raise ValueError("The runtime comparison did not replay the same shapes")

    def calls(record):
        if record["workload"] == "vocabulary":
            return 64
        microbatches = 10 if record["rows"] == 49152 else 1
        # One full path and three extra Reader blocks on the short path.
        projections = {"query": 2 * 39, "kv": 19, "gate-up": 39, "down": 39}
        kind = record["direction"].rsplit("-", 1)[0]
        return microbatches * projections[kind]

    items = []
    for key, a in old.items():
        b = new[key]
        item = dict(rows=a["rows"], direction=a["direction"], repeats=calls(a),
                    original_us=a["us"], retuned_us=b["us"],
                    output_sample_equal=a["output_sample_sha256"] == b["output_sample_sha256"])
        item["estimated_update_delta_ms"] = item["repeats"] * (b["us"] - a["us"]) / 1000
        items.append(item)
    return dict(total_delta_ms=sum(item["estimated_update_delta_ms"] for item in items),
                candidate_sample_matches=sum(item["output_sample_equal"] for item in items),
                operators=items)


def main():
    pairs = [
        ("train-baseline-211-hip4", "train-projection32-211-hip4"),
        ("train-baseline-379-hip6", "train-all32-379-hip6"),
        ("train-baseline-211-hip4", "train-forward48-211-hip4"),
        ("train-baseline-379-hip6", "train-forward48-379-hip6"),
        ("train-baseline-211-hip4", "train-accumulation-mixed-211-hip4"),
    ]
    production_mixed = "native-mixed-baseline-211-hip4"
    if (ROOT / production_mixed / "done.json").is_file():
        pairs.append(("train-baseline-211-hip4", production_mixed))
    native = [(f"native32-baseline-{seed}-hip{hip}", f"native32-forward48-{seed}-hip{hip}")
              for seed, hip in ((211, 2), (379, 6))]
    mixed = [(f"native32-baseline-{seed}-hip{hip}", f"native-mixed32-baseline-{seed}-hip{hip}")
             for seed, hip in ((211, 2), (379, 6))]
    report = {
        "layout": {run: summarize_layout(run)
                   for run in ("stride16-hip0", "stride8-hip2", "chunks-hip4", "padded-hip0")},
        "vocabulary_split": [dict(cut=row["split"], direction=row["direction"],
                                  default_us=sum(p["default_us"] for p in row["pieces"]),
                                  default_mismatches=sum(p["default_mismatches"] for p in row["pieces"]))
                             for row in load("output-split-hip2")],
        "chunk_numerics": load("chunk-numerics-hip2"),
        "training": [compare_runs(*pair) for pair in pairs],
        "native_32_step": [compare_runs(*pair) for pair in native
                           if all((ROOT / run / "done.json").is_file() for run in pair)],
        "native_mixed_32_step": [compare_runs(*pair) for pair in mixed
                                 if all((ROOT / run / "done.json").is_file() for run in pair)],
        "version_probes": version_report(),
        "retuned_release_comparison": weighted_release_comparison(),
        "retuned_projection_comparison": weighted_release_comparison(projection_only=True),
        "accumulation_operator": load("accumulation-hip4")
        if (ROOT / "accumulation-hip4" / "operators.json").is_file() else None,
    }
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (ROOT / "summary.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

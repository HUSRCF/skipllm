"""Audit the combined 4096 operator run against its unchanged DP4 control."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def load(root, name, steps, warmup, enabled):
    assert (root / f"{name}.exit").read_text().strip() == "0"
    run = root / name
    config = read(run / "design.json")
    assert config.pop("paired_replay_vocab_forward", False) is enabled
    assert config.pop("benchmark_combined_operators", []) == (
        ["compact_loss", "rms", "swiglu"] if enabled else []
    )
    assert config["world"] == 4 and config["context"] == 4096
    assert config["paired_replay_vocab_input_gradient"] and config["paired_replay_vocab_gradient"]
    benchmark = read(run / "benchmark.json")
    assert benchmark["timed_steps"] == steps - warmup and benchmark["parameter_bytes"] == 17_924_391_938
    curves = [json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in curves] == list(range(1, steps + 1))
    timed_steps = range(warmup + 1, steps + 1)

    timings = defaultdict(list)
    totals = defaultdict(int)
    calls = {"pair": 47, "single": 1, "input-pair": 48}
    if enabled:
        calls["forward-pair"] = 48
    expected_head = {(step, micro, kind): count for step in range(2, steps + 1) for micro in range(2)
                     for kind, count in calls.items()}
    for rank in range(config["world"]):
        math = read(run / f"benchmark-math-rank-{rank}.json")
        assert [row["step"] for row in math] == list(timed_steps)
        timings["math"].extend(row["elapsed_ms"] for row in math)
        for phase, filename in (("forward", "benchmark-forward"), ("backward", "benchmark-replay")):
            rows = read(run / f"{filename}-rank-{rank}.json")
            assert [(row["step"], row["microbatch"]) for row in rows] == [
                (step, micro) for step in timed_steps for micro in range(2)
            ]
            for row in rows:
                timings[f"{phase}-{row['microbatch']}"].append(row[f"{phase}_ms"])
        events = read(run / f"benchmark-head-calls-rank-{rank}.json")
        assert len(events) == len(expected_head)
        assert {(row["step"], row["microbatch"], row["kind"]): row["count"]
                for row in events} == expected_head
        if enabled:
            counts = read(run / f"benchmark-combined-calls-rank-{rank}.json")
            assert counts["rms"].get("4096", 0) > 0 and counts["swiglu"].get("4096", 0) > 0
            assert all(counts["compact_loss"].get(f"replay/{loss}", 0) == 64 * len(timed_steps)
                       for loss in ("ce_only_terms", "deep_ce_and_targets", "short_kl_terms"))
            assert counts["compact_loss"].get("math/short_kl_terms", 0) > 0
            for operator, cases in counts.items():
                for shape, count in cases.items():
                    totals[f"{operator}/{shape}"] += count

    medians = {phase: median(samples) for phase, samples in timings.items()}
    measurements = dict(
        benchmark=benchmark, math_ms=medians["math"],
        replay_forward_ms=medians["forward-0"] + medians["forward-1"],
        replay_backward_ms=medians["backward-0"] + medians["backward-1"],
        operator_counts=dict(totals),
    )
    invariant = dict(
        config=config,
        curves=[{key: value for key, value in row.items() if key not in ("wall_sec", "memory_gib")}
                for row in curves],
        validation=[read(run / f"subval-step-{step}.json") for step in (0, steps)],
        outputs={key: benchmark[key] for key in ("input_tokens", "supervised_tokens", "full_weights_sha256")},
    )
    return measurements, invariant


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-combined").read_text().strip() == "0"
    before, expected = load(root, "reference", 8, 2, False)
    after, actual = load(root, "combined", 8, 2, True)
    stress, stress_actual = load(root, "stress", 4, 1, True)
    plan = read(root.parent / "ak" / "math-shape-plan.json")["4096-stress"]
    math = [shape for step in plan for micro in step for shape in micro]
    timed_math = [shape for step in plan[1:] for micro in step for shape in micro]
    replay_tokens = 3 * 4 * 2 * 4096
    assert stress["benchmark"]["input_tokens"] == replay_tokens + sum(
        ((shape["length"] + 63) // 64) * 64 for shape in timed_math)
    assert stress["benchmark"]["supervised_tokens"] == replay_tokens + sum(shape["supervised"] for shape in timed_math)
    stress["long_math_examples"] = sum(shape["length"] == 4096 for shape in math)
    stress["max_math_supervised"] = max(shape["supervised"] for shape in math)
    assert stress["long_math_examples"] == 64 and stress["max_math_supervised"] == 4037
    past = root.parent / "bj" / "stress"
    prior_values = read(past / "benchmark.json")
    prior_curves = [json.loads(line) for line in (past / "curve.jsonl").read_text().splitlines()]
    stress_equality = dict(
        outputs={key: prior_values[key] for key in stress_actual["outputs"]} == stress_actual["outputs"],
        curves=[{key: value for key, value in row.items() if key not in ("wall_sec", "memory_gib")}
                for row in prior_curves] == stress_actual["curves"],
        validation=[read(past / f"subval-step-{step}.json") for step in (0, 4)] == stress_actual["validation"],
    )
    stress["previous_run_equality"] = stress_equality
    equality = {key: expected[key] == actual[key] for key in actual}
    summary = dict(
        equality=equality, reference=before, combined=after, long_math_stress=stress,
        throughput_ratio=before["benchmark"]["seconds"] / after["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    assert all(equality.values()), equality
    assert all(stress_equality.values()), stress_equality


if __name__ == "__main__":
    main()

"""Validate paired vocabulary logits on the operator and DP4 training fixtures."""

import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def measure_operator(root):
    trials = []
    for rank in range(4):
        rows = read(root / f"forward-{rank}.json")
        assert [(row["rank"], row["group"], row["scale"]) for row in rows] == [
            (rank, 2, 1.0), (rank, 2, 0.04), (rank, 3, 1.0), (rank, 4, 1.0),
        ]
        trials.extend(rows)
    results = []
    for group in (2, 3, 4):
        for method in ("wide_linear", "bmm"):
            cases = [row[method] for row in trials if row["group"] == group]
            assert all(row["elements"] == group * 128 * 248_320 for row in cases)
            results.append(dict(
                group=group, method=method, cases=len(cases),
                exact_cases=sum(row["different"] == 0 for row in cases),
                separate_ms=median(row["separate_ms"] for row in cases),
                candidate_ms=median(row["candidate_ms"] for row in cases),
            ))
    assert results[0]["exact_cases"] == results[0]["cases"] == 8
    return results


def measure_training(root, name, paired_forward):
    assert (root / f"{name}.exit").read_text().strip() == "0"
    run = root / name
    config = read(run / "design.json")
    assert config.pop("paired_replay_vocab_forward", False) is paired_forward
    assert config["world"] == 4 and config["context"] == 4096
    assert config["paired_replay_vocab_gradient"] and config["paired_replay_vocab_input_gradient"]
    benchmark = read(run / "benchmark.json")
    assert benchmark["timed_steps"] == 4 and benchmark["parameter_bytes"] == 17_924_391_938
    assert (benchmark["input_tokens"], benchmark["supervised_tokens"]) == (208_512, 176_667)
    curves = [json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in curves] == list(range(1, 7))

    calls = {"pair": 47, "single": 1, "input-pair": 48}
    if paired_forward:
        calls["forward-pair"] = 48
    expected_calls = {(step, micro, kind): count for step in range(2, 7) for micro in range(2)
                      for kind, count in calls.items()}
    expected_events = [(step, micro) for step in range(3, 7) for micro in range(2)]
    phases = {kind: [[], []] for kind in ("forward", "backward")}
    for rank in range(config["world"]):
        events = read(run / f"benchmark-head-calls-rank-{rank}.json")
        assert len(events) == len(expected_calls)
        assert {(row["step"], row["microbatch"], row["kind"]): row["count"]
                for row in events} == expected_calls
        for phase, trace in (("forward", "benchmark-forward"), ("backward", "benchmark-replay")):
            intervals = read(run / f"{trace}-rank-{rank}.json")
            assert [(row["step"], row["microbatch"]) for row in intervals] == expected_events
            for row in intervals:
                phases[phase][row["microbatch"]].append(row[f"{phase}_ms"])

    measurements = dict(benchmark=benchmark, calls_per_active_replay=calls)
    for phase, microbatches in phases.items():
        per_micro = [median(samples) for samples in microbatches]
        measurements[f"{phase}_ms_per_micro"] = per_micro
        measurements[f"replay_{phase}_ms"] = sum(per_micro)
    invariant = dict(
        config=config,
        curves=[{key: value for key, value in row.items() if key not in ("wall_sec", "memory_gib")}
                for row in curves],
        validation=[read(run / f"subval-step-{step}.json") for step in (0, 6)],
        weights=benchmark["full_weights_sha256"],
    )
    return measurements, invariant


def main():
    root = Path(__file__).resolve().parent
    for phase in ("probe", "training"):
        assert (root / f"overall-{phase}").read_text().strip() == "0"
    operator = measure_operator(root)
    cpu = read(root / "cpu-forward-order.json")
    assert [row["chunks_per_path"] for row in cpu] == list(range(1, 8))
    assert all(row["exact"] and row["paired_calls"] == 3 * row["chunks_per_path"] // 2 for row in cpu)
    reference, expected = measure_training(root, "reference", False)
    candidate, actual = measure_training(root, "forward-pair", True)
    equality = {name: actual[name] == expected[name] for name in expected}
    summary = dict(
        operator=operator, cpu_order_cases=len(cpu), equality=equality, reference=reference, candidate=candidate,
        throughput_ratio=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    assert all(equality.values()), equality


if __name__ == "__main__":
    main()

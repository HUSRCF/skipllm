"""Verify the production feature against the reverse-order run and prior probe."""

import hashlib
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def values(run, final_step):
    benchmark = read(run / "benchmark.json")
    logged = [json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in logged] == list(range(1, final_step + 1))
    return dict(
        curves=[{key: value for key, value in row.items() if key not in ("wall_sec", "memory_gib")}
                for row in logged],
        validation=[read(run / f"subval-step-{step}.json") for step in (0, final_step)],
        outputs={key: benchmark[key] for key in ("input_tokens", "supervised_tokens", "full_weights_sha256")},
    )


def load(root, name, steps, warmup, fused):
    assert (root / f"{name}.exit").read_text().strip() == "0"
    run = root / name
    config = read(run / "design.json")
    assert config.pop("fused_9b_sft", False) is fused
    assert config["world"] == 4 and config["context"] == 4096
    assert config["paired_replay_vocab_input_gradient"] and config["paired_replay_vocab_gradient"]
    benchmark = read(run / "benchmark.json")
    assert benchmark["timed_steps"] == steps - warmup and benchmark["parameter_bytes"] == 17_924_391_938
    expected_calls = {"single": 1, "pair": 47, "input-pair": 48}
    if fused:
        expected_calls["forward-pair"] = 48
    expected = {(step, micro, kind): count for step in range(2, steps + 1) for micro in range(2)
                for kind, count in expected_calls.items()}
    back = [[], []]
    for rank in range(4):
        calls = read(run / f"benchmark-head-calls-rank-{rank}.json")
        assert len(calls) == len(expected)
        assert {(row["step"], row["microbatch"], row["kind"]): row["count"] for row in calls} == expected
        events = read(run / f"benchmark-replay-rank-{rank}.json")
        assert [(row["step"], row["microbatch"]) for row in events] == [
            (step, micro) for step in range(warmup + 1, steps + 1) for micro in range(2)
        ]
        for row in events:
            back[row["microbatch"]].append(row["backward_ms"])
    return dict(benchmark=benchmark, replay_backward_ms=sum(median(samples) for samples in back)), config


def main():
    root = Path(__file__).resolve().parent
    repo = root.parents[5]
    assert (root / "overall-production").read_text().strip() == "0"
    assert "--fused-9b-sft requires --paired-replay-vocab-input-gradient" in (root / "invalid.log").read_text()
    for line in (root / "production.sha256").read_text().splitlines():
        expected, filename = line.split(maxsplit=1)
        assert hashlib.sha256((repo / filename).read_bytes()).hexdigest() == expected
    cpu = read(root / "cpu-forward-order.json")
    assert [row["chunks_per_path"] for row in cpu] == list(range(1, 8)) and all(row["exact"] for row in cpu)

    fused, config = load(root, "fused", 8, 2, True)
    reference, reference_config = load(root, "reference", 8, 2, False)
    stress, _ = load(root, "stress", 4, 1, True)
    baseline = root.parent / "bl"
    prior = read(baseline / "summary.json")
    actual = values(root / "fused", 8)
    expected = values(root / "reference", 8)
    old = values(baseline / "combined", 8)
    long = values(root / "stress", 4)
    long_probe = values(baseline / "stress", 4)
    exact = dict(
        config=config == reference_config,
        current_reference={key: actual[key] == expected[key] for key in actual},
        previous_probe={key: actual[key] == old[key] for key in actual},
        long_math_probe={key: long[key] == long_probe[key] for key in long},
    )
    short_ratio = reference["benchmark"]["seconds"] / fused["benchmark"]["seconds"]
    prior_ratio = prior["throughput_ratio"]
    summary = dict(
        production=fused, reference=reference, long_math_stress=stress, equality=exact,
        production_ratio=short_ratio, previous_ratio=prior_ratio,
        average_order_ratio=(short_ratio * prior_ratio) ** 0.5,
        long_math_examples=prior["long_math_stress"]["long_math_examples"],
        max_math_supervised=prior["long_math_stress"]["max_math_supervised"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    assert exact["config"] and all(all(checks.values()) for key, checks in exact.items() if key != "config"), exact


if __name__ == "__main__":
    main()

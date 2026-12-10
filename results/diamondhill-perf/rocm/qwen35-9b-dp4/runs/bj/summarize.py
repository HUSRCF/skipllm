"""Validate production paired dX with ten matched updates and longer math inputs."""

import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def load(root, name, steps, warmup, paired_dx):
    assert (root / f"{name}.exit").read_text().strip() == "0"
    run = root / name
    config = read(run / "design.json")
    assert config.pop("paired_replay_vocab_input_gradient", False) is paired_dx
    assert config["paired_replay_vocab_gradient"] and config["context"] == 4096
    benchmark = read(run / "benchmark.json")
    assert benchmark["timed_steps"] == steps - warmup and benchmark["parameter_bytes"] > 17_000_000_000
    curves = [json.loads(line) for line in (run / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in curves] == list(range(1, steps + 1))

    expected = {(step, micro, kind): count
                for step in range(2, steps + 1) for micro in range(2)
                for kind, count in (("single", 1), ("pair", 47))}
    if paired_dx:
        expected.update({(step, micro, "input-pair"): 48
                         for step in range(2, steps + 1) for micro in range(2)})
    phases = {0: [], 1: []}
    for rank in range(config["world"]):
        trace = read(run / f"benchmark-replay-rank-{rank}.json")
        assert [(row["step"], row["microbatch"]) for row in trace] == [
            (step, micro) for step in range(warmup + 1, steps + 1) for micro in range(2)]
        events = read(run / f"benchmark-head-calls-rank-{rank}.json")
        assert {(row["step"], row["microbatch"], row["kind"]): row["count"] for row in events} == expected
        assert len(events) == len(expected)
        for row in trace:
            phases[row["microbatch"]].append(row["backward_ms"])

    values = dict(
        config=config, curves=[{k: v for k, v in row.items() if k not in ("wall_sec", "memory_gib")} for row in curves],
        validation=[read(run / f"subval-step-{step}.json") for step in (0, steps)],
        outputs={key: benchmark[key] for key in ("input_tokens", "supervised_tokens", "full_weights_sha256")},
    )
    return dict(benchmark=benchmark, replay_backward_ms=sum(median(values) for values in phases.values()),
                input_pairs_per_rank=48 * 2 * (steps - 1) if paired_dx else 0), values


def main():
    root = Path(__file__).resolve().parent
    for phase in ("production", "stress"):
        assert (root / f"overall-{phase}").read_text().strip() == "0"
    assert "--paired-replay-vocab-input-gradient requires --paired-replay-vocab-gradient" in (
        root / "invalid.log").read_text()
    assert all(row["exact"] for row in read(root / "cpu-grouped-dx.json"))
    reference, expected = load(root, "reference", 10, 2, False)
    candidate, actual = load(root, "input-pair", 10, 2, True)
    stress, _ = load(root, "stress", 4, 1, True)
    plan = read(root.parent / "ak" / "math-shape-plan.json")["4096-stress"]
    math_shapes = [shape for step in plan for micro in step for shape in micro]
    timed_shapes = [shape for step in plan[1:] for micro in step for shape in micro]
    replay_tokens = 3 * 4 * 2 * 4096
    timed_inputs = replay_tokens + sum(((shape["length"] + 63) // 64) * 64 for shape in timed_shapes)
    timed_supervised = replay_tokens + sum(shape["supervised"] for shape in timed_shapes)
    assert stress["benchmark"]["input_tokens"] == timed_inputs
    assert stress["benchmark"]["supervised_tokens"] == timed_supervised
    stress["long_math_examples"] = sum(shape["length"] == 4096 for shape in math_shapes)
    stress["max_math_supervised"] = max(shape["supervised"] for shape in math_shapes)
    assert stress["long_math_examples"] == 64 and stress["max_math_supervised"] == 4037
    equality = {name: actual[name] == expected[name] for name in expected}
    summary = dict(
        equality=equality, candidate=candidate, reference=reference, long_math_stress=stress,
        throughput_ratio=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    assert all(equality.values()), equality


if __name__ == "__main__":
    main()

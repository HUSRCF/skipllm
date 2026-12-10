"""Validate the tuned convolution against the stock 4096 DP4 training entry."""

import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def load_arm(root, arm, fused):
    assert (root / f"{arm}.exit").read_text().strip() == "0"
    folder = root / arm
    config = read(folder / "design.json")
    assert config.pop("probe_fused_conv_forward", False) is fused
    assert config["context"] == 4096 and config["world"] == 4 and config["fused_9b_sft"]
    speed = read(folder / "benchmark.json")
    assert speed["timed_steps"] == 6 and speed["parameter_bytes"] == 17_924_391_938
    calls = []
    backward = [[], []]
    for rank in range(4):
        if fused:
            observed = read(folder / f"benchmark-conv-rank-{rank}.json")
            assert observed.get("4096", 0) >= 720 and observed.get("1318", 0) >= 216, observed
            calls.append(observed)
        intervals = read(folder / f"benchmark-replay-rank-{rank}.json")
        assert [(event["step"], event["microbatch"]) for event in intervals] == [
            (step, micro) for step in range(3, 9) for micro in range(2)
        ]
        for event in intervals:
            backward[event["microbatch"]].append(event["backward_ms"])
    curve = [json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in curve] == list(range(1, 9))
    invariants = dict(config=config,
                      curves=[{k: v for k, v in row.items() if k not in ("wall_sec", "memory_gib")} for row in curve],
                      validation=[read(folder / f"subval-step-{step}.json") for step in (0, 8)],
                      outputs={key: speed[key] for key in ("input_tokens", "supervised_tokens", "full_weights_sha256")})
    return dict(benchmark=speed, replay_backward_ms=sum(median(samples) for samples in backward),
                calls_per_rank=calls), invariants


def main():
    root = Path(__file__).resolve().parent
    assert (root / "training/overall-training").read_text().strip() == "0"
    operator = read(root / "conv-native-round.json")
    assert operator["rounding"]["cases"] == 195844 and operator["rounding"]["mismatched"] == 0
    assert len(operator["measurements"]) == 36 and all(row["bit_differences"] == 0 for row in operator["measurements"])
    fused, actual = load_arm(root / "training", "fused-conv", True)
    reference, expected = load_arm(root / "training", "reference", False)
    equality = {key: actual[key] == expected[key] for key in expected}
    previous = read(root.parent / "bm/summary.json")["production"]["benchmark"]
    equality["previous_weights"] = previous["full_weights_sha256"] == fused["benchmark"]["full_weights_sha256"]
    speed = reference["benchmark"]["seconds"] / fused["benchmark"]["seconds"]
    summary = dict(fused=fused, reference=reference, equality=equality, throughput_ratio=speed)
    (root / "conv-training-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    assert all(equality.values()), equality


if __name__ == "__main__":
    main()

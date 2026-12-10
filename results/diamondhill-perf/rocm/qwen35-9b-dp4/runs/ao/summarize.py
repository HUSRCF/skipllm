"""Verify replay Writer retention, memory, speed and exact updates."""

from collections import Counter
import json
from pathlib import Path
import re
import sys


def read(path):
    return json.loads(path.read_text())


def load_arm(root, name, layers, *, cache_rows=4096, verify_writer=True, resident_gib=9):
    path = root / name
    assert (root / f"{name}.exit").read_text().strip() == "0"
    config = read(path / "design.json")
    assert config.pop("retain_replay_writer_layers", 0) == layers
    assert config["retain_replay_vocab_rows"] == cache_rows and config["context"] == 4096
    assert config["pipelined_adamw_gib"] == resident_gib
    benchmark = read(path / "benchmark.json")
    assert benchmark["timed_steps"] == 4 and benchmark["parameter_bytes"] > 17_000_000_000
    metrics = [json.loads(row) for row in (path / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in metrics] == list(range(1, 7))
    totals = Counter()
    replay = []
    for rank in range(config["world"]):
        replay_rows = read(path / f"benchmark-replay-memory-rank-{rank}.json")
        assert [(row["step"], row["microbatch"]) for row in replay_rows] == [
            (step, micro) for step in range(3, 7) for micro in (0, 1)
        ]
        replay.extend(replay_rows)
        if verify_writer:
            counts = read(path / f"benchmark-writer-rank-{rank}.json")
            assert sum(row["calls"] for row in counts) == 72
            for row in counts:
                assert row["retained_layers"] == (layers if row["sequence"] == 4096 else 0)
                totals[row["sequence"], row["retained_layers"]] += row["calls"]
    if verify_writer:
        assert totals[4096, layers] == 32
    expected = dict(
        config=config,
        metrics=[{k: v for k, v in row.items() if k not in ("wall_sec", "memory_gib")} for row in metrics],
        validation=[read(path / f"subval-step-{s}.json") for s in (0, 6)],
        workload_and_weights={k: benchmark[k] for k in ("input_tokens", "supervised_tokens", "full_weights_sha256")},
    )
    return dict(
        layers=layers, benchmark=benchmark, verified_replay_calls=totals[4096, layers] if verify_writer else None,
        end_of_replay_forward_gib={key: max(row[key] for row in replay) / 2**30 for key in ("allocated", "reserved")},
        rank0_timed_step_seconds=[round(a["wall_sec"] - b["wall_sec"], 2)
                                  for a, b in zip(metrics[2:], metrics[1:-1], strict=True)],
    ), expected


def main():
    root, prior = (Path(arg) for arg in sys.argv[1:])
    assert (root / "overall-writer").read_text().strip() == "0"
    first, expected_first = load_arm(prior, "full", 0, verify_writer=False)
    last, expected = load_arm(root, "control", 0)
    assert expected_first == expected, "The before and after controls must be numerically identical"
    first_seconds = first["benchmark"]["seconds"]
    last_seconds = last["benchmark"]["seconds"]
    cases = {}
    for layers in (4, 8, 16):
        name = f"writer-{layers}"
        status = root / f"{name}.exit"
        if not status.exists():
            continue
        if int(status.read_text()) != 0:
            assert re.search(r"OutOfMemoryError|(?:HIP|CUDA) out of memory",
                             (root / f"{name}.log").read_text(), re.I)
            cases[str(layers)] = {"oom": True}
            continue
        result, actual = load_arm(root, name, layers)
        seconds = result["benchmark"]["seconds"]
        result.update(oom=False, speed_vs_control_mean=(first_seconds+last_seconds)/2/seconds,
                      speed_vs_faster_control=min(first_seconds,last_seconds)/seconds)
        for key in expected:
            result[f"same_{key}"] = expected[key] == actual[key]
        cases[str(layers)] = result
    (root / "summary.json").write_text(json.dumps(dict(
        control_before=first, control_after=last, candidates=cases,
    ), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

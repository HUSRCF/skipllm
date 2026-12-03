"""Summarize paired training windows from the scored CoT slice."""

import json
from pathlib import Path


def paired(root, names, start, stop, device, varied_settings):
    logs = {}
    designs = {}
    for name in names:
        path = root / name
        designs[name] = json.loads((path / "design.json").read_text())
        curve = [json.loads(line) for line in (path / "curve.jsonl").read_text().splitlines()]
        stop_report = json.loads((path / "done.json").read_text())
        assert [row["step"] for row in curve] == list(range(1, stop + 1)) == list(range(1, stop_report["step"] + 1))
        logs[name] = {row["step"]: row for row in curve}
    ref, cand = names
    design_keys = set(designs[ref]) | set(designs[cand])
    assert {key for key in design_keys if designs[ref].get(key) != designs[cand].get(key)} == varied_settings
    target_key = "supervised_tokens_since_start"
    assert all(logs[ref][i][target_key] == logs[cand][i][target_key] for i in logs[ref])

    runs = {}
    for name, rows in logs.items():
        elapsed = rows[stop]["wall"] - rows[start]["wall"]
        targets = rows[stop][target_key] - rows[start][target_key]
        slot_key = "computed_input_tokens_since_start" if "computed_input_tokens_since_start" in rows[stop] else "tokens"
        runs[name] = {"warm_seconds": elapsed, "supervised_tokens": targets,
                      "supervised_tokens_per_second": targets / elapsed,
                      "computed_input_slots": rows[stop][slot_key] - rows[start][slot_key],
                      "peak_reserved_gib": rows[stop]["memory_gib"]}

    return {"hip_device": device, "warm_steps": [start + 1, stop], "runs": runs,
            "speedup": runs[cand]["supervised_tokens_per_second"] / runs[ref]["supervised_tokens_per_second"],
            "first_step_loss_delta": logs[cand][1]["loss"] - logs[ref][1]["loss"],
            "computed_slots_reduction": 1 - runs[cand]["computed_input_slots"] / runs[ref]["computed_input_slots"]}


def main():
    root = Path(__file__).resolve().parent
    teacher = json.loads((root / "cache" / "scoring.json").read_text())
    shards = [shard for split in teacher["splits"].values() for shard in split["shards"]]
    summary = {"teacher": {key: sum(shard[key] for shard in shards)
                           for key in ("rows", "targets", "prefill_tokens", "seconds")},
               "joint_vocab": paired(root, ("reference", "candidate"), 8, 24, 4, {"chunk", "joint_vocab"}),
               "trim_padding": paired(root, ("candidate-r2", "trim"), 32, 48, 6, {"cached_trim_multiple"})}
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

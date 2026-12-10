"""Verify production pair dispatch, full weights and 4096 throughput."""

import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def load(root, name, paired):
    assert (root / f"{name}.exit").read_text().strip() == "0"
    arm = root / name
    config = read(arm / "design.json")
    assert config.pop("paired_replay_vocab_gradient", False) is paired
    assert config["fused_replay_vocab_gradient"] is True
    benchmark = read(arm / "benchmark.json")
    assert benchmark["timed_steps"] == 4 and benchmark["parameter_bytes"] > 17_000_000_000
    rows = [json.loads(line) for line in (arm / "curve.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(1, 7))
    curves = [{key: val for key, val in row.items() if key not in ("wall_sec", "memory_gib")} for row in rows]
    phases = {0: [], 1: []}
    for rank in range(config["world"]):
        path = arm / f"benchmark-head-calls-rank-{rank}.json"
        expected = {
            (step, micro, kind): count for step in range(2, 7) for micro in range(2)
            for kind, count in (("single", 1), ("pair", 47)) if paired
        }
        if not paired:
            expected = {(step, micro, "single"): 95 for step in range(2, 7) for micro in range(2)}
        calls = read(path)
        assert {(row["step"], row["microbatch"], row["kind"]): row["count"] for row in calls} == expected
        events = read(arm / f"benchmark-replay-rank-{rank}.json")
        assert [(row["step"], row["microbatch"]) for row in events] == [
            (step, micro) for step in range(3, 7) for micro in range(2)]
        for row in events:
            phases[row["microbatch"]].append(row["backward_ms"])
    validation = [read(arm / f"subval-step-{step}.json") for step in (0, 6)]
    values = {key: benchmark[key] for key in ("input_tokens", "supervised_tokens", "full_weights_sha256")}
    backward = [median(phases[micro]) for micro in range(2)]
    return dict(benchmark=benchmark, backward_ms_per_micro=backward, replay_backward_ms=sum(backward)), dict(
        config=config, curves=curves, validation=validation, values=values,
    )


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-production").read_text().strip() == "0"
    assert (root / "overall-single-audit").read_text().strip() == "0"
    assert "--paired-replay-vocab-gradient requires --fused-replay-vocab-gradient" in (root / "invalid.log").read_text()
    cases = read(root / "cpu-order.json")
    assert [row["chunks"] for row in cases] == list(range(1, 10)) and all(row["exact"] for row in cases)
    candidate, actual = load(root, "paired", True)
    reference, expected = load(root, "reference", False)
    prior = read(root.parent / "bc" / "summary.json")
    single_audit = [read(root / f"single-audit-{rank}.json") for rank in range(4)]
    assert all(row["rank"] == rank and row["exact"] and row["elements"] == 248_320 * 4096
               for rank, row in enumerate(single_audit))
    assert actual["config"] == expected["config"]
    assert all(actual["values"][key] == expected["values"][key] for key in ("input_tokens", "supervised_tokens"))
    summary = dict(
        candidate=candidate, reference=reference,
        prior_candidate=prior["candidate"]["benchmark"]["input_tokens_per_second"],
        prior_reference=prior["reference"]["benchmark"]["input_tokens_per_second"],
        exact={key: actual[key] == expected[key] for key in expected},
        reference_matches_prior_weights=expected["values"]["full_weights_sha256"] ==
                                        prior["reference"]["benchmark"]["full_weights_sha256"],
        prior_single_kernel_ms=median(row["prior_ms"] for row in single_audit),
        current_single_kernel_ms=median(row["current_ms"] for row in single_audit),
        speed_vs_reference=reference["benchmark"]["seconds"] / candidate["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Audit the Registered-v2 DP4 sparse short-path KL comparison."""

import argparse
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def load_arm(run, name, uses_sparse):
    path = run / name
    benchmark = read(path / "benchmark.json")
    records = [json.loads(line) for line in (path / "curve.jsonl").read_text().splitlines()]
    steps = len(records)
    if not records or [row["step"] for row in records] != list(range(1, steps + 1)):
        raise ValueError(f"Invalid training sequence in {path}")
    dispatch = {}
    archived = path / "dispatch.json"
    rows = (read(archived) if archived.is_file() else
            [json.loads(line) for line in (run / f"{name}.log").read_text().splitlines()
             if line.startswith('{"rank":') and "retained_fla_source_sha256" in line])
    for row in rows:
        if row["rank"] in dispatch:
            raise ValueError(f"Duplicate rank audit in {path}")
        dispatch[row["rank"]] = row
    if set(dispatch) != {0, 1, 2, 3}:
        raise ValueError(f"Missing DP4 rank dispatch audit in {path}")
    for row in dispatch.values():
        if not row["calls"] or (row["sparse_kl_calls"] > 0) != uses_sparse:
            raise ValueError(f"Incorrect retained FLA or sparse KL dispatch in {path}")
    rate = benchmark["input_tokens"] / benchmark["seconds"]
    if not math.isclose(rate, benchmark["input_tokens_per_second"], rel_tol=1e-10):
        raise ValueError(f"Reported throughput disagrees with measured work in {path}")
    return {
        "name": name, "design": read(path / "design.json"), "benchmark": benchmark,
        "training": [{key: value for key, value in row.items() if key not in {"wall_sec", "memory_gib"}}
                     for row in records],
        "initial": read(path / "subval-step-0.json"), "final": read(path / f"subval-step-{steps}.json"),
        "dispatch": dispatch,
    }


def compare(control, candidate):
    before, after = control["benchmark"], candidate["benchmark"]
    work = ("input_tokens", "supervised_tokens", "timed_steps", "sampled_weights_sha256")
    checks = {key: before[key] == after[key] for key in work}
    checks.update({key: control[key] == candidate[key] for key in ("design", "training", "initial", "final")})
    checks["fla_dispatch"] = all(
        before_rank["calls"] == candidate["dispatch"][rank]["calls"]
        and before_rank["retained_fla_source_sha256"] == candidate["dispatch"][rank]["retained_fla_source_sha256"]
        for rank, before_rank in control["dispatch"].items()
    )
    rates = [result["input_tokens_per_second"] for result in (before, after)]
    return dict(arms=[control["name"], candidate["name"]], throughput=rates,
                speedup_pct=100 * (rates[1] / rates[0] - 1), audit=checks,
                work={key: before[key] for key in work},
                peak_reserved_gib=[result["max_reserved_gib"] for result in (before, after)],
                candidate_sparse_kl_calls={rank: row["sparse_kl_calls"] for rank, row in candidate["dispatch"].items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = []
    for order in ("first", "last"):
        control = load_arm(args.run, f"retained-control-{order}", uses_sparse=False)
        candidate = load_arm(args.run, f"retained-sparse-{order}", uses_sparse=True)
        pairs.append(compare(control, candidate))
    args.out.write_text(json.dumps(dict(run=args.run.name, pairs=pairs), indent=2, allow_nan=False) + "\n")
    if not all(all(pair["audit"].values()) for pair in pairs):
        raise SystemExit("The measured pairs differ in training state, evaluation, or measured work")


if __name__ == "__main__":
    main()

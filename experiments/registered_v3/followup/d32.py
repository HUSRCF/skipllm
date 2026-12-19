"""Validate the existing d32 pilot and frozen 32-way test split without test scoring."""
import argparse
import json
import math
from common import (DECODE, OLD, checked, dynamic, emit, fingerprint, hardtrunc,
                    require, rows, sha, source)

PILOT_SHA = "929aceb86717a2ca77d4ddbcad48178f8788345a9ff6b1f6dcd603c09710f3d9"


def recover(pilot, receipt, identity):
    """A later independent replay must recover every greedy token and route, without keys."""
    require(receipt["identity"] == identity, "Replay identity mismatch")
    replay = {r["id"]: r for r in receipt["trials"]}
    require(replay.keys() == pilot.keys() and len(receipt["trials"]) == len(pilot),
            "Expected one replay per pilot item")
    lo, hi = -math.inf, math.inf
    for uid, row in pilot.items():
        sample = replay[uid]
        scores = sample["writer_scores"]
        require(sample["token_ids"] == row["token_ids"], "Pilot greedy output mismatch")
        require(len(scores) == len(row["decode_routes"]), "Missing writer scores")
        for score, routed in zip(scores, row["decode_routes"], strict=True):
            require(type(score) in (int, float) and math.isfinite(score), "Invalid score")
            if routed:
                hi = min(hi, score)
            else:
                lo = max(lo, score)
    require(math.isfinite(lo) and math.isfinite(hi) and lo < hi, "No separating threshold")
    # The stored kernel decision is score > tau. The left boundary is inclusive.
    return dict(lower_inclusive=lo, upper_exclusive=hi, equivalent_pilot_tau=lo)


def main():
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-replay", type=Path, help="Local score receipt from a separate pilot replay")
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    plan, prompts, prompt_digest = source("pilot")
    _, test, test_digest = source("test")
    require(not prompts.keys() & test.keys(), "Pilot intersects test IDs")
    _, model = dynamic(plan, "08b")
    ref = hardtrunc("08b")
    lock = checked(OLD / "locked-tau-star-08b.json", plan["threshold_lock_sha256"]["08b"])
    require(lock["checkpoint_sha256"] == model["sha256"] and lock["locked_tau_star"] == model["locked_tau"],
            "Wrong router head or weights")
    alias, = [a for a in lock["all_evaluated_candidates"] if a.get("timing_arm_key") == "dynamic-online-d32"]
    require(alias["candidate"] == "cot-warmup-online-d31" and alias["tau"] == 2.0, "Alias changed")
    raw = OLD / "eval-pilot/cot-warmup-online-d32/raw.jsonl"
    pilot = rows(raw, PILOT_SHA, 400)
    require(pilot.keys() == prompts.keys(), "Wrong historical d32 pilot")
    deep = count = 0
    for row in pilot.values():
        bits = row["decode_routes"]
        require(row["arch_mode"] == model["mode"] and (row["short_depth"], row["full_depth"]) == (15, 24),
                "Wrong pilot architecture")
        require(len(bits) + 1 == len(row["token_ids"]) == row["completion_tokens"] <= 384
                and row["routes"] == [1] + bits and set(bits) <= {0, 1}, "Invalid decode history")
        count += len(bits)
        deep += sum(bits)
    require((count, deep) == (57524, 19233), "Historical depth mismatch")
    identity = dict(checkpoint_sha256=model["sha256"], pilot_prompts_sha256=prompt_digest,
                    pilot_raw_sha256=PILOT_SHA, router="joint", scale="08b")
    threshold = None
    if args.pilot_replay:
        threshold = recover(pilot, json.loads(args.pilot_replay.read_bytes()), identity)
        require(not threshold["lower_inclusive"] <= alias["tau"] < threshold["upper_exclusive"],
                "Rejected the historical d31 alias")
        threshold["replay_sha256"] = sha(args.pilot_replay)
    shards = [list(test)[k::32] for k in range(32)]
    require(sorted(map(len, shards)) == [190]*11 + [191]*21 and
            len({i for shard in shards for i in shard}) == 6101, "Wrong shards")
    emit("d32", dict(status="pilot_equivalent_only" if threshold else "pending_pilot_replay",
                     analysis="post_hoc_depth_sensitivity", identity=identity, decode=DECODE,
                     excluded_d31_tau=alias["tau"], registered_tau=model["locked_tau"], d32=threshold,
                     historical_pilot=dict(n=400, decode_steps=count, deep=deep, depth=15+9*deep/count),
                     test_prompts_sha256=test_digest, reference=ref,
                     test_shards=[dict(index=i, n=len(s), ids_sha256=fingerprint(s))
                                  for i, s in enumerate(shards)]))
    if args.require_ready and threshold is None:
        raise SystemExit("Blocked. No pilot-equivalent threshold verified.")


if __name__ == "__main__":
    main()

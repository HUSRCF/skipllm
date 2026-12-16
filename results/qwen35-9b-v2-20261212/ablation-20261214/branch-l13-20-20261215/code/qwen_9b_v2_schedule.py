"""Seal the shared two-epoch 9B update order before the registered smoke test."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from qwen_math_cot_sft import build_replay_schedule
from teacher_rollouts import digest


SEED = 3417
MATH_PER_STEP = 64
REPLAY_PER_STEP = 4
SEAM_STEPS = 600
SFT_STEPS = 3916
SCIENCE = "webinstruct_science"
BANK = {"fineweb_train_rows": 20000, "replay_sources": {"finemath-4plus": 10000, "fineweb-edu": 10000},
        "replay_fineweb_period": 2}


def plan_updates(groups, seed):
    if not all(1 <= len(group) <= 2 for group in groups):
        raise ValueError("The registered schedule expects verified Top-1/2 trajectories")
    n = len(groups)
    steps, unused = divmod(n, MATH_PER_STEP)
    if steps * 2 != SFT_STEPS:
        raise ValueError(f"Expected two {SFT_STEPS // 2}-step epochs, found {steps}")
    if any(len(g) == 2 and g[-1]["resp_len"] < g[0]["resp_len"] for g in groups):
        raise ValueError("The verified input does not put the shortest trace first")
    singletons = {i for i,g in enumerate(groups) if len(g)==1 and g[0]["dataset"] != SCIENCE}
    if len(singletons) < 2*unused:
        raise ValueError("Insufficient singleton math/code questions to preserve all distinct traces")
    schedule, dropped, coverage, domain_counts = [], [], set(), []
    for epoch in range(2):
        perm = np.random.default_rng([seed, 101, epoch]).permutation(n).tolist()
        previous = dropped[0] if epoch else []
        available = singletons.difference(previous)
        omitted = [i for i in reversed(perm) if i in available][:unused]
        dropped.append(omitted)
        held_out = set(omitted).union(previous)
        roster = previous + [i for i in perm if i not in held_out]
        if len(roster) != steps*MATH_PER_STEP or len(set(roster)) != len(roster):
            raise ValueError("Incorrect per-epoch coverage")
        counts = Counter(groups[i][0]["dataset"] for i in roster)
        domain_counts.append(dict(sorted(counts.items())))
        micro_rng = np.random.default_rng([seed,211,epoch])
        for start in range(0,len(roster),MATH_PER_STEP):
            batch = [(i, len(groups[i])-1 if epoch else 0) for i in roster[start:start+MATH_PER_STEP]]
            batch.sort(key=lambda r: groups[r[0]][r[1]]["full_ids"].numel(), reverse=True)
            # Keep each four-rank microbatch length-aligned. Shuffle the 16 microbatches within the update.
            order = micro_rng.permutation(16).tolist()
            schedule.append([pair for j in order for pair in batch[4*j:4*j+4]])
            coverage.update(batch)
    expected = {(i,j) for i,group in enumerate(groups) for j in range(len(group))}
    if coverage != expected:
        raise ValueError("The two epochs do not cover every verified trajectory")
    return schedule,dropped,domain_counts,len(coverage)


def create(data, output):
    manifest = json.loads((data/"sft-data-manifest.json").read_text())
    source = data/"math-train-grouped.pt"
    checksum = digest(source)
    if checksum != manifest["sha256"][source.name]:
        raise ValueError("Supervision failed its original checksum")
    groups = torch.load(source, mmap=True, map_location="cpu", weights_only=False)
    if len(groups) != 125369 or len({g[0]["id"] for g in groups}) != len(groups):
        raise ValueError("Unexpected unique 9B train pool")
    updates,dropped,counts,covered = plan_updates(groups,SEED)
    if covered != 197500 or not all(c.get(SCIENCE)==8950 for c in counts):
        raise ValueError("Unexpected trajectory or science exposure coverage")
    replay = build_replay_schedule(BANK, SEAM_STEPS + SFT_STEPS, REPLAY_PER_STEP, SEED)
    if len(set(replay.ravel().tolist())) != replay.size:
        raise ValueError("The proposed replay bank recycles windows")
    plan = {
        "seed": SEED, "context":4096, "supervision_sha256": checksum, "replay_bank_shape": BANK,
        "sft": {"supervision": updates, "replay": replay[SEAM_STEPS:].tolist()},
        "seam": {"supervision": updates[:SEAM_STEPS], "replay": replay[:SEAM_STEPS].tolist()},
        "coverage": {"unique_questions":len(groups), "distinct_trajectories":covered,
                     "sft_exposures":SFT_STEPS*MATH_PER_STEP, "omissions":dropped, "epoch_dataset_counts":counts,
                     "sft_replay_positions": SFT_STEPS*REPLAY_PER_STEP*4096},
    }
    payload = json.dumps(plan,separators=(",",":"),ensure_ascii=True) + "\n"
    path = output.with_suffix(".tmp")
    path.write_text(payload)
    if output.is_file() and output.read_text()!=payload:
        raise ValueError("The existing schedule already has a different recipe")
    path.replace(output)
    print(json.dumps({**plan["coverage"],"schedule_sha256":digest(output)}),flush=True)


def load(path, phase, manifest, *, seed, world, batch_math, math_micros, replay_micros, batch_fineweb):
    plan = json.loads(path.read_text())
    if (seed != plan["seed"] or plan["context"] != manifest["context"]
            or plan["supervision_sha256"] != manifest["sha256"]["math-train-grouped.pt"]
            or plan["replay_bank_shape"] != {k:manifest.get(k) for k in BANK}
            or plan["replay_bank_shape"] != BANK
            or (world,batch_math,math_micros,replay_micros,batch_fineweb) != (4,1,16,1,1)):
        raise ValueError("The frozen schedule requires the registered DP4 data and microbatch recipe")
    stage = plan[phase]
    n = SEAM_STEPS if phase=="seam" else SFT_STEPS
    if len(stage["supervision"])!=n or len(stage["replay"])!=n:
        raise ValueError("A frozen stage has the wrong update count")
    return stage


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    create(a.data,a.output)

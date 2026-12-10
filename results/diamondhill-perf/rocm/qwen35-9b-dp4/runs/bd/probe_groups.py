"""Compare three/four-chunk vocabulary updates on authorized HIP 0–3."""

import argparse
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
import triton

import qwen_replay_vocab as stock
from replay_group import launch
from replay_pair import launch as pair, selected_tile


RUN = Path(__file__).resolve().parent
CONFIGS = tuple((group, (rows, cols, waves, occupancy, grid, move_second))
                for group in (3, 4)
                for rows, cols, waves in ((128, 128, 8), (128, 128, 4), (64, 256, 4),
                                          (64, 256, 8), (128, 256, 8), (64, 128, 4))
                for occupancy, grid, move_second in ((1, False, False), (1, False, True),
                                                     (2, False, False), (1, True, True)))


def worker(rank, phase, configs):
    assert torch.version.hip and torch.cuda.device_count() == 1
    opts = dict(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(3193 + rank)
    parts = [(torch.randn((128, stock.VOCABULARY), **opts) * (0.004 + index / 2000),
              torch.randn((128, stock.WIDTH), **opts)) for index in range(12)]
    base = torch.randn((stock.VOCABULARY, stock.WIDTH), **opts) * 0.1
    expected = base.clone()
    pair_work = base.clone()
    candidate = base.clone()
    pair_tile = selected_tile()

    def separate():
        for start in range(0, len(parts), 2):
            pair(*parts[start], *parts[start+1], pair_work, pair_tile)

    def mismatch(left, right):
        count = torch.zeros((), device=left.device, dtype=torch.int64)
        for a, b in zip(left.split(16384), right.split(16384), strict=True):
            count.add_((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
        return count.item()

    def samples(fn):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(5)]
        for first, last in events:
            first.record()
            fn()
            last.record()
        torch.cuda.synchronize()
        return [first.elapsed_time(last) for first, last in events]

    for dy, hidden in parts:
        stock._accumulate_weight_gradient(dy, hidden, expected)
    separate()
    assert mismatch(expected, pair_work) == 0
    result = []
    for group, tile in configs:
        def grouped():
            for start in range(0, len(parts), group):
                launch(parts[start:start + group], candidate, tile)

        candidate.copy_(base)
        try:
            kernel = launch(parts[:group], candidate, tile)
            candidate.copy_(base)
            grouped()
            count = mismatch(expected, candidate)
            row = dict(group=group, tile=tile, bits_different=count, elements=base.numel(),
                       vgpr=kernel.n_regs, spills=kernel.n_spills)
            if count == 0 and kernel.n_spills == 0:
                measurements = [samples(separate), samples(grouped), samples(grouped), samples(separate)]
                row["reference_ms"] = median(measurements[0] + measurements[3])
                row["candidate_ms"] = median(measurements[1] + measurements[2])
                row["ratio"] = row["reference_ms"] / row["candidate_ms"]
        except (triton.CompilationError, triton.OutOfResources, RuntimeError) as error:
            row = dict(group=group, tile=tile, error=str(error)[:1200])
        result.append(row)
        (RUN / f"{phase}-{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(row), flush=True)


def schedule(name, configs, devices):
    with ExitStack() as buffers:
        jobs = []
        for rank, (device, items) in enumerate(zip(devices, configs, strict=True)):
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(device)
            log = buffers.enter_context((RUN / f"{name}-{rank}.log").open("w"))
            argv = [sys.executable, "-u", __file__, "--worker", str(rank), name, json.dumps(items)]
            jobs.append(subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT))
        statuses = [job.wait() for job in jobs]
        if any(statuses):
            raise SystemExit(f"Grouped replay probe failed: {statuses}")
    return [json.loads((RUN / f"{name}-{rank}.json").read_text()) for rank in range(len(devices))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3)
    args = parser.parse_args()
    if args.worker:
        rank, phase, configs = args.worker
        worker(int(rank), phase, json.loads(configs))
        return
    devices = (0, 1, 2, 3)
    lease = importlib.import_module("run-diamondhill").lease_group
    with lease(devices):
        scan = schedule("scan", [CONFIGS[rank::4] for rank in range(4)], devices)
        rows = [row for group in scan for row in group]
        finalists = sorted((row for row in rows if row.get("ratio", 0) > 1.015),
                           key=lambda row: row["ratio"], reverse=True)[:4]
        if not finalists:
            print("No exact group of three or four improved on pairs.", flush=True)
            return
        configs = [(row["group"], row["tile"]) for row in finalists]
        confirm = schedule("confirm", [configs] * len(devices), devices)
        winners = []
        for index, (group, tile) in enumerate(configs):
            choices = [rank[index] for rank in confirm]
            if all(row.get("bits_different") == 0 and row.get("ratio", 0) > 1.01 for row in choices):
                winners.append(dict(group=group, tile=tile, ratio=median(row["ratio"] for row in choices),
                                    ranks=choices))
        if winners:
            best = max(winners, key=lambda row: row["ratio"])
            (RUN / "group-tile.json").write_text(json.dumps(best, indent=2) + "\n")
            print(json.dumps(best), flush=True)


if __name__ == "__main__":
    main()

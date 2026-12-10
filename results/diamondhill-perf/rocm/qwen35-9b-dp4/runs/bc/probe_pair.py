"""Benchmark and validate paired replay dW accumulation on DiamondHill HIP 0–3."""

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
from replay_pair import launch


RUN = Path(__file__).resolve().parent
TILES = tuple((rows, cols, waves, occupancy, grid, dot_order)
              for rows, cols, waves in ((128, 256, 8), (64, 256, 4), (128, 128, 4),
                                        (64, 128, 4), (128, 256, 4), (128, 128, 8), (64, 512, 8))
              for occupancy, grid, dot_order in ((1, False, False), (2, False, False),
                                                  (1, True, False), (1, False, True)))


def batch(device, seed):
    torch.manual_seed(seed)
    opts = dict(device=device, dtype=torch.bfloat16)
    dy0 = torch.randn((128, stock.VOCABULARY), **opts) * 0.005
    dy1 = torch.randn_like(dy0) * 0.004
    h0 = torch.randn((128, stock.WIDTH), **opts)
    h1 = torch.randn_like(h0)
    base = torch.randn((stock.VOCABULARY, stock.WIDTH), **opts) * 0.1
    return dy0, h0, dy1, h1, base


def count_differences(expected, candidate):
    count = torch.zeros((), device=expected.device, dtype=torch.int64)
    for a, b in zip(expected.split(16384), candidate.split(16384), strict=True):
        count.add_(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
    return count.item()


def worker(part, tiles, group_name):
    assert torch.version.hip and torch.cuda.device_count() == 1
    dy0, h0, dy1, h1, base = batch(torch.device("cuda"), 1482 + part)
    expected = base.clone()
    candidate = base.clone()

    def standard():
        stock._accumulate_weight_gradient(dy0, h0, expected)
        stock._accumulate_weight_gradient(dy1, h1, expected)

    def time_case(fn, samples=7):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(samples)]
        for start, stop in events:
            start.record()
            fn()
            stop.record()
        torch.cuda.synchronize()
        return [start.elapsed_time(stop) for start, stop in events]

    output = []
    for tile in tiles:
        expected.copy_(base)
        candidate.copy_(base)
        standard()
        try:
            kernel = launch(dy0, h0, dy1, h1, candidate, tile)
            different = count_differences(expected, candidate)
            row = dict(tile=tile, elements=expected.numel(), bits_different=different,
                       vgpr=kernel.n_regs, spills=kernel.n_spills)
            if different == 0 and kernel.n_spills == 0:
                fused = lambda: launch(dy0, h0, dy1, h1, candidate, tile)
                times = [time_case(standard), time_case(fused), time_case(fused), time_case(standard)]
                row["reference_ms"] = median(times[0] + times[3])
                row["candidate_ms"] = median(times[1] + times[2])
                row["ratio"] = row["reference_ms"] / row["candidate_ms"]
        except (triton.CompilationError, triton.OutOfResources, RuntimeError) as err:
            row = dict(tile=tile, error=str(err)[:1000])
        output.append(row)
        (RUN / f"{group_name}-{part}.json").write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(row), flush=True)


def schedule(group_name, groups, device_ids):
    with ExitStack() as files:
        processes = []
        for part, (device, tiles) in enumerate(zip(device_ids, groups, strict=True)):
            env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(device)
            file = files.enter_context((RUN / f"{group_name}-{part}.log").open("w"))
            args = [sys.executable, "-u", __file__, "--part", str(part), "--group", group_name,
                    "--tiles", json.dumps(tiles)]
            processes.append(subprocess.Popen(args, env=env, stdout=file, stderr=subprocess.STDOUT))
        statuses = [process.wait() for process in processes]
        if any(statuses):
            raise SystemExit(f"Vocabulary tests failed: {statuses}")
    return [json.loads((RUN / f"{group_name}-{part}.json").read_text()) for part in range(len(groups))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int)
    parser.add_argument("--group")
    parser.add_argument("--tiles")
    args = parser.parse_args()
    if args.part is not None:
        worker(args.part, json.loads(args.tiles), args.group)
        return
    devices = (0, 1, 2, 3)
    lease = importlib.import_module("run-diamondhill").lease_group
    with lease(devices):
        groups = schedule("scan", [TILES[part::4] for part in range(4)], devices)
        tested = [row for group in groups for row in group]
        fast = sorted((row for row in tested if row.get("ratio", 0) > 1.03),
                      key=lambda row: row["ratio"], reverse=True)
        if not fast:
            print("No exact paired tile improved the two single launches.", flush=True)
            return
        finalists = [row["tile"] for row in fast[:3]]
        confirmations = schedule("confirm", [finalists] * 4, devices)
        winners = []
        for index, tile in enumerate(finalists):
            rows = [group[index] for group in confirmations]
            if all(row.get("bits_different") == 0 and row.get("ratio", 0) > 1.02 for row in rows):
                winners.append(dict(tile=tile, confirmed_ratio=median(row["ratio"] for row in rows), ranks=rows))
        if winners:
            best = max(winners, key=lambda row: row["confirmed_ratio"])
            (RUN / "tile.json").write_text(json.dumps(best, indent=2) + "\n")
            print(json.dumps(best), flush=True)


if __name__ == "__main__":
    main()

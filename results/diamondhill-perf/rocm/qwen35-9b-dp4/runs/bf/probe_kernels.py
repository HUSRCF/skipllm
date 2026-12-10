"""Check the final production replay kernels against independently validated originals."""

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch

import previous_vocab as prior
import qwen_replay_vocab as current
from replay_pair import launch as prototype_pair, selected_tile


RUN = Path(__file__).resolve().parent


def worker(rank):
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.manual_seed(171 + rank)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    dy = torch.randn((128, current.VOCABULARY), **opts) * .005
    hidden = torch.randn((128, current.WIDTH), **opts)
    control = torch.randn((current.VOCABULARY, current.WIDTH), **opts) * .1
    revised = control.clone()

    def benchmark(fn, dest):
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(12)]
        for first, last in events:
            first.record()
            fn(dy, hidden, dest)
            last.record()
        torch.cuda.synchronize()
        return [first.elapsed_time(last) for first, last in events]

    prior._accumulate_weight_gradient(dy, hidden, control)
    current._accumulate_weight_gradient(dy, hidden, revised)
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
               for a, b in zip(control.split(16384), revised.split(16384), strict=True))

    previous, new = [], []
    for arm in ("prior", "current", "current", "prior"):
        if arm == "prior":
            previous.extend(benchmark(prior._accumulate_weight_gradient, control))
        else:
            new.extend(benchmark(current._accumulate_weight_gradient, revised))
    second_dy = torch.randn_like(dy) * 0.004
    second_hidden = torch.randn_like(hidden)
    pair_inputs = dy, hidden, second_dy, second_hidden
    revised.copy_(control)
    expected = control.clone()
    prior._accumulate_weight_gradient(dy, hidden, expected)
    prior._accumulate_weight_gradient(second_dy, second_hidden, expected)
    current._accumulate_weight_pair(*pair_inputs, revised)
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
               for a, b in zip(expected.split(16384), revised.split(16384), strict=True))

    pair_tile = selected_tile()

    def run_prototype(first, features, dest):
        prototype_pair(first, features, second_dy, second_hidden, dest, pair_tile)

    def run_current(first, features, dest):
        current._accumulate_weight_pair(first, features, second_dy, second_hidden, dest)

    pair_old, pair_new = [], []
    for arm in ("prototype", "current", "current", "prototype"):
        if arm == "prototype":
            pair_old.extend(benchmark(run_prototype, control))
        else:
            pair_new.extend(benchmark(run_current, revised))

    data = dict(rank=rank, exact=True, elements=control.numel(), prior_ms=median(previous),
                current_ms=median(new), prior_samples=previous, current_samples=new,
                pair_prototype_ms=median(pair_old), pair_current_ms=median(pair_new),
                prototype_pair_samples=pair_old, current_pair_samples=pair_new)
    (RUN / f"single-audit-{rank}.json").write_text(json.dumps(data, indent=2) + "\n")


def main():
    if len(sys.argv) == 2:
        worker(int(sys.argv[1]))
        return
    devices = (0, 1, 2, 3)
    lease = importlib.import_module("run-diamondhill").lease_group
    with lease(devices), ExitStack() as files:
        children = []
        for rank in devices:
            environment = {name: value for name, value in os.environ.items()
                           if name not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            environment["ROCR_VISIBLE_DEVICES"] = str(rank)
            output = files.enter_context((RUN / f"single-audit-{rank}.log").open("w"))
            args = [sys.executable, "-u", __file__, str(rank)]
            children.append(subprocess.Popen(args, env=environment, stdout=output, stderr=subprocess.STDOUT))
        statuses = [child.wait() for child in children]
        if any(statuses):
            raise SystemExit(f"Single replay audit failed: {statuses}")


if __name__ == "__main__":
    main()

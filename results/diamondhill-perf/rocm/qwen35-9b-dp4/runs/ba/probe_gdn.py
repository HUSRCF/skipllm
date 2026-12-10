"""Evaluate the exact checkpointed Qwen3.5 recurrence on one gfx90a GCD."""

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
from torch.utils.checkpoint import checkpoint

from replay_gdn import checkpoint_contexts, reuse_counts


RUN = Path(__file__).resolve().parent


def worker(rank, length):
    assert torch.version.hip and torch.cuda.device_count() == 1
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    assert Path(module.__file__).is_relative_to(RUN / "fla-private")
    recurrence = module.chunk_gated_delta_rule
    torch.manual_seed(3417 + rank)
    qkv = [torch.randn((1, length, heads, 128), dtype=torch.bfloat16, device="cuda") * 0.25
           for heads in (16, 16, 32)]
    decay = -torch.rand((1, length, 32), dtype=torch.float32, device="cuda") * 0.1
    beta = torch.rand((1, length, 32), dtype=torch.bfloat16, device="cuda")
    upstream = torch.randn_like(qkv[-1])
    choices = {}

    def layer(q, k, v, g, b):
        q = q.repeat_interleave(2, dim=2)
        k = k.repeat_interleave(2, dim=2)
        y, _ = recurrence(q, k, v, g=g, beta=b, use_qk_l2norm_in_kernel=True)
        return y + y.tanh()

    def run(reuse, compare=False):
        args = [x.detach().requires_grad_() for x in (*qkv, decay, beta)]
        extra = dict(context_fn=checkpoint_contexts) if reuse else {}
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        y = checkpoint(layer, *args, use_reentrant=False, **extra)
        events[1].record()
        grads = torch.autograd.grad(y, args, upstream)
        events[2].record()
        torch.cuda.synchronize()
        if compare:
            values = (y.detach(), *grads)
            assert all(torch.isfinite(value).all() for value in values)
            return values
        return dict(forward_ms=events[0].elapsed_time(events[1]),
                    backward_ms=events[1].elapsed_time(events[2]),
                    total_ms=events[0].elapsed_time(events[2]),
                    additional_peak_bytes=torch.cuda.max_memory_allocated() - before)

    expected = run(False, compare=True)
    actual = run(True, compare=True)
    assert len(expected) == len(actual) == 6
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    del expected, actual
    for flag in (False, True, True, False):
        run(flag)
    for flag in [False, True] * 7 + [True, False] * 7:
        choices.setdefault(flag, []).append(run(flag))
    assert reuse_counts == {length: 17}, reuse_counts
    timings = {
        name: {key: median(item[key] for item in choices[flag]) for key in choices[flag][0]}
        for flag, name in ((False, "stock"), (True, "reuse"))
    }
    report = dict(rank=rank, length=length, cases=6, bitwise_equal=True,
                  reuse_calls=reuse_counts[length], timings=timings,
                  samples=dict(stock=choices[False], reuse=choices[True]))
    (RUN / f"gdn-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(timings), flush=True)


def main():
    if len(sys.argv) > 1:
        worker(*map(int, sys.argv[1:]))
        return
    lease = importlib.import_module("run-diamondhill").lease_group
    ranks = (0, 1, 2, 3)
    with lease(ranks), ExitStack() as files:
        children = []
        for rank, length in enumerate((4096, 1318, 4096, 1318)):
            environment = {key: value for key, value in os.environ.items()
                           if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            environment["ROCR_VISIBLE_DEVICES"] = str(rank)
            output = files.enter_context((RUN / f"gdn-{rank}.log").open("w"))
            arguments = [sys.executable, "-u", __file__, str(rank), str(length)]
            children.append(subprocess.Popen(arguments, env=environment, stdout=output,
                                             stderr=subprocess.STDOUT))
        codes = [proc.wait() for proc in children]
    if any(codes):
        raise SystemExit(f"DeltaNet preflight failed: {codes}")


if __name__ == "__main__":
    main()

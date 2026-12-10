"""Check partial replay chunks and compare exact CPU gradients."""

from contextlib import nullcontext
import json
from unittest.mock import patch

import torch
from torch import nn

import qwen_native_skip_sft as sft


class Student(nn.Module):
    def __init__(self, cap):
        super().__init__()
        self.is_dynamic = False
        self.retain_replay_vocab_rows = cap
        self.embed = nn.Parameter(torch.linspace(-1, 1, 30).reshape(6, 5))
        self.output_weight = nn.Parameter(torch.linspace(-1, 1, 45).reshape(9, 5))

    def forward(self, inputs, **kwargs):
        return self.embed[inputs], None, None, None


def run(cap, *, math_batch=False):
    student = Student(cap)
    labels = torch.tensor([[0, 2, 4, -100, 1, 8]])
    inputs = torch.arange(6)[None, :]
    prompt = labels.eq(-100)
    original = sft.checkpoint
    kept = []

    def inspect(function, *args, **kwargs):
        if function is sft.ce_from_projection:
            kept.append(args[0].size(0))
        return original(function, *args, **kwargs)

    with patch.object(sft, "checkpoint", inspect), patch.object(torch, "autocast", return_value=nullcontext()):
        loss, _, _ = sft.forward_loss_native_skip(
            student, student, inputs, labels, prompt, inter_weight=0, deep_weight=1,
            short_weight=0, route_deep_rate=0.3, use_router_for_interleave=False, chunk=2,
            training=True, is_math_batch=math_batch, world=1, device=torch.device("cpu"),
        )
    loss.backward()
    return kept, [loss.detach(), *(p.grad for p in student.parameters())]


def main():
    baseline, expected = run(0)
    assert not baseline
    verified = []
    for cap, math_batch, chunks in [(1, False, []), (3, False, [2]), (4, False, [2, 2]),
                                    (5, False, [2, 2, 1]), (5, True, [])]:
        result, actual = run(cap, math_batch=math_batch)
        assert result == chunks
        assert all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))
        verified.append(dict(cap=cap, math_batch=math_batch, retained_chunks=result, exact_cpu_gradients=True))
    print(json.dumps(verified, indent=2))


if __name__ == "__main__":
    main()

"""Verify which Writer layers recompute and compare exact CPU gradients."""

import json

import torch
from torch import nn

from qwen_native_skip import NativeSkipLM


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([0.7, 0.5]))
        self.calls = 0

    def forward(self, hidden, *args, **kwargs):
        self.calls += 1
        return hidden.tanh() * self.scale


def run(length, retained):
    model = NativeSkipLM.__new__(NativeSkipLM)
    nn.Module.__init__(model)
    model.long_seq_ckpt_threshold = 4
    model.writer = nn.ModuleList([Layer() for _ in range(4)])
    hidden = torch.linspace(-1, 1, length * 2).reshape(1, length, 2).requires_grad_()
    pos = torch.arange(length)[None, :]
    result = model.writer_blocks(hidden, (), pos, retain_writer_layers=retained)
    result.square().sum().backward()
    return [layer.calls for layer in model.writer], [result.detach(), hidden.grad, *(p.grad for p in model.parameters())]


def main():
    rows = []
    for length in (4, 8):
        _, expected = run(length, 0)
        for retained in (0, 2, 4):
            calls, actual = run(length, retained)
            assert all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))
            assert calls == ([1] * 4 if length <= 4 else [2] * (4 - retained) + [1] * retained)
            rows.append(dict(length=length, retained=retained, calls=calls, exact_cpu_gradients=True))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

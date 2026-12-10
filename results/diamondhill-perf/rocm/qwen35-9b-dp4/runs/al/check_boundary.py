"""Exercise the checkpoint boundary and compare exact CPU gradients."""

import json
from unittest.mock import patch

import torch
from torch import nn

import qwen_native_skip as skip


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([0.7, 0.5]))

    def forward(self, hidden, *args, **kwargs):
        return hidden.tanh() * self.scale


def run(mask, *, threshold=None, by_width=False, full=False):
    model = skip.NativeSkipLM.__new__(skip.NativeSkipLM)
    nn.Module.__init__(model)
    model.middle = nn.ModuleList([Layer(), Layer()])
    model.seam_only = False
    model.long_seq_ckpt_threshold = 4
    model.checkpoint_interleaved_by_width = by_width
    model.checkpoint_interleaved_threshold = threshold
    model.checkpoint_middle = False
    model.checkpoint_middle_threshold = float("inf")
    model.checkpoint_interleaved_middle = True
    hidden = torch.linspace(-1, 1, 32).reshape(2, 8, 2).requires_grad_()
    positions = torch.arange(8).repeat(2, 1)
    rotary = (hidden.detach().new_ones((2, 8, 2)), hidden.detach().new_zeros((2, 8, 2)))
    actual = skip.run_layer_range
    with patch.object(skip, "run_layer_range", wraps=actual) as layer_range:
        result = (model.full_middle_features(hidden, rotary, positions) if full else
                  model.run_rectangular_middle(hidden, rotary, positions, mask))
        checkpointed = layer_range.call_args.kwargs["grad_ckpt"]
    result.square().sum().backward()
    tensors = [result.detach(), hidden.grad, *(p.grad for p in model.parameters())]
    return checkpointed, tensors


def main():
    cases = []
    for width in (4, 5, 6):
        mask = torch.arange(8)[None, :] < torch.tensor([[width], [3]])
        baseline, expected = run(mask)
        candidate, actual = run(mask, threshold=5)
        legacy, legacy_tensors = run(mask, by_width=True)
        assert baseline and candidate == (width > 5) and legacy == (width > 4)
        assert all(torch.equal(x, y) and torch.equal(x, z)
                   for x, y, z in zip(expected, actual, legacy_tensors, strict=True))
        full_base, full_tensors = run(mask, full=True)
        full_variant, full_variant_tensors = run(mask, threshold=5, full=True)
        assert full_base and full_variant
        assert all(torch.equal(x, y) for x, y in zip(full_tensors, full_variant_tensors, strict=True))
        cases.append(dict(width=width, checkpointed=candidate, exact_cpu_gradients=True))
    print(json.dumps(dict(cases=cases, full_middle_unchanged=True), indent=2))


if __name__ == "__main__":
    main()

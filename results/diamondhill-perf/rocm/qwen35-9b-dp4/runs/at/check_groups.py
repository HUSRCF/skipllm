"""Check grouped checkpoint outputs, gradients, and RNG restoration on CPU."""

import copy
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from grouped_checkpoint import run_checkpoint_groups


class TestLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 16)
        self.down = nn.Linear(16, 8)
        self.dropout = nn.Dropout(0.2)

    def forward(self, h, position_embeddings, attention_mask=None, position_ids=None, past_key_values=None):
        assert attention_mask is past_key_values is None
        hidden = nn.functional.silu(self.up(h + position_embeddings[0]))
        return h + self.down(self.dropout(hidden)) * (1 + position_ids[..., None] / 8)


def profile(initial, inputs, rotary, ids, size):
    torch.manual_seed(997)
    train = copy.deepcopy(initial)
    hidden = inputs.detach().clone().requires_grad_()
    saved_shapes = []

    def pack(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        if size == 1:
            output = hidden
            for layer in train:
                output = checkpoint(layer, output, rotary, None, ids, None, use_reentrant=False)
        else:
            output = run_checkpoint_groups(train, hidden, rotary, ids, size)
        saved_boundaries = sum(shape == tuple(hidden.shape) for shape in saved_shapes)
        output.square().mean().backward()
    digest = torch.get_rng_state()
    gradients = tuple(parameter.grad for parameter in train.parameters())
    return (output, hidden.grad, digest, *gradients), saved_boundaries


def main():
    torch.manual_seed(237)
    torch.set_num_threads(1)
    layers = nn.ModuleList(TestLayer() for _ in range(5))
    hidden = torch.randn(2, 7, 8)
    rotary = (torch.randn(1, 7, 8), torch.randn(1, 7, 8))
    ids = torch.arange(hidden.size(1))[None]
    expected, reference_boundaries = profile(layers, hidden, rotary, ids, 1)
    results = {"reference_boundaries": reference_boundaries, "candidates": {}}
    for size in (2, 3, 4):
        actual, boundaries = profile(layers, hidden, rotary, ids, size)
        assert all(torch.equal(before, after) for before, after in zip(expected, actual, strict=True))
        assert boundaries == (len(layers) + size - 1) // size
        results["candidates"][size] = dict(saved_boundaries=boundaries, bitwise_equal=True, tensors=len(actual))
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

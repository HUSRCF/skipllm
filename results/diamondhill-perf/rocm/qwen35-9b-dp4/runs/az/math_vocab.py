"""Experiment with ordered BF16 math output-head gradient accumulation."""

import json
from pathlib import Path

from ordered_projection import OrderedProjection
from qwen_replay_vocab import _accumulate_weight_gradient
from vocab_accumulate import fused

import torch


TILE = (128, 256, 32, 8, 32, 1, True)


def math_vocabulary_projector(weight, fast_sizes, counts):
    def accumulate(upstream, hidden, destination):
        rows = hidden.size(0)
        if rows not in fast_sizes:
            destination.add_(upstream.T @ hidden)
            return
        counts[rows] = counts.get(rows, 0) + 1
        if rows == 128:
            _accumulate_weight_gradient(upstream, hidden, destination)
        else:
            fused(upstream, hidden, destination, TILE)

    gradient = OrderedProjection(accumulate)
    proxy = gradient.attach(weight)

    def project(hidden):
        return gradient.project(hidden.to(torch.bfloat16).contiguous(), proxy)

    return project


def verified_sizes():
    return frozenset(json.loads(Path(__file__).with_name("fast-sizes.json").read_text()))

"""Fold ordered projection gradients into a single leaf update."""

import torch
from torch.nn.functional import linear


class OrderedProjection:
    def __init__(self, accumulate):
        self.accumulate = accumulate
        self.weight_gradient = None
        self.parts = 0

    def attach(self, weight):
        return _HeadGradient.apply(weight, self)

    def project(self, hidden, proxy):
        return _HeadChunk.apply(hidden, proxy, self)


class _HeadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, batch):
        ctx.set_materialize_grads(False)
        ctx.batch = batch
        return weight.view_as(weight)

    @staticmethod
    def backward(ctx, unused):
        batch = ctx.batch
        if unused is not None or batch.weight_gradient is None:
            raise RuntimeError("Expected a completed ordered vocabulary gradient")
        gradient, batch.weight_gradient = batch.weight_gradient, None
        return gradient, None


class _HeadChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, batch):
        ctx.save_for_backward(hidden, weight)
        ctx.batch = batch
        return linear(hidden, weight)

    @staticmethod
    def backward(ctx, logits_gradient):
        hidden, weight = ctx.saved_tensors
        upstream = logits_gradient.contiguous()
        batch = ctx.batch
        if batch.weight_gradient is None:
            batch.weight_gradient = upstream.T @ hidden
        else:
            batch.accumulate(upstream, hidden, batch.weight_gradient)
        batch.parts += 1
        return upstream @ weight, None, None

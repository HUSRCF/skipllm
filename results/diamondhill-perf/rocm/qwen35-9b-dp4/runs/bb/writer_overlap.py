"""Accumulate one Writer projection per no_sync backward on a bounded stream."""

from contextlib import contextmanager
from functools import partial
import hashlib
import json

import torch
from torch.nn import functional as F
from ffn_deferred_weight_probe import WeightGradientQueue


class WriterGradientQueue(WeightGradientQueue):
    def launch(self, slot, hidden, incoming, destination, first):
        with torch.cuda.stream(self.stream):
            destination.record_stream(self.stream)
            super().launch(slot, hidden, incoming, destination, first)


class WriterOverlap:
    def __init__(self, model, depth):
        self.queue = WriterGradientQueue(next(model.parameters()).device, depth, input_before_wait=True,
                                         reuse_partial=True)
        self.enabled = False
        self.seen = set()
        self.completed_graphs = 0
        self.copy_gradient = set()
        self.selected = []
        for layer in model.writer:
            for projection in (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj):
                if projection.bias is not None or projection.weight.dtype != torch.bfloat16:
                    raise ValueError("Writer overlap expects bias-free BF16 projections")
                self.selected.append(projection.weight)
                if projection is layer.mlp.down_proj:
                    self.copy_gradient.add(projection.weight)
                projection.forward = partial(self.project, projection, projection.forward)
        if len(set(self.selected)) != len(self.selected):
            raise ValueError("Each selected weight must be used once in the Writer")

    def project(self, projection, original, hidden):
        if not self.enabled:
            return original(hidden)
        if hidden.dtype != torch.bfloat16:
            raise ValueError("Writer overlap expects BF16 projection inputs")
        return DeferredWeight.apply(hidden, projection.weight, self)

    @contextmanager
    def unsynchronized(self):
        if self.enabled or self.seen:
            raise RuntimeError("Writer overlap cannot nest backward graphs")
        self.enabled = True
        try:
            yield
            if self.seen != set(self.selected):
                raise RuntimeError(f"Expected {len(self.selected)} Writer projections, saw {len(self.seen)}")
            self.completed_graphs += 1
        finally:
            self.seen.clear()
            self.enabled = False

    def backward(self, hidden, weight, incoming):
        if not self.enabled or weight in self.seen:
            raise RuntimeError("The Writer weight has already been updated in this backward graph")
        self.seen.add(weight)
        destination = weight.grad
        if destination is None or destination.dtype != weight.dtype or not destination.is_contiguous():
            raise RuntimeError("An existing contiguous BF16 DDP gradient bucket view is required")
        source = hidden.reshape(-1, hidden.size(-1))
        gradient = incoming.reshape(-1, incoming.size(-1))
        if weight in self.copy_gradient:
            # A later residual edge may overwrite this cotangent in place.
            gradient = gradient.clone()
        input_gradient = self.queue.backward(source, weight, gradient, destination, False)
        return input_gradient.view_as(hidden)


class DeferredWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, overlap):
        ctx.save_for_backward(hidden, weight)
        # Non-reentrant checkpointing can unpack a detached weight alias.
        ctx.parameter = weight
        ctx.overlap = overlap
        return F.linear(hidden, weight)

    @staticmethod
    def backward(ctx, incoming):
        hidden, weight = ctx.saved_tensors
        if weight.data_ptr() != ctx.parameter.data_ptr():
            raise RuntimeError("Writer recomputation changed the weight storage")
        return ctx.overlap.backward(hidden, ctx.parameter, incoming), None, None


def writer_gradient_sha256(model):
    """Digest the synchronized Writer FFN gradients before clipping."""
    digest = hashlib.sha256()
    count = 0
    byte_count = 0
    for name, parameter in model.writer.named_parameters():
        if ".mlp." not in name:
            continue
        gradient = parameter.grad
        if gradient is None or gradient.dtype != torch.bfloat16:
            raise RuntimeError(f"Missing BF16 gradient for {name}")
        digest.update(json.dumps([name, list(gradient.shape), str(gradient.dtype)]).encode())
        for piece in gradient.detach().view(torch.uint8).flatten().split(16 * 1024**2):
            digest.update(piece.cpu().numpy())
            byte_count += piece.numel()
        count += 1
    return dict(sha256=digest.hexdigest(), tensors=count, gradient_bytes=byte_count)

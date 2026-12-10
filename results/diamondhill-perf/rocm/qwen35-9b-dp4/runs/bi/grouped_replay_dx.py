"""Publish paired replay dX once the three loss paths have supplied their gradients."""

import torch
from torch.nn.functional import linear

from qwen_replay_vocab import _ChunkGradients, _PublishGradient


def pair_dx(first, second, weight):
    packed = torch.stack((first, second))
    return torch.bmm(packed, weight.expand(2, -1, -1))


class _ActivationGradients:
    def __init__(self, features, counters):
        self.shapes = [feature.shape for feature in features]
        self.outputs = [None] * len(features)
        self.intervals = [[] for _ in features]
        self.pending = None
        self.counters = counters

    def write(self, path, offset, output):
        if self.outputs[path] is None:
            self.outputs[path] = output.new_empty(self.shapes[path])
        self.outputs[path].narrow(0, offset, output.size(0)).copy_(output)
        self.intervals[path].append((offset, output.size(0)))

    def add(self, upstream, weight, path, offset):
        if self.pending is None:
            self.pending = upstream, weight, path, offset
            return
        left, previous_weight, previous_path, previous_offset = self.pending
        self.pending = None
        if previous_weight.data_ptr() != weight.data_ptr():
            raise RuntimeError("Input-gradient pairs must share the vocabulary weight")
        first, second = pair_dx(left, upstream, weight).unbind()
        self.write(previous_path, previous_offset, first)
        self.write(path, offset, second)
        self.counters["pairs"] += 1

    def finish(self, path):
        if self.pending is not None and self.pending[2] == path:
            upstream, weight, _, offset = self.pending
            self.write(path, offset, upstream @ weight)
            self.pending = None
            self.counters["tails"] += 1
        covered = 0
        for offset, rows in sorted(self.intervals[path]):
            if offset != covered:
                raise RuntimeError("Replay input gradients must cover each feature row exactly once")
            covered += rows
        if covered != self.shapes[path][0]:
            raise RuntimeError("Incomplete replay input gradient")
        output, self.outputs[path] = self.outputs[path], None
        return output


class _PublishFeatures(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, path, grad):
        ctx.set_materialize_grads(False)
        ctx.path = path
        ctx.grad = grad
        return features.view_as(features)

    @staticmethod
    def backward(ctx, incoming):
        if incoming is not None:
            raise RuntimeError("Expected only paired replay input gradients")
        return ctx.grad.finish(ctx.path), None, None


class _ProjectGroupedChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, path, offset, rows, activation_grad, weight_grad):
        hidden = features.narrow(0, offset, rows)
        ctx.save_for_backward(hidden, weight)
        ctx.path = path
        ctx.offset = offset
        ctx.activation_grad = activation_grad
        ctx.weight_grad = weight_grad
        return linear(hidden, weight)

    @staticmethod
    def backward(ctx, gradient):
        hidden, weight = ctx.saved_tensors
        upstream = gradient.contiguous()
        ctx.weight_grad.add(upstream, hidden)
        ctx.activation_grad.add(upstream, weight, ctx.path, ctx.offset)
        return None, None, None, None, None, None, None


def grouped_vocabulary_projector(weight, features, counters):
    features = tuple(value.to(torch.bfloat16).contiguous() for value in features)
    activation_grad = _ActivationGradients(features, counters)
    weight_grad = _ChunkGradients(paired=True)
    feature_proxies = tuple(_PublishFeatures.apply(value, path, activation_grad)
                            for path, value in enumerate(features))
    weight_proxy = _PublishGradient.apply(weight, weight_grad)

    def project(path, offset, rows):
        return _ProjectGroupedChunk.apply(
            feature_proxies[path], weight_proxy, path, offset, rows, activation_grad, weight_grad,
        )

    return project

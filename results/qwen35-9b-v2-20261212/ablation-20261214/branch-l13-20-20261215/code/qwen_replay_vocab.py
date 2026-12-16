"""Ordered BF16 output-head gradients for Qwen3.5-9B replay on gfx90a."""

import torch
from torch.nn.functional import linear
import triton
import triton.language as tl


VOCABULARY = 248_320
WIDTH = 4096


@triton.jit
def _chunk_dot(dy, hidden, row, col, vocabulary: tl.constexpr, width: tl.constexpr,
               rows: tl.constexpr, cols: tl.constexpr):
    k = tl.arange(0, 32)
    result = tl.full((rows, cols), 0, tl.float32)
    for start in range(4):
        step = start * 32 + k
        left = tl.load(dy + step[None, :] * vocabulary + row[:, None])
        right = tl.load(hidden + step[:, None] * width + col[None, :])
        result = tl.dot(left, right, result)
    return result


@triton.jit
def _accumulate_chunk(dy, hidden, destination, vocabulary: tl.constexpr, width: tl.constexpr):
    row = tl.program_id(1) * 128 + tl.arange(0, 128)
    col = tl.program_id(0) * 256 + tl.arange(0, 256)
    partial = _chunk_dot(dy, hidden, row, col, vocabulary, width, 128, 256)
    offset = row[:, None] * width + col[None, :]
    existing = tl.load(destination + offset).to(tl.float32)
    # Preserve the two BF16 roundings of the original GEMM followed by add_.
    tl.store(destination + offset, existing + partial.to(tl.bfloat16).to(tl.float32))


@triton.jit
def _accumulate_pair(dy0, hidden0, dy1, hidden1, destination, vocabulary: tl.constexpr, width: tl.constexpr):
    row = tl.program_id(1) * 128 + tl.arange(0, 128)
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    # Schedule the second GEMM early while retaining the original addition order.
    second = _chunk_dot(dy1, hidden1, row, col, vocabulary, width, 128, 128).to(tl.bfloat16).to(tl.float32)
    first = _chunk_dot(dy0, hidden0, row, col, vocabulary, width, 128, 128).to(tl.bfloat16).to(tl.float32)
    offset = row[:, None] * width + col[None, :]
    existing = tl.load(destination + offset).to(tl.float32)
    updated = (existing + first).to(tl.bfloat16).to(tl.float32)
    tl.store(destination + offset, updated + second)


def _accumulate_weight_gradient(dy, hidden, destination):
    _accumulate_chunk[(WIDTH // 256, VOCABULARY // 128)](
        dy, hidden, destination, VOCABULARY, WIDTH,
        num_warps=8, num_stages=1, matrix_instr_nonkdim=32, waves_per_eu=1,
    )


def _accumulate_weight_pair(dy0, hidden0, dy1, hidden1, destination):
    _accumulate_pair[(WIDTH // 128, VOCABULARY // 128)](
        dy0, hidden0, dy1, hidden1, destination, VOCABULARY, WIDTH,
        num_warps=8, num_stages=1, matrix_instr_nonkdim=32, waves_per_eu=1,
    )


class _ChunkGradients:
    def __init__(self, paired):
        self.gradient = None
        self.paired = paired
        self.pending = None

    def add(self, upstream, hidden):
        if self.gradient is None:
            self.gradient = upstream.T @ hidden
        elif not self.paired:
            _accumulate_weight_gradient(upstream, hidden, self.gradient)
        elif self.pending is None:
            self.pending = (upstream, hidden)
        else:
            _accumulate_weight_pair(*self.pending, upstream, hidden, self.gradient)
            self.pending = None

    def finish(self):
        if self.pending is not None:
            _accumulate_weight_gradient(*self.pending, self.gradient)
            self.pending = None
        gradient, self.gradient = self.gradient, None
        return gradient


def replay_vocabulary_projector(weight, *, paired=False):
    """Combine one microbatch's chunk gradients before the leaf's DDP hook."""
    gradients = _ChunkGradients(paired)
    proxy = _PublishGradient.apply(weight, gradients)

    def project(hidden):
        # Match the cast performed by the enclosing BF16 autocast on F.linear.
        return _ProjectChunk.apply(hidden.to(torch.bfloat16).contiguous(), proxy, gradients)

    return project


class _PublishGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, projection):
        ctx.set_materialize_grads(False)
        ctx.projection = projection
        return weight.view_as(weight)

    @staticmethod
    def backward(ctx, incoming):
        projection = ctx.projection
        if incoming is not None or projection.gradient is None:
            raise RuntimeError("Expected a completed replay vocabulary gradient")
        return projection.finish(), None


class _ProjectChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, projection):
        ctx.save_for_backward(hidden, weight)
        ctx.projection = projection
        return linear(hidden, weight)

    @staticmethod
    def backward(ctx, logits_gradient):
        hidden, weight = ctx.saved_tensors
        upstream = logits_gradient.contiguous()
        ctx.projection.add(upstream, hidden)
        return upstream @ weight, None, None


def _paired_input_gradient(first, second, weight):
    return torch.bmm(torch.stack((first, second)), weight.expand(2, -1, -1))


class _InputGradients:
    def __init__(self, features):
        self.shapes = [value.shape for value in features]
        self.outputs = [None] * len(features)
        self.intervals = [[] for _ in features]
        self.pending = None

    def write(self, path, offset, gradient):
        if self.outputs[path] is None:
            self.outputs[path] = gradient.new_empty(self.shapes[path])
        self.outputs[path].narrow(0, offset, gradient.size(0)).copy_(gradient)
        self.intervals[path].append((offset, gradient.size(0)))

    def add(self, upstream, weight, path, offset):
        if self.pending is None:
            self.pending = (upstream, weight, path, offset)
            return
        left, previous_weight, previous_path, previous_offset = self.pending
        self.pending = None
        if previous_weight.data_ptr() != weight.data_ptr():
            raise RuntimeError("Replay input-gradient pairs must share the vocabulary weight")
        first, second = _paired_input_gradient(left, upstream, weight).unbind()
        self.write(previous_path, previous_offset, first)
        self.write(path, offset, second)

    def finish(self, path):
        # Flush a lone chunk if its path is ready to return to the model.
        if self.pending is not None and self.pending[2] == path:
            upstream, weight, _, offset = self.pending
            self.write(path, offset, upstream @ weight)
            self.pending = None
        covered = 0
        for offset, rows in sorted(self.intervals[path]):
            if offset != covered:
                raise RuntimeError("Replay input gradients must cover each feature row exactly once")
            covered += rows
        if covered != self.shapes[path][0]:
            raise RuntimeError("Incomplete replay input gradient")
        gradient, self.outputs[path] = self.outputs[path], None
        return gradient


class _PublishInputGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, path, gradients):
        ctx.set_materialize_grads(False)
        ctx.path = path
        ctx.gradients = gradients
        return features.view_as(features)

    @staticmethod
    def backward(ctx, incoming):
        if incoming is not None:
            raise RuntimeError("Expected only paired replay input gradients")
        return ctx.gradients.finish(ctx.path), None, None


class _ProjectPairedInputChunk(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, weight, path, offset, rows, input_gradients, weight_gradients, projected):
        hidden = features.narrow(0, offset, rows)
        ctx.save_for_backward(hidden, weight)
        ctx.path = path
        ctx.offset = offset
        ctx.input_gradients = input_gradients
        ctx.weight_gradients = weight_gradients
        return linear(hidden, weight) if projected is None else projected

    @staticmethod
    def backward(ctx, logits_gradient):
        hidden, weight = ctx.saved_tensors
        upstream = logits_gradient.contiguous()
        ctx.weight_gradients.add(upstream, hidden)
        ctx.input_gradients.add(upstream, weight, ctx.path, ctx.offset)
        return None, None, None, None, None, None, None, None


@torch.no_grad()
def _paired_forward_logits(first, second, weight):
    return linear(torch.cat((first, second)), weight).split(first.size(0))


def paired_input_replay_vocabulary_projector(weight, features, *, paired_forward=False):
    """Batch input-gradient GEMMs and publish each path's full result to autograd."""
    features = tuple(value.to(torch.bfloat16).contiguous() for value in features)
    input_gradients = _InputGradients(features)
    weight_gradients = _ChunkGradients(paired=True)
    feature_proxies = tuple(_PublishInputGradient.apply(value, path, input_gradients)
                            for path, value in enumerate(features))
    weight_proxy = _PublishGradient.apply(weight, weight_gradients)
    pending = None

    def project(path, offset, rows):
        nonlocal pending
        projected = None
        if paired_forward:
            if pending is not None:
                expected, projected = pending
                if expected != (path, offset, rows):
                    raise RuntimeError("Unexpected replay vocabulary projection order")
                pending = None
            else:
                # The loss visits every path for a chunk before advancing its offset.
                following = (path + 1) % len(feature_proxies)
                following_offset = offset if following else offset + rows
                if following_offset + rows <= feature_proxies[following].size(0):
                    projected, next_logits = _paired_forward_logits(
                        feature_proxies[path].narrow(0, offset, rows),
                        feature_proxies[following].narrow(0, following_offset, rows),
                        weight_proxy,
                    )
                    pending = ((following, following_offset, rows), next_logits)
        return _ProjectPairedInputChunk.apply(
            feature_proxies[path], weight_proxy, path, offset, rows, input_gradients, weight_gradients, projected,
        )

    return project

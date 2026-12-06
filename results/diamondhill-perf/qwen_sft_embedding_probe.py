"""Measure the tied embedding pullback without a full-vocabulary zero tensor."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from native_reader_gpu_availability import check_timing_gpu


@triton.jit
def copy_with_positive_zero(source, output, elements: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    bits = tl.load(source + offsets, offsets < elements, 0)
    # The baseline adds a positive zero to every untouched BF16 entry.
    tl.store(output + offsets, tl.where(bits == -32768, 0, bits), offsets < elements)


def embedding_pullback(gradient, ids, rows, padding_idx):
    return torch.ops.aten.embedding_dense_backward(gradient, ids, rows, padding_idx, False)


def compact_ids(ids, padding_idx):
    tokens, inverse = ids.flatten().unique(sorted=True, return_inverse=True)
    compact_padding = int(torch.searchsorted(tokens, padding_idx)) if padding_idx >= 0 else -1
    if compact_padding >= 0 and (compact_padding == tokens.numel() or int(tokens[compact_padding]) != padding_idx):
        compact_padding = -1
    return tokens, inverse.view_as(ids), compact_padding


def sparse_combine(head, gradient, tokens, inverse, padding_idx):
    packed = embedding_pullback(gradient, inverse, tokens.numel(), padding_idx)
    output = torch.empty_like(head)
    block = 4096
    copy_with_positive_zero[(triton.cdiv(head.numel(), block),)](
        head.view(torch.int16), output.view(torch.int16), head.numel(), block, num_warps=4,
    )
    selected = head.index_select(0, tokens).add_(packed)
    return output.index_copy_(0, tokens, selected)


class DeferredEmbeddingPullback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids, pending, padding_idx):
        ctx.save_for_backward(ids)
        ctx.pending = pending
        return torch.nn.functional.embedding(ids, weight, padding_idx=padding_idx)

    @staticmethod
    def backward(ctx, upstream):
        ids, = ctx.saved_tensors
        if ctx.pending:
            raise RuntimeError("A second embedding pullback arrived before the tied-weight join")
        ctx.pending.append((ids, upstream))
        return None, None, None, None


@contextmanager
def sparse_embedding_scope(embedding):
    weight = embedding.weight
    if (weight.shape != (248320, 2560) or weight.dtype != torch.bfloat16 or embedding.max_norm is not None
            or embedding.scale_grad_by_freq or embedding.sparse):
        raise ValueError("Expected a standard BF16 Qwen3.5-4B embedding")
    padding_idx = embedding.padding_idx
    original = embedding.forward
    enabled = False
    pending = []
    counts = dict(embedding_forwards=0, embedding_joins=0)

    def select(value):
        nonlocal enabled
        if pending or counts["embedding_forwards"] != counts["embedding_joins"]:
            raise RuntimeError("Unconsumed tied embedding gradient from the preceding replay")
        enabled = value

    def forward(ids):
        if enabled and torch.is_grad_enabled():
            counts["embedding_forwards"] += 1
            return DeferredEmbeddingPullback.apply(weight, ids, pending, padding_idx)
        return original(ids)

    def join(head_gradient):
        if not enabled:
            return head_gradient
        if head_gradient is None or len(pending) != 1:
            raise RuntimeError("Expected the head gradient and one sparse embedding pullback")
        ids, upstream = pending.pop()
        compact = compact_ids(ids, -1 if padding_idx is None else padding_idx)
        counts["embedding_joins"] += 1
        return sparse_combine(head_gradient, upstream, *compact)

    handle = weight.register_hook(join)
    try:
        with patch.object(embedding, "forward", forward):
            yield select, counts
    finally:
        handle.remove()
    if pending or not counts["embedding_joins"] or counts["embedding_joins"] != counts["embedding_forwards"]:
        raise RuntimeError("The sparse embedding replay did not join every forward")


def time_ms(run, repeats=7):
    for _ in range(3):
        run()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        run()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return dict(median_ms=median(samples), samples_ms=samples)


def measure(kind, shape, vocabulary, width):
    torch.manual_seed(419)
    options = dict(device="cuda", dtype=torch.bfloat16)
    head = torch.randn((vocabulary, width), **options).mul_(2**-12)
    # Untouched zeros and negative zeros also have to match a dense add.
    head.view(torch.int16)[::313, 0].fill_(-32768)
    ids = torch.randint(1, vocabulary, shape, device="cuda")
    if kind == "repeated-with-padding":
        ids[:, ::3] = 717
        ids[:, 1::11] = 0
    padding = 0 if kind == "repeated-with-padding" else -1
    upstream = torch.randn((*shape, width), **options).mul_(2**-8)
    upstream[:, ::4].mul_(-1)
    compact = compact_ids(ids, padding)

    def baseline():
        return head + embedding_pullback(upstream, ids, vocabulary, padding)

    def packed():
        return sparse_combine(head, upstream, *compact)

    def online():
        return sparse_combine(head, upstream, *compact_ids(ids, padding))

    expected = baseline()
    actual = packed()
    different = int((expected.view(torch.int16) != actual.view(torch.int16)).count_nonzero())
    del expected, actual
    order = (baseline, packed, online, online, packed, baseline)
    return dict(case=kind, shape=shape, unique=int(compact[0].numel()), bit_mismatches=different,
                trials=[dict(mode=run.__name__, **time_ms(run)) for run in order])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one MI250 GCD")
    torch.set_num_threads(1)
    check_timing_gpu()
    vocabulary, width = 248320, 2560
    results = [measure(kind, shape, vocabulary, width) for shape in ((2, 192), (1, 1024))
               for kind in ("uniform-ids", "repeated-with-padding")]
    check_timing_gpu()
    args.out.write_text(json.dumps(dict(vocabulary=vocabulary, width=width, dtype="bf16",
                                        device=torch.cuda.get_device_name(), results=results),
                                   indent=2, allow_nan=False) + "\n")
    if any(row["bit_mismatches"] for row in results):
        raise RuntimeError("The sparse embedding pullback differs from the dense reference")


if __name__ == "__main__":
    main()

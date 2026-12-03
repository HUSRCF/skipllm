"""Benchmark tiled, full-vocabulary BF16-logit cross-entropy on gfx90a."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
import triton
from triton import language as tl

from gemm_probe import time_operator


@triton.jit
def tile_statistics(logits, maxima, sums, vocab: tl.constexpr, stride: tl.constexpr,
                    tiles: tl.constexpr, block: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    x = tl.load(logits + row * stride + cols, cols < vocab, -float("inf")).to(tl.float32)
    maximum = tl.max(x, 0)
    total = tl.sum(tl.exp(x - maximum), 0)
    tl.store(maxima + row * tiles + tile, maximum)
    tl.store(sums + row * tiles + tile, total)


@triton.jit
def merge_statistics(logits, labels, maxima, sums, norm, loss, rows: tl.constexpr,
                     stride: tl.constexpr, tiles: tl.constexpr, pad: tl.constexpr):
    row = tl.program_id(0)
    indices = tl.arange(0, pad)
    maximums = tl.load(maxima + row * tiles + indices, indices < tiles, -float("inf"))
    sums_for_tiles = tl.load(sums + row * tiles + indices, indices < tiles, 0.)
    maximum = tl.max(maximums, 0)
    total = tl.sum(sums_for_tiles * tl.exp(maximums - maximum), 0)
    label = tl.load(labels + row).to(tl.int32)
    logit = tl.load(logits + row * stride + label, label != -100, 0.).to(tl.float32)
    tl.store(norm + row, maximum)
    tl.store(norm + row + rows, tl.div_rn(1., total))
    tl.store(loss + row, tl.where(label == -100, 0., (maximum - logit) + tl.log(total)))


@triton.jit
def row_statistics(logits, labels, norm, loss, rows: tl.constexpr, vocab: tl.constexpr,
                   stride: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    x = tl.load(logits + row * stride + cols, cols < vocab, -float("inf")).to(tl.float32)
    maximum = tl.max(x, 0)
    total = tl.sum(tl.exp(x - maximum), 0)
    label = tl.load(labels + row).to(tl.int32)
    logit = tl.load(logits + row * stride + label, label != -100, 0.).to(tl.float32)
    tl.store(norm + row, maximum)
    tl.store(norm + row + rows, tl.div_rn(1., total))
    tl.store(loss + row, tl.where(label == -100, 0., (maximum - logit) + tl.log(total)))


@triton.jit
def logit_backward(logits, labels, norm, upstream, gradient, rows: tl.constexpr,
                   vocab: tl.constexpr, stride: tl.constexpr, upstream_stride: tl.constexpr,
                   block: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    idx = row * stride + cols
    x = tl.load(logits + idx, cols < vocab, -float("inf")).to(tl.float32)
    label = tl.load(labels + row).to(tl.int32)
    maximum = tl.load(norm + row)
    inverse = tl.load(norm + row + rows)
    scale = tl.load(upstream + row * upstream_stride)
    gradient_value = (tl.exp(x - maximum) * inverse - (cols == label).to(tl.float32)) * scale
    tl.store(gradient + idx, tl.where(label == -100, 0., gradient_value), cols < vocab)


@torch.library.custom_op("diamondhill::tiled_vocab_forward", mutates_args=(), device_types="cuda")
def forward_op(logits: torch.Tensor, labels: torch.Tensor,
               block: int, waves: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows, vocab = logits.shape
    norm = torch.empty((2, rows), dtype=torch.float32, device=logits.device)
    loss = torch.empty(rows, dtype=torch.float32, device=logits.device)
    if block >= vocab:
        row_statistics[(rows,)](logits, labels, norm, loss, rows, vocab,
                                logits.stride(0), block, num_warps=waves)
    else:
        tiles = triton.cdiv(vocab, block)
        temporary = torch.empty((2, rows, tiles), dtype=torch.float32, device=logits.device)
        tile_statistics[(tiles, rows)](logits, temporary[0], temporary[1], vocab, logits.stride(0), tiles,
                                       block, num_warps=waves)
        merge_statistics[(rows,)](logits, labels, temporary[0], temporary[1], norm, loss, rows,
                                  logits.stride(0), tiles, triton.next_power_of_2(tiles), num_warps=1)
    return loss, norm


@forward_op.register_fake
def fake_forward(logits, labels, block, waves):
    rows = logits.size(0)
    return logits.new_empty(rows, dtype=torch.float32), logits.new_empty((2, rows), dtype=torch.float32)


@torch.library.custom_op("diamondhill::tiled_vocab_backward", mutates_args=(), device_types="cuda")
def backward_op(logits: torch.Tensor, labels: torch.Tensor, norm: torch.Tensor, upstream: torch.Tensor,
                block: int, waves: int) -> torch.Tensor:
    rows, vocab = logits.shape
    gradient = torch.empty_strided(logits.shape, logits.stride(), device=logits.device, dtype=logits.dtype)
    logit_backward[(triton.cdiv(vocab, block), rows)](logits, labels, norm, upstream, gradient, rows,
                                                    vocab, logits.stride(0), upstream.stride(0), block,
                                                    num_warps=waves, enable_fp_fusion=False)
    return gradient


@backward_op.register_fake
def fake_backward(logits, labels, norm, upstream, block, waves):
    return torch.empty_strided(logits.shape, logits.stride(), device=logits.device, dtype=logits.dtype)


class TiledCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, block, waves, backward_block, backward_waves):
        loss, norm = forward_op(logits, labels, block, waves)
        ctx.save_for_backward(logits, labels, norm)
        ctx.config = backward_block, backward_waves
        return loss

    @staticmethod
    def backward(ctx, upstream):
        logits, labels, norm = ctx.saved_tensors
        return backward_op(logits, labels, norm, upstream, *ctx.config), None, None, None, None, None


def reference(logits, labels):
    return F.cross_entropy(logits.float(), labels, reduction="none")


def probe(rows, whole_row):
    logits = torch.empty_strided((rows, 50257), (50304, 1), device="cuda", dtype=torch.bfloat16)
    logits.normal_(std=2.0).requires_grad_(True)
    labels = torch.randint(0, logits.shape[1], (rows,), device=logits.device)
    labels[::211] = -100
    upstream = torch.randn(rows, device=logits.device, dtype=torch.float32)
    compiled = torch.compile(reference, fullgraph=True, dynamic=False)

    def both(function):
        loss = function(logits, labels)
        return loss, torch.autograd.grad(loss, logits, upstream)[0]

    baseline_loss, baseline_gradient = both(compiled)
    baseline_us = time_operator(lambda: both(compiled))
    reports = []
    tiled = tuple((block, waves, block, waves) for block, waves in
                  ((2048, 4), (4096, 4), (8192, 4), (8192, 8), (16384, 8), (32768, 16)))
    persistent = ((65536, 8, 2048, 4), (65536, 16, 2048, 4), (65536, 16, 4096, 4),
                  (65536, 16, 4096, 8), (65536, 16, 16384, 8), (65536, 16, 65536, 16))
    for block, waves, backward_block, backward_waves in (persistent if whole_row else tiled):
        def candidate(x, y):
            return TiledCE.apply(x, y, block, waves, backward_block, backward_waves)

        try:
            loss, gradient = both(candidate)
        except triton.OutOfResources:
            reports.append(dict(block=block, waves=waves, backward_block=backward_block,
                                backward_waves=backward_waves, us=None))
            continue
        sample = slice(None, None, max(1, rows // 73))
        difference = (baseline_gradient[sample].float() - gradient[sample].float()).norm()
        rel_l2 = float(difference / baseline_gradient[sample].float().norm())
        loss_error = float((loss.detach() - baseline_loss.detach()).abs().max())
        if not loss_error < 1e-4 or not rel_l2 < .005 or torch.count_nonzero(gradient[::211]) != 0:
            raise ValueError(f"Cross-entropy differs from compiled reference: loss {loss_error}, grad {rel_l2}")
        reports.append(dict(block=block, waves=waves, backward_block=backward_block,
                            backward_waves=backward_waves, us=time_operator(lambda: both(candidate)),
                            loss_max_abs=loss_error, sample_gradient_relative_l2=rel_l2))
    return dict(rows=rows, baseline_us=baseline_us, candidates=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(16384, 8192))
    parser.add_argument("--whole-row", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    reports = []
    for rows in args.rows:
        item = probe(rows, args.whole_row)
        reports.append(item)
        print(json.dumps(item, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Measure loss and pre-scaled gradients together for a streamed vocabulary slab."""

import argparse
import json
from pathlib import Path

import torch
import triton
from torch._inductor.runtime import triton_helpers
from torch.nn import functional as F
from triton import language as tl
from triton.language.extra import libdevice

from gemm_probe import time_operator


@triton.jit
def row_loss_gradient(logits, labels, scale, loss, gradient, vocab: tl.constexpr,
                      stride: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    valid = col < vocab
    addresses = row * stride + col
    values = tl.load(logits + addresses, valid, -float("inf")).to(tl.float32)
    maximum = tl.max(values, 0)
    centered = values - maximum
    log_sum = tl.log(tl.sum(tl.exp(centered), 0))
    label = tl.load(labels + row)
    target = tl.load(logits + row * stride + label, label != -100, 0).to(tl.float32)
    tl.store(loss + row, tl.where(label == -100, 0., -((target - maximum) - log_sum)))
    coefficient = tl.where(label == -100, 0., tl.load(scale))
    probability = libdevice.exp(centered - log_sum)
    derivative = tl.fma(probability, coefficient, tl.where(col == label, -coefficient, 0.))
    tl.store(gradient + addresses, derivative, valid)


@triton.jit
def online_statistics(logits, labels, loss, stats, rows: tl.constexpr,
                      vocab: tl.constexpr, stride: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    base = tl.arange(0, block)
    maxima = tl.full((block,), -float("inf"), tl.float32)
    sums = tl.full((block,), 0., tl.float32)
    for offset in tl.range(0, vocab, block, num_stages=2):
        cols = offset + base
        valid = cols < vocab
        values = tl.load(logits + row * stride + cols, valid, 0, eviction_policy="evict_last")
        candidate_max, candidate_sum = triton_helpers.online_softmax_combine(
            maxima, sums, values.to(tl.float32), False)
        maxima = tl.where(valid, candidate_max, maxima)
        sums = tl.where(valid, candidate_sum, sums)
    maximum, total = triton_helpers.online_softmax_reduce(maxima, sums, 0, False)
    log_sum = tl.log(total)
    label = tl.load(labels + row)
    target = tl.load(logits + row * stride + label, label != -100, 0).to(tl.float32)
    tl.store(stats + row, maximum)
    tl.store(stats + row + rows, log_sum)
    tl.store(loss + row, tl.where(label == -100, 0., -((target - maximum) - log_sum)))


@triton.jit
def emit_gradient(logits, labels, scale, stats, gradient, rows: tl.constexpr,
                  vocab: tl.constexpr, stride: tl.constexpr, block: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    index = row * stride + cols
    valid = cols < vocab
    values = tl.load(logits + index, valid, -float("inf")).to(tl.float32)
    maximum = tl.load(stats + row)
    log_sum = tl.load(stats + row + rows)
    label = tl.load(labels + row)
    coefficient = tl.where(label == -100, 0., tl.load(scale))
    probability = libdevice.exp((values - maximum) - log_sum)
    derivative = tl.fma(probability, coefficient, tl.where(cols == label, -coefficient, 0.))
    tl.store(gradient + index, derivative, valid)


def cross_entropy(logits, labels):
    return F.cross_entropy(logits.float(), labels, reduction="none")


def evaluate(rows):
    vocab, stride = 50257, 50304
    logits = torch.empty_strided((rows, vocab), (stride, 1), device="cuda", dtype=torch.bfloat16)
    logits.normal_(std=2.0).requires_grad_(True)
    labels = torch.randint(vocab, (rows,), device=logits.device)
    labels[::211] = -100
    scale = logits.new_tensor(.25 / rows, dtype=torch.float32)
    compiled = torch.compile(cross_entropy, fullgraph=True, dynamic=False)
    grad_outputs = scale.expand_as(labels)

    def original():
        nll = compiled(logits, labels)
        return nll, torch.autograd.grad(nll, logits, grad_outputs)[0]

    ref_loss, ref_grad = original()
    reference_us = time_operator(original)
    nll = torch.empty_like(ref_loss)
    gradient = torch.empty_strided(logits.shape, logits.stride(), dtype=logits.dtype, device=logits.device)
    stats = logits.new_empty(2 * rows, dtype=torch.float32)
    sample = slice(None, None, max(1, rows // 96))
    reports = []

    def assess(name, operation):
        try:
            operation()
            loss_max = (ref_loss - nll).abs().max().item()
            grad_diff = ref_grad[sample].float() - gradient[sample].float()
            rel_l2 = (grad_diff.norm() / ref_grad[sample].float().norm()).item()
            if not loss_max < 1e-4 or not rel_l2 < .005 or gradient[::211].count_nonzero().item():
                raise ValueError(f"{name} loss or gradient mismatch: {loss_max}, {rel_l2}")
            result = dict(config=name, us=time_operator(operation), loss_max_abs=loss_max,
                          sample_gradient_relative_l2=rel_l2,
                          equal_loss=torch.equal(ref_loss, nll),
                          equal_gradient_sample=torch.equal(ref_grad[sample], gradient[sample]))
        except triton.OutOfResources as error:
            result = dict(config=name, resource_error=str(error))
        reports.append(result)
        print(json.dumps(dict(rows=rows, reference_us=reference_us, **result)), flush=True)

    for waves in (8, 16):
        def whole_row():
            row_loss_gradient[(rows,)](logits.detach(), labels, scale, nll, gradient, vocab,
                                       stride, triton.next_power_of_2(vocab), num_warps=waves)

        assess(f"one_read_w{waves}", whole_row)

    for stat_block, stat_waves in ((1024, 8), (2048, 8), (4096, 8), (8192, 8)):
        for grad_block, grad_waves in ((1024, 4), (4096, 4), (8192, 8)):
            def online():
                online_statistics[(rows,)](logits.detach(), labels, nll, stats, rows, vocab,
                                           stride, stat_block, num_warps=stat_waves)
                emit_gradient[(triton.cdiv(vocab, grad_block), rows)](
                    logits.detach(), labels, scale, stats, gradient, rows, vocab, stride,
                    grad_block, num_warps=grad_waves)

            assess(f"online_s{stat_block}_g{grad_block}", online)
    return dict(rows=rows, reference_us=reference_us, candidates=reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(8192, 16384))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for rows in args.rows:
        records.append(evaluate(rows))
        args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

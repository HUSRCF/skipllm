"""Measure ordered BF16 vocabulary weight-gradient accumulation on gfx90a."""

from pathlib import Path
import argparse
import json
from statistics import median

import torch
from torch.cuda import tunable
import triton
import triton.language as tl


VOCAB = 248_320
WIDTH = 4096
TOKENS = 128
CONFIGS = (
    (32, 64, 32, 4, 16),
    (64, 64, 32, 4, 16),
    (32, 128, 32, 4, 16),
    (64, 128, 32, 4, 16),
    (32, 64, 64, 4, 16),
    (64, 64, 64, 4, 16),
    (64, 128, 64, 4, 16),
    (64, 64, 32, 4, 32),
    (64, 128, 32, 4, 32),
    (128, 64, 32, 4, 32),
    (128, 64, 64, 4, 32),
    (64, 128, 64, 8, 32),
)
WIDE_CONFIGS = (
    (64, 128, 32, 4, 32, 1, True),
    (64, 128, 32, 4, 32, 2, True),
    (64, 128, 64, 4, 32, 1, True),
    (64, 128, 128, 4, 32, 1, True),
    (64, 256, 32, 4, 32, 1, False),
    (64, 256, 32, 4, 32, 1, True),
    (128, 128, 32, 4, 32, 1, False),
    (128, 128, 32, 4, 32, 1, True),
    (64, 256, 64, 8, 32, 1, False),
    (64, 256, 64, 8, 32, 1, True),
    (128, 128, 64, 4, 32, 1, False),
    (128, 128, 64, 4, 32, 1, True),
    (128, 256, 32, 8, 32, 1, False),
    (128, 256, 32, 8, 32, 1, True),
    (128, 256, 64, 8, 32, 1, False),
    (128, 256, 64, 8, 32, 1, True),
    (64, 512, 32, 8, 32, 1, False),
    (64, 512, 32, 8, 32, 1, True),
    (32, 256, 64, 4, 16, 2, True),
    (64, 256, 32, 8, 16, 2, True),
)


@triton.jit
def _ordered_add_dw(dy, h, accum, vocabulary: tl.constexpr, width: tl.constexpr, tokens: tl.constexpr,
                    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, n_first: tl.constexpr):
    ix = tl.program_id(1 if n_first else 0) * bm + tl.arange(0, bm)
    iy = tl.program_id(0 if n_first else 1) * bn + tl.arange(0, bn)
    k = tl.arange(0, bk)
    result = tl.full((bm, bn), 0, dtype=tl.float32)
    for begin in range(tl.cdiv(tokens, bk)):
        step = begin * bk + k
        left = tl.load(dy + step[None, :] * vocabulary + ix[:, None],
                       (ix[:, None] < vocabulary) & (step[None, :] < tokens), other=0)
        right = tl.load(h + step[:, None] * width + iy[None, :],
                        (step[:, None] < tokens) & (iy[None, :] < width), other=0)
        result = tl.dot(left, right, result)

    # PyTorch materializes a BF16 partial before accumulating it in BF16.
    rounded = result.to(tl.bfloat16).to(tl.float32)
    offsets = ix[:, None] * width + iy[None, :]
    valid = (ix[:, None] < vocabulary) & (iy[None, :] < width)
    previous = tl.load(accum + offsets, valid, other=0).to(tl.float32)
    tl.store(accum + offsets, previous + rounded, valid)


def fused(dy, h, dest, config):
    m, n, k, warps, instruction_size, *options = config
    waves, n_first = options if options else (2, False)
    rows, vocabulary = dy.shape
    width = h.shape[1]
    grid = (triton.cdiv(vocabulary, m), triton.cdiv(width, n))
    return _ordered_add_dw[grid[::-1] if n_first else grid](
        dy, h, dest, vocabulary, width, rows, m, n, k, n_first, num_stages=1,
        num_warps=warps, matrix_instr_nonkdim=instruction_size, waves_per_eu=waves,
    )


def measures(fn, repeats=7, warmup=2):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts, ends = [], []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        starts.append(start)
        ends.append(end)
    torch.cuda.synchronize()
    times = [a.elapsed_time(b) for a, b in zip(starts, ends, strict=True)]
    return dict(median_ms=median(times), samples_ms=times)


def compare(expected, actual):
    # Avoid allocating full-vocabulary FP32 copies just to audit gradients.
    count = 0
    max_abs = 0.0
    squared_error = 0.0
    squared_target = 0.0
    for a, b in zip(expected.split(8192), actual.split(8192), strict=True):
        delta = a.float() - b.float()
        count += torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)).item()
        max_abs = max(max_abs, delta.abs().amax().item())
        squared_error += delta.square().sum().item()
        squared_target += a.float().square().sum().item()
    return dict(bits_different=count, elements=expected.numel(), max_abs=max_abs,
                relative_l2=(squared_error / squared_target) ** 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=int, choices=range(4), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(True)
    tunable.tuning_enable(False)
    assert tunable.read_file(str(args.table)) and tunable.get_results()
    device = torch.device("cuda")
    torch.manual_seed(419)
    opts = dict(device=device, dtype=torch.bfloat16)
    dy = torch.randn((TOKENS, VOCAB), **opts) * 0.005
    h = torch.randn((TOKENS, WIDTH), **opts)
    base = torch.randn((VOCAB, WIDTH), **opts) * 0.1
    stock = base.clone()
    candidate = base.clone()
    partial = torch.empty_like(base)

    def reference():
        torch.mm(dy.T, h, out=partial)
        stock.add_(partial)

    reference()
    results = dict(part=args.part, dims=dict(vocab=VOCAB,width=WIDTH,rows=TOKENS),
                   separate=measures(reference),
                   gemm=measures(lambda: torch.mm(dy.T, h, out=partial)),
                   accumulate=measures(lambda: stock.add_(partial)),
                   configs=[])
    variants = WIDE_CONFIGS if args.wide else CONFIGS
    for config in variants[args.part::4]:
        try:
            candidate.copy_(base)
            stock.copy_(base)
            reference()
            kernel = fused(dy, h, candidate, config)
            parity = compare(stock, candidate)
            entry = dict(config=config, parity=parity, timing=measures(lambda: fused(dy, h, candidate, config)),
                         vgpr=kernel.n_regs, spills=kernel.n_spills)
        except (triton.CompilationError, triton.OutOfResources, RuntimeError) as error:
            entry = dict(config=config, error=str(error)[:2000])
        results["configs"].append(entry)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(entry, flush=True)


if __name__ == "__main__":
    main()

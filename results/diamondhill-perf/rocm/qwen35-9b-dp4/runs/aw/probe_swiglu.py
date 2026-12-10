"""Check complete eager Qwen gradients and measure 9B SwiGLU shapes on one GCD."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from torch.nn.functional import silu

from eager_swiglu import FusedSwiGLU, build_tables


SHAPES = ((4096, 12288), (1318, 12288), (384, 12288), (65_280,))
CONFIGS = [(method, tile, waves) for method in ("div-rn", "direct", "table")
           for tile, waves in ((512, 4), (1024, 4), (2048, 4), (2048, 8), (4096, 8))]


def measure(function):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(9)]
    for start, end in pairs:
        start.record()
        function()
        end.record()
    torch.cuda.synchronize()
    return median(start.elapsed_time(end) for start, end in pairs)


def parity(expected, actual):
    # Compare all lanes in slabs to bound the temporary difference buffers.
    elements = expected.numel()
    return dict(elements=elements, bit_differences=sum(
        int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
        for a, b in zip(expected.flatten().split(2**20), actual.flatten().split(2**20), strict=True)
    ))


def run(part):
    torch.manual_seed(227)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    shape = SHAPES[part]
    gate = torch.randn(shape, **opts)
    if part == len(SHAPES) - 1:
        codes = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
        gate.copy_(codes.view(torch.bfloat16)[(codes.to(torch.int32) & 0x7F80) != 0x7F80])
    gate.requires_grad_()
    up = torch.randn_like(gate).requires_grad_()
    dy = torch.randn_like(gate)
    tables = build_tables(gate.device)

    def pair(operation):
        value = operation(gate, up)
        gradients = torch.autograd.grad(value, (gate, up), dy)
        return value, *gradients

    stock = lambda g, u: silu(g) * u
    expected = pair(stock)
    base_first = measure(lambda: pair(stock))
    entries = []
    for config in CONFIGS:
        fused = lambda g, u: FusedSwiGLU.apply(g, u, config, tables if config[0] == "table" else None)
        actual = pair(fused)
        check = {name: parity(x, y)
                 for name, x, y in zip(("forward", "d_gate", "d_up"), expected, actual, strict=True)}
        entries.append(dict(config=config, parity=check, ms=measure(lambda: pair(fused))))
    return dict(shape=shape, exhaustive_finite=part == len(SHAPES) - 1,
                stock_ms=[base_first, measure(lambda: pair(stock))], candidates=entries)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--part", type=int, choices=range(4), required=True)
    arg.add_argument("--out", type=Path, required=True)
    a = arg.parse_args()
    assert torch.version.hip and torch.cuda.device_count() == 1
    result = run(a.part)
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

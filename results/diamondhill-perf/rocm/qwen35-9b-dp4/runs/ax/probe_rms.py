"""Compare all RMSNorm outputs and gradients before a training trial."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from eager_rms import fused_rms, stock_rms

SHAPES = ((1, 4096, 4096), (1, 1318, 4096), (1, 384, 4096), (1, 64, 4096))
CONFIGS = [(mode, block, waves) for mode in ("full", "products")
           for block, waves in ((512, 4), (1024, 4), (2048, 4), (2048, 8), (4096, 8))]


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


def run(part):
    torch.manual_seed(827)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    shape = SHAPES[part]
    x = torch.randn(shape, **opts)
    w = torch.randn(shape[-1], **opts) * 0.3
    if part == 3:
        # Vary row norms and include nearly cancelled affine weights.
        x[0, ::2].mul_(2.0 ** -6)
        x[0, 1::4].mul_(2.0 ** 5)
        w[::31] = -1
        w[1::31] = -1.0078125
    x.requires_grad_()
    w.requires_grad_()
    grad = torch.randn_like(x)
    eps = 1e-6

    def pair(fn):
        value = fn(x, w, eps)
        return value, *torch.autograd.grad(value, (x, w), grad)

    expected = pair(stock_rms)
    before = measure(lambda: pair(stock_rms))
    trials = []
    for config in CONFIGS:
        def candidate(a, b, e):
            return fused_rms(a, b, e, config)
        actual = pair(candidate)
        values = dict(config=config, ms=measure(lambda: pair(candidate)), parity={})
        for name, old, new in zip(("forward", "d_input", "d_weight"), expected, actual, strict=True):
            old = old.view(torch.int16)
            new = new.view(torch.int16)
            values["parity"][name] = dict(elements=old.numel(), bit_differences=int(torch.count_nonzero(old != new)))
        trials.append(values)
    return dict(shape=shape, stress=part == 3, stock_ms=[before, measure(lambda: pair(stock_rms))], candidates=trials)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--part", type=int, choices=range(4), required=True)
    args.add_argument("--out", type=Path, required=True)
    a = args.parse_args()
    assert torch.version.hip and torch.cuda.device_count() == 1
    a.out.write_text(json.dumps(run(a.part), indent=2, allow_nan=False) + "\n")

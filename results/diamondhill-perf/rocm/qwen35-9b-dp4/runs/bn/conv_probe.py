"""Compare a four-tap causal convolution against the stock 9B BF16 forward."""

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
from torch.nn import functional as F
import triton
import triton.language as tl


@triton.jit
def causal_conv(x, weight, y, length: tl.constexpr, channels: tl.constexpr,
                x_channel: tl.constexpr, x_time: tl.constexpr, y_channel: tl.constexpr,
                time_tile: tl.constexpr, channel_tile: tl.constexpr, order: tl.constexpr):
    t = tl.program_id(0) * time_tile + tl.arange(0, time_tile)
    c = tl.program_id(1) * channel_tile + tl.arange(0, channel_tile)
    read = c[None, :] * x_channel + t[:, None] * x_time
    valid = (t[:, None] < length) & (c[None, :] < channels)
    acc = tl.full((time_tile, channel_tile), 0.0, tl.float32)
    for k in tl.static_range(4):
        lag = 3 - k if order == "forward" else k
        value = tl.load(x + read - lag * x_time, valid & (t[:, None] >= lag), other=0).to(tl.float32)
        scale = tl.load(weight + c * 4 + 3 - lag, c < channels, other=0).to(tl.float32)
        acc = tl.fma(value, scale[None, :], acc)
    tl.store(y + c[None, :] * y_channel + t[:, None], acc, valid)


def stock(x, w):
    return F.conv1d(x, w.unsqueeze(1), padding=3, groups=x.size(1))[..., :x.size(2)]


def candidate(x, w, tile, order):
    _, channels, length = x.shape
    time_tile, channel_tile, waves = tile
    # Match the slicing stride of the stock padded output.
    y = x.new_empty((1, channels, length + 3))
    causal_conv[(triton.cdiv(length, time_tile), triton.cdiv(channels, channel_tile))](
        x, w, y, length, channels, x.stride(1), x.stride(2), y.stride(1),
        time_tile, channel_tile, order, num_warps=waves, enable_fp_fusion=False,
    )
    return y[..., :length]


def measure(function, repeats=23):
    function()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        function()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def differences(first, second):
    bits, count, worst = 0, 0, 0.0
    for a, b in zip(first.split(256, dim=1), second.split(256, dim=1), strict=True):
        bits += (a.view(torch.int16) != b.view(torch.int16)).count_nonzero().item()
        delta = a.float() - b.float()
        count += delta.count_nonzero().item()
        worst = max(worst, delta.abs().max().item())
    return dict(bit_differences=bits, value_differences=count, max_abs=worst)


def check(rank):
    assert torch.version.hip is not None and torch.cuda.device_count() == 1
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx90a"
    torch.manual_seed(940 + rank)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    channels = 8192
    lengths = ((4096,), (1318,), (448, 256), (65, 1))[rank]
    report = []
    for length in lengths:
        for kind in ("projected", "contiguous", "varied_scale"):
            x = torch.randn((1, length, channels), **opts).transpose(1, 2)
            w = torch.randn((channels, 4), **opts) * .125
            if kind == "contiguous":
                x = x.contiguous()
            if kind == "varied_scale":
                w = w * torch.pow(2.0, torch.randint(-9, 7, w.shape, device="cuda"))
                w = w.to(torch.bfloat16)
            expected = stock(x, w)
            for order in ("forward", "reverse"):
                for tile in ((16, 32, 4), (32, 32, 4), (32, 64, 4), (32, 64, 8), (64, 32, 4)):
                    actual = candidate(x, w, tile, order)
                    outcome = differences(expected, actual)
                    if kind == "projected":
                        outcome["stock_ms"] = median(measure(lambda: stock(x, w)) for _ in range(3))
                        outcome["candidate_ms"] = median(measure(lambda: candidate(x, w, tile, order)) for _ in range(3))
                    report.append(dict(length=length, kind=kind, order=order, tile=tile, **outcome))
    Path(f"conv-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    if len(sys.argv) == 2:
        check(int(sys.argv[1]))
        return
    devices = (0, 1, 2, 3)
    lease_group = importlib.import_module("run-diamondhill").lease_group
    with lease_group(devices), ExitStack() as stack:
        jobs = []
        for gpu in devices:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(gpu)
            log = stack.enter_context(Path(f"conv-{gpu}.log").open("w"))
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(gpu)],
                                         env=env, stdout=log, stderr=subprocess.STDOUT))
        status = [job.wait() for job in jobs]
    if any(status):
        raise SystemExit(f"Convolution check failed: {status}")


if __name__ == "__main__":
    main()

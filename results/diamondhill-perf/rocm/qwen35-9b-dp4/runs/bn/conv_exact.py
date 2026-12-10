"""Four-tap causal convolution with FP64 accumulation and direct BF16 rounding."""

from pathlib import Path

import torch
import triton
import triton.language as tl

from conv_probe import differences, measure, stock


@triton.jit
def _round_bfloat16(value):
    rounded = value.to(tl.float32)
    bits = rounded.to(tl.uint32, bitcast=True)
    halfway = (bits & 0xFFFF) == 0x8000
    # A round-to-nearest FP32 intermediate may erase which side of a BF16 tie the value was on.
    magnitude = tl.abs(value)
    intermediate = tl.abs(rounded).to(tl.float64)
    neighbor = tl.where(magnitude > intermediate, bits + 1, bits - 1).to(tl.uint32)
    corrected = tl.where(halfway & (magnitude != intermediate), neighbor, bits)
    return corrected.to(tl.float32, bitcast=True).to(tl.bfloat16)


@triton.jit
def _conv(x, weight, y, length: tl.constexpr, channels: tl.constexpr,
          x_channel: tl.constexpr, x_time: tl.constexpr, y_channel: tl.constexpr,
          time_tile: tl.constexpr, channel_tile: tl.constexpr, direct_rounding: tl.constexpr):
    t = tl.program_id(0) * time_tile + tl.arange(0, time_tile)
    c = tl.program_id(1) * channel_tile + tl.arange(0, channel_tile)
    read = c[None, :] * x_channel + t[:, None] * x_time
    valid = (t[:, None] < length) & (c[None, :] < channels)
    accumulator = tl.full((time_tile, channel_tile), 0.0, tl.float64)
    for k in tl.static_range(4):
        lag = 3 - k
        value = tl.load(x + read - lag * x_time, valid & (t[:, None] >= lag), other=0).to(tl.float64)
        scale = tl.load(weight + c * 4 + k, c < channels, other=0).to(tl.float64)
        accumulator = tl.fma(value, scale[None, :], accumulator)
    rounded = _round_bfloat16(accumulator) if direct_rounding else accumulator.to(tl.bfloat16)
    tl.store(y + c[None, :] * y_channel + t[:, None], rounded, valid)


def exact_forward(x, w, tile=(64, 32, 4), *, direct_rounding=True):
    _, channels, length = x.shape
    time_tile, channel_tile, waves = tile
    output = x.new_empty((1, channels, length + 3))
    _conv[(triton.cdiv(length, time_tile), triton.cdiv(channels, channel_tile))](
        x, w, output, length, channels, x.stride(1), x.stride(2), output.stride(1),
        time_tile, channel_tile, direct_rounding, num_warps=waves, enable_fp_fusion=False,
    )
    return output[..., :length]


def check(length, seed, timed):
    torch.manual_seed(seed)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    channels = 8192
    results = []
    for layout in ("projected", "contiguous", "varied_scale"):
        x = torch.randn((1, length, channels), **opts).transpose(1, 2)
        w = torch.randn((channels, 4), **opts) * .125
        if layout == "contiguous":
            x = x.contiguous()
        if layout == "varied_scale":
            exponent = torch.randint(-9, 7, w.shape, device="cuda")
            w = (w.float() * torch.pow(2.0, exponent)).bfloat16()
        expected = stock(x, w)
        tiles = ((64, 32, 4), (32, 64, 4), (64, 64, 4), (64, 32, 8)) if timed else ((64, 32, 4),)
        for tile in tiles:
            for direct in (True, False):
                value = exact_forward(x, w, tile, direct_rounding=direct)
                assert value.stride() == expected.stride()
                metrics = differences(expected, value)
                samples = []
                if timed and layout == "projected":
                    baseline = lambda: stock(x, w)
                    candidate = lambda: exact_forward(x, w, tile, direct_rounding=direct)
                    samples = [measure(fn) for fn in (baseline, candidate, candidate, baseline)]
                results.append(dict(length=length, seed=seed, layout=layout, tile=tile, direct_rounding=direct,
                                    paired_ms=samples, **metrics))
    return results


def main():
    from importlib import import_module
    import json
    import os
    import sys

    if len(sys.argv) == 2:
        rank = int(sys.argv[1])
        lengths = ((4096,), (1318,), (448, 256), (65, 1))[rank]
        report = [row for length in lengths for seed in (4360, 4361)
                  for row in check(length, seed, timed=seed == 4360)]
        Path(f"conv-exact-{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
        return

    from contextlib import ExitStack
    import subprocess

    devices = (0, 1, 2, 3)
    with import_module("run-diamondhill").lease_group(devices), ExitStack() as stack:
        jobs = []
        for gpu in devices:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(gpu)
            log = stack.enter_context(Path(f"conv-exact-{gpu}.log").open("w"))
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(gpu)],
                                         env=env, stdout=log, stderr=subprocess.STDOUT))
        status = [job.wait() for job in jobs]
    if any(status):
        raise SystemExit(f"FP64 convolution check failed: {status}")


if __name__ == "__main__":
    main()

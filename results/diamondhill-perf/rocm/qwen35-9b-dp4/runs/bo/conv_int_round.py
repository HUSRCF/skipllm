"""Four-tap causal convolution with a single integer round from FP64 to BF16."""

from importlib import import_module
import json
import os
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from conv_probe import differences, measure, stock


@triton.jit
def round_fp64_to_bf16(acc):
    bits = acc.to(tl.uint64, bitcast=True)
    sign = (bits >> 48) & 0x8000
    exponent = ((bits >> 52) & 2047).to(tl.int32)
    fraction = bits & ((1 << 52) - 1)
    # Keep seven fraction bits, resolving midpoint ties toward an even low bit.
    normal_fraction = (fraction + ((1 << 44) - 1) + ((fraction >> 45) & 1)) >> 45
    normal = (tl.maximum(0, exponent - 896).to(tl.uint64) << 7) + normal_fraction
    normal = tl.minimum(normal, 0x7F80)

    # BF16 subnormals have a fixed exponent and a progressively longer right shift.
    right = 45 + tl.minimum(8, tl.maximum(1, 897 - exponent))
    significand = fraction | (1 << 52)
    halfway = tl.full((), 1, tl.uint64) << (right - 1)
    small = (significand + halfway - 1 + ((significand >> right) & 1)) >> right
    small = tl.where(exponent >= 889, small, 0)
    rounded = tl.where(exponent >= 897, normal, small)
    rounded = tl.where((exponent == 2047) & (fraction != 0), 0x7FC0, rounded)
    return (rounded | sign).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def round_via_fp32(acc):
    # Keep the intermediate rounding that Torch applies on this backend.
    bits = acc.to(tl.float32, fp_downcast_rounding="rtne").to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    return rounded.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _round_test(source, destination, size: tl.constexpr, via_fp32: tl.constexpr = False):
    row = tl.program_id(0) * 256 + tl.arange(0, 256)
    value = tl.load(source + row, row < size, other=0)
    rounded = round_via_fp32(value) if via_fp32 else round_fp64_to_bf16(value)
    tl.store(destination + row, rounded, row < size)


@triton.jit
def _conv(x, w, output, length: tl.constexpr, sx: tl.constexpr, st: tl.constexpr,
          block_t: tl.constexpr, block_c: tl.constexpr, via_fp32: tl.constexpr):
    t = tl.program_id(0) * block_t + tl.arange(0, block_t)
    c = tl.program_id(1) * block_c + tl.arange(0, block_c)
    source = t[:, None] * st + c[None, :] * sx
    accumulator = tl.full((block_t, block_c), 0, tl.float64)
    for k in tl.static_range(4):
        lag = 3 - k
        x64 = tl.load(x + source - lag * st, (t[:, None] >= lag) & (t[:, None] < length),
                      other=0).to(tl.float32).to(tl.float64)
        w64 = tl.load(w + c * 4 + k).to(tl.float32).to(tl.float64)
        accumulator = tl.fma(x64, w64[None, :], accumulator)
    target = c[None, :] * (length + 3) + t[:, None]
    rounded = round_via_fp32(accumulator) if via_fp32 else round_fp64_to_bf16(accumulator)
    tl.store(output + target, rounded, t[:, None] < length)


def convolution(x, w, tile=(64, 32, 4), *, via_fp32=False):
    length = x.size(2)
    block_t, block_c, waves = tile
    result = x.new_empty((1, 8192, length + 3))
    _conv[(triton.cdiv(length, block_t), 8192 // block_c)](
        x, w, result, length, *x.stride()[1:], block_t, block_c, via_fp32, num_warps=waves,
    )
    return result[..., :length]


def verify_rounding(via_fp32):
    values = torch.arange(0, 0x7F80, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).double()
    mid = (values[:-1] + values[1:]) * .5
    inf = torch.full_like(mid, float("inf"))
    around = torch.cat((mid, torch.nextafter(mid, inf), torch.nextafter(mid, -inf),
                        torch.tensor([0., -0., float("inf"), -float("inf"), 3.395e38], dtype=torch.float64)))
    device_values = torch.cat((around, -around)).cuda()
    answer = torch.empty_like(device_values, dtype=torch.bfloat16)
    _round_test[(triton.cdiv(answer.numel(), 256),)](device_values, answer, answer.numel(), via_fp32)
    reference = device_values.bfloat16()
    mismatched = (answer.view(torch.int16) != reference.view(torch.int16)).nonzero().flatten()
    return dict(cases=answer.numel(), mismatched=mismatched.numel(),
                sample_values=device_values[mismatched[:12]].tolist(),
                sample_actual=answer.view(torch.int16)[mismatched[:12]].tolist(),
                sample_reference=reference.view(torch.int16)[mismatched[:12]].tolist())


def check_convolution(length, seed, via_fp32):
    torch.manual_seed(seed)
    opts = dict(dtype=torch.bfloat16, device="cuda")
    cases = []
    for layout in ("projected", "contiguous", "varied_scale"):
        x = torch.randn(1, length, 8192, **opts).transpose(1, 2)
        w = torch.randn(8192, 4, **opts) * .125
        if layout == "contiguous":
            x = x.contiguous()
        if layout == "varied_scale":
            w = (w.float() * torch.pow(2.0, torch.randint(-9, 7, w.shape, device="cuda"))).bfloat16()
        expected = stock(x, w)
        for tile in ((64, 32, 4), (32, 64, 4), (64, 64, 4)):
            actual = convolution(x, w, tile, via_fp32=via_fp32)
            assert actual.stride() == expected.stride()
            metrics = differences(expected, actual)
            if layout == "projected":
                stock_ms = [measure(lambda: stock(x, w))]
                tested_ms = [measure(lambda: convolution(x, w, tile, via_fp32=via_fp32)) for _ in range(2)]
                stock_ms.append(measure(lambda: stock(x, w)))
                metrics.update(stock_ms=median(stock_ms), candidate_ms=median(tested_ms))
            cases.append(dict(layout=layout, length=length, seed=seed, tile=tile, **metrics))
    return cases


def main():
    with import_module("run-diamondhill").lease_group((0,)):
        os.environ["ROCR_VISIBLE_DEVICES"] = "0"
        assert torch.version.hip and torch.cuda.device_count() == 1
        via_fp32 = os.environ.get("CONV_NATIVE_ROUND") == "1"
        rounding = verify_rounding(via_fp32)
        results = [row for length in (4096, 1318) for seed in (3133, 4361)
                   for row in check_convolution(length, seed, via_fp32)]
        name = "conv-native-round.json" if via_fp32 else "conv-int-round.json"
        Path(name).write_text(json.dumps(dict(rounding=rounding, measurements=results), indent=2) + "\n")


if __name__ == "__main__":
    main()

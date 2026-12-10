"""Separate gfx90a convolution accumulation from BF16 output conversion."""

from collections import Counter
from importlib import import_module
import json
import os
from pathlib import Path

import torch
import triton
import triton.language as tl

from conv_exact import _round_bfloat16, exact_forward
from conv_probe import differences, measure, stock


@triton.jit
def conv_store(x, w, y, length: tl.constexpr, sx: tl.constexpr, st: tl.constexpr,
               block_t: tl.constexpr, block_c: tl.constexpr, use_fma: tl.constexpr, raw: tl.constexpr):
    t = tl.program_id(0) * block_t + tl.arange(0, block_t)
    c = tl.program_id(1) * block_c + tl.arange(0, block_c)
    offset = t[:, None] * st + c[None, :] * sx
    acc = tl.full((block_t, block_c), 0, tl.float64)
    for k in tl.static_range(4):
        lag = 3 - k
        x64 = tl.load(x + offset - lag * st, (t[:, None] >= lag) & (t[:, None] < length),
                      other=0).to(tl.float32).to(tl.float64)
        w64 = tl.load(w + c * 4 + k).to(tl.float32).to(tl.float64)
        if use_fma:
            acc = tl.fma(x64, w64[None, :], acc)
        else:
            acc = acc + x64 * w64[None, :]
    if raw:
        value = acc
    else:
        value = _round_bfloat16(acc)
    tl.store(y + c[None, :] * (length + 3) + t[:, None], value, t[:, None] < length)


def compute(x, w, use_fma, raw):
    length = x.size(2)
    output = x.new_empty((1, 8192, length + 3), dtype=torch.float64 if raw else torch.bfloat16)
    kernel = conv_store[(triton.cdiv(length, 64), 256)](
        x, w, output, length, *x.stride()[1:], 64, 32, use_fma, raw, num_warps=4, enable_fp_fusion=False,
    )
    opcode = Counter(word for line in kernel.asm["amdgcn"].splitlines() if (parts := line.split())
                     for word in parts[:1] if word.startswith(("v_fma_f", "v_add_f64", "v_mul_f64")))
    return output[..., :length], dict(opcode)


def one_case(length, layout, seed):
    torch.manual_seed(seed)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((1, length, 8192), **opts).transpose(1, 2)
    w = torch.randn((8192, 4), **opts) * .125
    if layout == "contiguous":
        x = x.contiguous()
    if layout == "varied_scale":
        w = (w.float() * torch.pow(2.0, torch.randint(-9, 7, w.shape, device="cuda"))).bfloat16()
    expected = stock(x, w)
    prior = exact_forward(x, w)
    checks = {"prior": differences(expected, prior)}
    for use_fma in (False, True):
        raw, asm = compute(x, w, use_fma, raw=True)
        native = raw.to(torch.bfloat16)
        fused, _ = compute(x, w, use_fma, raw=False)
        different = ((fused.view(torch.int16) != expected.view(torch.int16))
                     | (native.view(torch.int16) != expected.view(torch.int16)))
        c, t = different[0].nonzero(as_tuple=True)
        t_take = t[:, None] + torch.arange(-3, 1, device="cuda")
        taps = x[0, c[:, None], t_take.clamp_min(0)].double().masked_fill(t_take < 0, 0)
        target_raw = (taps * w[c].double()).sum(dim=1)
        checks[str(use_fma)] = dict(
            raw_at_mismatches=(raw[0, c, t] != target_raw).count_nonzero().item(),
            native=differences(expected, native), fused=differences(expected, fused),
            asm=asm, sampled_raw=raw[0, c[:3], t[:3]].tolist(), sampled_expected_raw=target_raw[:3].tolist(),
        )
    return dict(length=length, layout=layout, seed=seed, checks=checks)


def main():
    with import_module("run-diamondhill").lease_group((0,)):
        os.environ["ROCR_VISIBLE_DEVICES"] = "0"
        assert torch.version.hip and torch.cuda.device_count() == 1
        cases = [one_case(length, layout, 3133) for length in (4096, 1318)
                 for layout in ("projected", "contiguous", "varied_scale")]
        torch.manual_seed(4360)
        x = torch.randn(1, 4096, 8192, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        w = torch.randn(8192, 4, dtype=torch.bfloat16, device="cuda") * .125
        timings = {"stock_ms": measure(lambda: stock(x, w))}
        for use_fma in (False, True):
            # Disassemble once, leaving host parsing out of the timed series.
            raw, asm = compute(x, w, use_fma, raw=True)
            length = x.size(2)
            destination = x.new_empty((1, 8192, length + 3), dtype=torch.float64)

            def native_cast():
                conv_store[(64, 256)](x, w, destination, length, *x.stride()[1:], 64, 32, use_fma, True,
                                      num_warps=4, enable_fp_fusion=False)
                return destination[..., :length].to(torch.bfloat16)

            timings[f"native_{use_fma}_ms"] = measure(native_cast)
        Path("conv-cast.json").write_text(json.dumps(dict(cases=cases, timings=timings), indent=2) + "\n")


if __name__ == "__main__":
    main()

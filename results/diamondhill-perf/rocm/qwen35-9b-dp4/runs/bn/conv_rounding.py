"""Identify the stock FP32 reduction order on BF16 rounding-boundary cases."""

from itertools import permutations
import json
import os
from pathlib import Path

import torch

from conv_probe import candidate, differences, stock


ORDERS = tuple(permutations(range(4)))
PAIRINGS = ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))


def check_case(length, layout, seed):
    torch.manual_seed(seed)
    width = 8192
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((1, length, width), **opts).transpose(1, 2)
    w = torch.randn((width, 4), **opts) * .125
    if layout == "contiguous":
        x = x.contiguous()
    if layout == "varied_scale":
        w = (w.float() * torch.pow(2.0, torch.randint(-9, 7, w.shape, device="cuda"))).bfloat16()
    reference = stock(x, w)
    forward = candidate(x, w, (64, 32, 4), "forward")
    reverse = candidate(x, w, (64, 32, 4), "reverse")
    diff = (reference.view(torch.int16) != forward.view(torch.int16)) | (
        reference.view(torch.int16) != reverse.view(torch.int16)
    )
    include_fp64 = os.environ.get("CONV_COMPARE_FP64") == "1"
    if include_fp64:
        from conv_exact import exact_forward

        f64 = exact_forward(x, w)
        diff |= reference.view(torch.int16) != f64.view(torch.int16)
    c, t = diff[0].nonzero(as_tuple=True)
    tap_offsets = torch.arange(-3, 1, device="cuda")
    t_index = t[:, None] + tap_offsets
    x_values = x[0, c[:, None], t_index.clamp_min(0)].float().masked_fill(t_index < 0, 0)
    products = x_values * w[c].float()
    expected = reference[0, c, t].view(torch.int16)
    values = {}
    for order in ORDERS:
        first, second, third, fourth = products[:, order].unbind(dim=1)
        values["seq:" + ",".join(map(str, order))] = ((first + second) + third) + fourth
    for order in PAIRINGS:
        first, second, third, fourth = products[:, order].unbind(dim=1)
        values["balanced:" + ",".join(map(str, order))] = (first + second) + (third + fourth)
        if include_fp64:
            values["dot2:" + ",".join(map(str, order))] = (
                (first + second).double() + third.double() + fourth.double()
            ).float()
            values["dot2-reverse:" + ",".join(map(str, order))] = (
                (third + fourth).double() + first.double() + second.double()
            ).float()
    values["fp64"] = products.double().sum(dim=1)
    if include_fp64:
        values["fp64-kernel"] = f64[0, c, t]
    errors = {name: result.to(torch.bfloat16).view(torch.int16) != expected for name, result in values.items()}
    known = torch.stack(list(errors.values())).all(dim=0).nonzero().flatten()
    unknown = known[:8]
    return dict(
        length=length, layout=layout, seed=seed, input_stride=x.stride(), stock_stride=reference.stride(),
        tested_sites=c.numel(), no_reduction_matched=known.numel(),
        mismatch={name: error.count_nonzero().item() for name, error in errors.items()},
        mismatches_forward=differences(reference, forward), mismatches_reverse=differences(reference, reverse),
        unmatched=dict(t=t[unknown].tolist(), c=c[unknown].tolist(), products=products[unknown].tolist(),
                       stock=expected[unknown].view(torch.bfloat16).tolist()),
    )


def main():
    assert torch.version.hip and torch.cuda.device_count() == 1
    report = [check_case(length, layout, 3133 + k)
              for k in range(2) for length in (4096, 1318)
              for layout in ("projected", "contiguous", "varied_scale")]
    name = "conv-rounding-expanded.json" if os.environ.get("CONV_COMPARE_FP64") == "1" else "conv-rounding.json"
    Path(name).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    from importlib import import_module
    from os import environ

    with import_module("run-diamondhill").lease_group((0,)):
        environ["ROCR_VISIBLE_DEVICES"] = "0"
        main()

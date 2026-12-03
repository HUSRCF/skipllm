"""Test dense causal workgroup orders while preserving the installed AOTriton gradients."""

import argparse
import importlib
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import native_reader_aotriton as aot
from gemm_probe import time_operator


AOT_DIMENSIONS = {"dq": (32, 16, 3), "dkv": (64, 32, 2)}
STRIDE_ABSENT = (0,) * 4


def load_kernels(source, output):
    output.mkdir(parents=True, exist_ok=True)
    for direction, filename in (("dq", "bwd_kernel_dq"), ("dkv", "bwd_kernel_dk_dv")):
        original = (source / f"{filename}.py").read_text()
        inner = filename.replace("kernel", "inner")
        unmasked = f"{inner}_dense"
        inner_code = (source / f"{inner}.py").read_text()
        mask = "if not FULL_BLOCKS or IS_CAUSAL:"
        assert mask in inner_code
        (output / f"{unmasked}.py").write_text(inner_code.replace(mask, "if not FULL_BLOCKS:", 1))
        which_head = "q" if direction == "dq" else "k"
        sequence = f"seqlen_{which_head}"
        block = "BLOCK_M" if direction == "dq" else "BLOCK_N"
        variable = f"start_{which_head}"
        head = f"off_h_{which_head}"
        first = f"    {variable} = tl.program_id(0) * {block}"
        last = "    num_z = tl.num_programs(2)"
        begin, stop = original.index(first), original.index(last)
        remap = f"""    tile = tl.program_id(0)
    {head} = tl.program_id(1)
    off_z = tl.program_id(2)
    if PAIR_GROUP > 1:
        tiles = tl.num_programs(0)
        linear = ((off_z * num_head_{which_head} + {head}) * tiles) + tile
        pair = (linear // (tiles * PAIR_GROUP)) * PAIR_GROUP + linear % PAIR_GROUP
        tile = (linear // PAIR_GROUP) % tiles
        off_z = pair // num_head_{which_head}
        {head} = pair % num_head_{which_head}
    if REVERSE:
        tile = tl.num_programs(0) - 1 - tile
    {variable} = tile * {block}
"""
        if direction == "dq":
            remap += ("    off_h_k = off_h_q if num_head_q == num_head_k "
                      "else off_h_q // (num_head_q // num_head_k)\n")
        source_text = original[:begin] + remap + original[stop:]
        signature_end = "\n    BIAS_TYPE: tl.constexpr,\n"
        assert source_text.count(signature_end) == 1
        source_text = source_text.replace(signature_end, signature_end +
                                          "    PAIR_GROUP: tl.constexpr,\n    REVERSE: tl.constexpr,\n", 1)
        for variant in ("runtime", "static", "triangle"):
            code = source_text
            module = f"aot_{direction}_{variant}"
            if variant != "runtime":
                for parameter in ("num_head_q", "num_head_k", "num_seqlens", "max_seqlen_q",
                                  "max_seqlen_k", "head_dim", "Window_left", "Window_right"):
                    code, count = re.subn(rf"(?m)^    {parameter}(?: *: *[^,\n]+)?,",
                                          f"    {parameter}: tl.constexpr,", code, count=1)
                    assert count == 1, (sequence, parameter)
            if variant == "triangle":
                code = code.replace(f"from {inner} import {inner}", f"from {unmasked} import {inner}")
                begin = code.index("    lb_lo, lb_hi, fb_lo, fb_hi, rb_lo, rb_hi =")
                end = code.index("    lb_empty = ", begin)
                # For a dense causal matrix the fully visible and diagonal
                # tiles have closed forms. The iteration order stays the same.
                if direction == "dq":
                    intervals = """    lb_lo, lb_hi = 0, -1
    fb_lo, fb_hi = 0, start_q // BLOCK_N - 1
    rb_lo, rb_hi = start_q // BLOCK_N, (start_q + BLOCK_M - 1) // BLOCK_N
"""
                else:
                    intervals = """    lb_lo, lb_hi = start_k // BLOCK_M, (start_k + BLOCK_N - 1) // BLOCK_M
    fb_lo, fb_hi = lb_hi + 1, seqlen_q // BLOCK_M - 1
    rb_lo, rb_hi = 0, -1
"""
                code = code[:begin] + intervals + code[end:]
            (output / f"{module}.py").write_text(code)
    sys.path[:0] = [str(output), str(source)]
    kernels = {(direction, variant): getattr(importlib.import_module(f"aot_{direction}_{variant}"), symbol)
               for direction, symbol in (("dq", "bwd_kernel_dq"), ("dkv", "bwd_kernel_dk_dv"))
               for variant in ("runtime", "static", "triangle")}
    return kernels, importlib.import_module("bwd_preprocess").bwd_preprocess


def launch_backward(kernel, direction, q, k, v, upstream, lse, delta, offsets, grads, group, reverse, causal):
    if direction == "dq":
        (dq,) = grads
        targets = dq, None
        target_strides = (*dq.stride(), *STRIDE_ABSENT)
        heads = q.size(1)
    else:
        dk, dv = grads
        targets = dk, dv
        target_strides = (*dk.stride(), *dv.stride())
        heads = k.size(1)
    if group < 1 or (heads * q.size(0)) % group:
        raise ValueError("The workgroup remap must partition all sample/head pairs evenly")
    m, n, waves = AOT_DIMENSIONS[direction]
    length = q.size(2)
    block = m if direction == "dq" else n
    window = -2147483647
    kernel[(length // block, heads, q.size(0))](
        q, k, v, None, .125, upstream, *targets, lse, delta,
        *q.stride(), *k.stride(), *v.stride(), *STRIDE_ABSENT, *upstream.stride(), *target_strides,
        q.size(1), k.size(1), offsets, offsets, 0, length, length, 64, 0.,
        None, None, 0, window, window, m, 64, n, causal, False, False, 0,
        group, reverse, num_warps=2, num_stages=1, waves_per_eu=waves,
    )


def compare(reference, output):
    equal = all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                for a, b in zip(reference, output, strict=True))
    difference = []
    for a, b in zip(reference, output, strict=True):
        left, right = a.float(), b.float()
        difference.append(((left - right).norm() / left.norm()).item())
    return equal, difference


def preprocess_gradient(kernel, y, upstream, delta):
    kernel[(8, 12, y.size(0))](y, upstream, delta, *y.stride(), *upstream.stride(),
                              1024, 64, 128, 64, False, num_warps=4, num_stages=1)


def probe(batch, library, kernels, preprocess):
    options = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, 12, 1024, 64, **options)
    k = torch.randn(batch, 3, 1024, 64, **options)
    v = torch.randn(batch, 1024, 2, 3, 64, **options)[:, :, 1].transpose(1, 2)
    upstream = torch.randn(batch, 1024, 12, 64, **options).transpose(1, 2)
    y, lse = aot.direct_forward(library, q, k, v, .125, sequence_output=True)
    reference = aot.split_backward(library, q, k, v, y, upstream, lse, .125)
    original_us = time_operator(lambda: aot.split_backward(library, q, k, v, y, upstream, lse, .125))
    delta = torch.empty_like(lse)
    offsets = torch.zeros(1, dtype=torch.int32, device=q.device)

    def launch_delta():
        preprocess_gradient(preprocess, y, upstream, delta)

    launch_delta()
    result = dict(batch=batch, library_backward_us=original_us, preprocess_us=time_operator(launch_delta),
                  directions={})
    for direction, ref in (("dq", reference[:1]), ("dkv", reference[1:])):
        output = tuple(torch.empty_like(tensor) for tensor in ref)
        rows = []
        for variant, causal in (("runtime", 3), ("static", 3), ("triangle", 1)):
            for group, reverse in ((1, False), (4, direction == "dq"), (16, direction == "dq"),
                                   (32, direction == "dq")):
                if (batch * (12 if direction == "dq" else 3)) % group:
                    continue
                def launch():
                    launch_backward(kernels[direction, variant], direction, q, k, v, upstream, lse,
                                    delta, offsets, output, group, reverse, causal)

                launch()
                equal, errors = compare(ref, output)
                if not max(errors) < .005:
                    raise ValueError(f"{direction} differs from installed AOTriton by {errors}")
                row = dict(variant=variant, causal=causal, group=group, reverse=reverse,
                           us=time_operator(launch), bitwise_equal=equal, relative_l2=errors)
                rows.append(row)
                print(json.dumps(dict(batch=batch, direction=direction, **row)), flush=True)
        result["directions"][direction] = rows
    return result


def train_scheduled(source, work, arguments):
    from streamed_vocab_probe import main as train

    if "--gfx90a-attention" in arguments:
        raise ValueError("The scheduling probe wraps the default AOTriton backward")
    kernels, preprocess = load_kernels(source, work)
    original = aot.split_backward

    def scheduled(library, q, k, v, out, upstream, lse, scale):
        batch = q.size(0)
        if not (batch in (32, 48) and q.shape[1:] == (12, 1024, 64)
                and k.shape[1:] == (3, 1024, 64) and scale == .125):
            return original(library, q, k, v, out, upstream, lse, scale)
        if upstream.stride(-1) != 1:
            upstream = upstream.contiguous()
        lse = lse.reshape(-1, q.size(2))
        delta = torch.empty_like(lse)
        offsets = torch.empty(1, dtype=torch.int32, device=q.device)
        dq, dk, dv = map(torch.empty_like, (q, k, v))
        preprocess_gradient(preprocess, out, upstream, delta)
        launch_backward(kernels["dkv", "static"], "dkv", q, k, v, upstream, lse, delta, offsets,
                        (dk, dv), 32 if batch == 32 else 16, False, 3)
        launch_backward(kernels["dq", "static"], "dq", q, k, v, upstream, lse, delta, offsets,
                        (dq,), 16, True, 3)
        return dq, dk, dv

    sys.argv = [sys.argv[0], *arguments]
    with patch.object(aot, "split_backward", scheduled):
        train()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, nargs="+", choices=(32, 48), default=(48, 32))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    library = aot.load_library(args.library)
    aot.setup_forward(library)
    kernels, preprocess = load_kernels(args.source, args.work)
    reports = []
    for batch in args.batch:
        reports.append(probe(batch, library, kernels, preprocess))
        args.out.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--train-scheduled"]:
        launcher = argparse.ArgumentParser(add_help=False)
        launcher.add_argument("--source", type=Path, required=True)
        launcher.add_argument("--work", type=Path, required=True)
        options, rest = launcher.parse_known_args(sys.argv[2:])
        train_scheduled(options.source, options.work, rest)
    else:
        main()

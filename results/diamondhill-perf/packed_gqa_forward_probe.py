"""Replay causal attention with the query heads sharing a key/value tile."""

import argparse
import json
from pathlib import Path

import torch
import triton
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from triton import language as tl

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, sequence_attention_output, setup_forward
from native_reader_wave64_attention import attention_tile, packed_backward, tile_offsets


@triton.jit
def flash_tile(q, k, v, batch, kv, qpos, start, m, denominator, acc,
               ks: tl.constexpr, vs: tl.constexpr, width: tl.constexpr, keys: tl.constexpr,
               mask: tl.constexpr):
    keypos = start + tl.arange(0, keys)
    channels = tl.arange(0, width)
    key = tl.load(k + tile_offsets(batch, kv, keypos, channels, ks))
    value = tl.load(v + tile_offsets(batch, kv, keypos, channels, vs))
    scores = tl.dot(q, tl.trans(key)) * (0.125 * 1.4426950408889634)
    if mask:
        scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
    next_m = tl.maximum(m, tl.max(scores, 1))
    prob = tl.exp2(scores - next_m[:, None])
    correction = tl.exp2(m - next_m)
    return next_m, denominator * correction + tl.sum(prob, 1), tl.dot(
        prob.to(tl.bfloat16), value, acc * correction[:, None],
    )


@triton.jit
def packed_flash(q, k, v, out, lse, length: tl.constexpr, width: tl.constexpr,
                 qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr, os: tl.constexpr,
                 tokens: tl.constexpr, keys: tl.constexpr, sharing: tl.constexpr, order: tl.constexpr,
                 split: tl.constexpr, stages: tl.constexpr, reference_epilogue: tl.constexpr):
    tile, pair = attention_tile(length // tokens, order, False)
    pairs: tl.constexpr = 12 // sharing
    batch, head_group = pair // pairs, pair % pairs
    kv = head_group * sharing // 4
    row = tl.arange(0, tokens * sharing)
    qpos = tile * tokens + row % tokens
    head = head_group * sharing + row // tokens
    channel = tl.arange(0, width)
    query = tl.load(q + tile_offsets(batch, head, qpos, channel, qs))
    m = tl.full((tokens * sharing,), -3.40282e+38 if reference_epilogue else -float("inf"), tl.float32)
    denominator = tl.full((tokens * sharing,), 1 if reference_epilogue else 0, tl.float32)
    acc = tl.full((tokens * sharing, width), 0, tl.float32)
    end = tl.cdiv((tile + 1) * tokens, keys) * keys
    if split:
        shared_end = tile * tokens // keys * keys
        for start in tl.range(0, shared_end, keys, num_stages=stages):
            m, denominator, acc = flash_tile(query, k, v, batch, kv, qpos, start, m, denominator, acc,
                                             ks, vs, width, keys, False)
    else:
        shared_end = 0
    for start in tl.range(shared_end, end, keys, num_stages=stages):
        m, denominator, acc = flash_tile(query, k, v, batch, kv, qpos, start, m, denominator, acc,
                                         ks, vs, width, keys, True)
    if reference_epilogue:
        value = acc * (1.0 / denominator[:, None])
    else:
        value = acc / denominator[:, None]
    tl.store(out + tile_offsets(batch, head, qpos, channel, os), value)
    tl.store(lse + (batch * 12 + head) * length + qpos, (m + tl.log2(denominator)) * 0.6931471805599453)


def run(q, k, v, config, *, reference_epilogue=False, fusion=True):
    tokens, keys, sharing, waves, mfma, order, split, stages = config
    batch, _, length, width = q.shape
    out = sequence_attention_output(q)
    lse = q.new_empty((batch * 12, length), dtype=torch.float32)
    packed_flash[(length // tokens, batch * (12 // sharing))](
        q, k, v, out, lse, length, width, q.stride(), k.stride(), v.stride(), out.stride(),
        tokens, keys, sharing, order, split, stages, reference_epilogue,
        num_warps=waves, matrix_instr_nonkdim=mfma, enable_fp_fusion=fusion,
    )
    return out, lse


def relative(value, reference):
    comparison, expected = value.float(), reference.float()
    return float((comparison - expected).norm() / expected.norm())


def probe(library, batch, match_epilogue=False):
    kwargs = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn((batch, 12, 1024, 64), **kwargs)
    k = torch.randn((batch, 3, 1024, 64), **kwargs)
    interleaved = torch.randn((batch, 1024, 2, 3, 64), **kwargs)
    v = interleaved[:, :, 1].transpose(1, 2)
    upstream = sequence_attention_output(q)
    upstream.normal_()

    def baseline():
        return direct_forward(library, q, k, v, .125, sequence_output=True)

    baseline_out, baseline_lse = baseline()
    baseline_us = time_operator(baseline)
    exact_inputs = [tensor[:1].float().requires_grad_() for tensor in (q, k, v)]
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(*exact_inputs, is_causal=True, enable_gqa=True)
    relative_fp32 = relative(baseline_out[:1], reference.detach())
    if relative_fp32 > .006:
        raise RuntimeError(f"Bad BF16 baseline vs FP32: {relative_fp32}")
    gradients = torch.autograd.grad(reference, exact_inputs, upstream[:1].float())

    configs = [
        (q_tile, k_tile, sharing, waves, mfma, 1, True, stages)
        for q_tile, k_tile, sharing, waves, mfma in (
            (16, 32, 4, 4, 16), (16, 64, 4, 4, 16), (16, 32, 4, 4, 32),
            (16, 64, 4, 4, 32), (16, 32, 4, 2, 32), (16, 64, 4, 2, 32),
            (32, 32, 4, 4, 32), (32, 64, 4, 4, 32), (32, 64, 4, 8, 32),
            (32, 128, 4, 8, 32), (16, 128, 4, 4, 32), (32, 64, 2, 4, 32),
            (32, 64, 1, 4, 32), (64, 64, 2, 4, 32), (32, 128, 2, 4, 32),
        )
        for stages in (1, 2)
    ]
    configs += [(16, 64, 4, 4, 32, 16, True, 2), (32, 64, 4, 4, 32, 16, True, 2),
                (16, 64, 4, 4, 32, 1, False, 2), (32, 64, 4, 4, 32, 1, False, 2)]
    results = []
    variants = [(config, False, True) for config in configs]
    if match_epilogue:
        variants = [(config, True, fusion)
                    for config in ((16, 64, 4, 2, 32, 1, True, 1), (32, 64, 4, 4, 32, 1, True, 1),
                                   (16, 64, 4, 2, 16, 1, True, 1), (32, 64, 2, 2, 32, 1, True, 1))
                    for fusion in (True, False)]
    for config, epilogue, fusion in variants:
        try:
            def candidate():
                return run(q, k, v, config, reference_epilogue=epilogue, fusion=fusion)

            y, lse = candidate()
            row = {"config": config, "reference_epilogue": epilogue, "fusion": fusion,
                   "us": time_operator(candidate),
                   "output_relative_l2": relative(y, baseline_out),
                   "float_reference_relative_l2": relative(y[:1], reference.detach()),
                   "exact_output": torch.equal(y.view(torch.int16), baseline_out.view(torch.int16)),
                   "exact_lse": torch.equal(lse.view(torch.int32), baseline_lse.view(torch.int32)),
                   "lse_max_abs_delta": float((lse - baseline_lse).abs().max())}
        except (RuntimeError, triton.CompilationError) as error:
            row = {"config": config, "reference_epilogue": epilogue, "fusion": fusion, "error": str(error)}
        results.append(row)
        print(json.dumps({"batch": batch, **row}, allow_nan=False), flush=True)
    fastest = min((row for row in results if row.get("float_reference_relative_l2", 1.0) < .006),
                  key=lambda row: row["us"])
    y, lse = run(q, k, v, fastest["config"], reference_epilogue=fastest["reference_epilogue"],
                 fusion=fastest["fusion"])
    fastest["gradients_vs_fp32"] = [relative(a[:1], b) for a, b in zip(
        packed_backward(q, k, v, y, upstream, lse, serial_kv=True), gradients, strict=True)]
    fastest["gradients_vs_current"] = [relative(a, b) for a, b in zip(
        packed_backward(q, k, v, y, upstream, lse, serial_kv=True),
        packed_backward(q, k, v, baseline_out, upstream, baseline_lse, serial_kv=True), strict=True)]
    return {"batch": batch, "baseline_us": baseline_us, "baseline_repeat_us": time_operator(baseline),
            "baseline_fp32_relative_l2": relative_fp32, "fastest": fastest, "candidates": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch", type=int, choices=(32, 48), required=True)
    parser.add_argument("--match-epilogue", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    args.out.write_text(json.dumps(probe(library, args.batch, args.match_epilogue), indent=2,
                                   allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

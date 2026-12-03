"""Measure causal GQA backward with independent per-query-head dK and dV tiles."""

import argparse
import json
import math
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention_layout_probe import sequence_major
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward, split_backward
from packed_gqa_backward_probe import compare, make_delta, tile_offsets, tiled_dq


@triton.jit
def add_query_tile(q, upstream, lse, delta, k, v, qp, kp, dim, batch, head,
                   acc_k, acc_v, length: tl.constexpr, q_strides: tl.constexpr,
                   up_strides: tl.constexpr, lse_scale: tl.constexpr, causal: tl.constexpr):
    query = tl.load(q + tile_offsets(batch, head, qp, dim, q_strides))
    grad = tl.load(upstream + tile_offsets(batch, head, qp, dim, up_strides))
    stats = (batch * 12 + head) * length + qp
    normalizer = tl.load(lse + stats) * lse_scale
    correction = tl.load(delta + stats)
    logits = tl.dot(query, tl.trans(k)) * (0.125 * 1.4426950408889634) - normalizer[:, None]
    if causal:
        logits = tl.where(qp[:, None] >= kp[None, :], logits, -float("inf"))
    prob = tl.exp2(logits)
    dp = tl.dot(grad, tl.trans(v))
    ds = (prob * (dp - correction[:, None])).to(tl.bfloat16)
    return tl.dot(tl.trans(ds), query, acc_k), tl.dot(tl.trans(prob.to(tl.bfloat16)), grad, acc_v)


@triton.jit
def head_dkv(q, k, v, upstream, lse, delta, dk_part, dv_part,
             length: tl.constexpr, q_strides: tl.constexpr, k_strides: tl.constexpr,
             v_strides: tl.constexpr, up_strides: tl.constexpr, lse_scale: tl.constexpr,
             qm: tl.constexpr, kn: tl.constexpr):
    tile, pair = tl.program_id(0), tl.program_id(1)
    batch, head = pair // 12, pair % 12
    kv = head // 4
    first = tile * kn
    kp = first + tl.arange(0, kn)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, kp, dim, k_strides))
    val = tl.load(v + tile_offsets(batch, kv, kp, dim, v_strides))
    acc_k = tl.zeros((kn, 64), dtype=tl.float32)
    acc_v = tl.zeros((kn, 64), dtype=tl.float32)
    relative = tl.arange(0, qm)
    for start in tl.static_range(0, kn, qm):
        acc_k, acc_v = add_query_tile(q, upstream, lse, delta, key, val, first + start + relative,
                                      kp, dim, batch, head, acc_k, acc_v, length, q_strides,
                                      up_strides, lse_scale, True)
    for start in range(first + kn, length, qm):
        acc_k, acc_v = add_query_tile(q, upstream, lse, delta, key, val, start + relative,
                                      kp, dim, batch, head, acc_k, acc_v, length, q_strides,
                                      up_strides, lse_scale, False)
    scratch = (((batch * 3 + kv) * length + kp) * 4 + head % 4) * 64
    tl.store(dk_part + scratch[:, None] + dim[None, :], acc_k)
    tl.store(dv_part + scratch[:, None] + dim[None, :], acc_v)


@triton.jit
def sum_heads(dk_part, dv_part, dk, dv, size: tl.constexpr, length: tl.constexpr,
              k_strides: tl.constexpr, v_strides: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, dim = index // 64, index % 64
    scratch = row * 256 + dim
    dk_sum = tl.full((block,), 0, tl.float32)
    dv_sum = tl.full((block,), 0, tl.float32)
    for h in tl.static_range(4):
        dk_sum += tl.load(dk_part + scratch + h * 64, index < size, 0)
        dv_sum += tl.load(dv_part + scratch + h * 64, index < size, 0)
    batch, kv, pos = row // (length * 3), row // length % 3, row % length
    out_k = batch * k_strides[0] + kv * k_strides[1] + pos * k_strides[2] + dim
    out_v = batch * v_strides[0] + kv * v_strides[1] + pos * v_strides[2] + dim
    tl.store(dk + out_k, dk_sum * .125, index < size)
    tl.store(dv + out_v, dv_sum, index < size)


def probe(batch, library):
    length, width = 1024, 64
    q = torch.randn(batch, 12, length, width, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 3, length, width, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(batch, length, 2, 3, width, device="cuda", dtype=torch.bfloat16)
    v = projection[:, :, 1].transpose(1, 2)
    grad = sequence_major(torch.randn_like(q))
    out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
    natural = torch.logsumexp(q[0, 0, -1].float() @ k[0, 0].float().T * .125, dim=0)
    if abs(float(lse[0, -1] - natural)) > .01:
        raise ValueError("Unexpected AOTriton LSE scale")
    inputs = tuple(x.float().requires_grad_() for x in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
    fp32 = torch.autograd.grad(reference, inputs, grad.float())
    del inputs, reference

    def original():
        return split_backward(library, q, k, v, out, grad, lse, .125)

    def scratch():
        return (torch.empty_like(lse), *(torch.empty(q.shape, dtype=torch.float32, device=q.device)
                                         for _ in range(2)))

    def preprocess(delta):
        make_delta[(length // 32, batch * 12)](
            out, grad, delta, length, width, out.stride(), grad.stride(), 32, num_warps=4,
        )

    def kv_pass(config, room, dk, dv):
        qm, kn, waves, mfma = config
        delta, partial_k, partial_v = room
        head_dkv[(length // kn, batch * 12)](
            q, k, v, grad, lse, delta, partial_k, partial_v, length, q.stride(), k.stride(),
            v.stride(), grad.stride(), math.log2(math.e), qm, kn,
            num_warps=waves, num_stages=2, matrix_instr_nonkdim=mfma,
        )
        sum_heads[(triton.cdiv(k.numel(), 1024),)](partial_k, partial_v, dk, dv, k.numel(), length,
                                                   dk.stride(), dv.stride(), 1024, num_warps=4)

    def query_pass(delta, dq):
        tiled_dq[(length // 32, batch * 3)](
            q, k, v, grad, lse, delta, dq, length, width, math.log2(math.e),
            q.stride(), k.stride(), v.stride(), grad.stride(), dq.stride(),
            128, 32, True, num_warps=4, num_stages=2, matrix_instr_nonkdim=32,
        )

    room = scratch()
    preprocess(room[0])
    dq, dk, dv = map(torch.empty_like, (q, k, v))
    configs = ((32, 32, 4, 16), (32, 64, 4, 16), (64, 64, 4, 16), (64, 64, 4, 32),
               (64, 128, 4, 32), (64, 128, 8, 32), (128, 128, 8, 32))
    rows = []
    for cfg in configs:
        try:
            rows.append(dict(config=cfg, us=time_operator(lambda: kv_pass(cfg, room, dk, dv))))
        except triton.OutOfResources:
            rows.append(dict(config=cfg, us=None))
    best = min((row for row in rows if row["us"] is not None), key=lambda row: row["us"])

    def candidate():
        buffers = scratch()
        dq, dk, dv = map(torch.empty_like, (q, k, v))
        preprocess(buffers[0])
        query_pass(buffers[0], dq)
        kv_pass(best["config"], buffers, dk, dv)
        return dq, dk, dv

    errors = compare(fp32, candidate())
    if max(errors) > .01 or not all(map(math.isfinite, errors)):
        raise ValueError(f"Split-head backward differs from FP32: {errors}")
    return dict(batch=batch, kv_times=rows, kv_best=best, aotriton_us=time_operator(original),
                split_head_us=time_operator(candidate), dq_us=time_operator(lambda: query_pass(room[0], dq)),
                fp32_relative_l2=errors, aotriton_fp32_relative_l2=compare(fp32, original()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--batch", type=int, nargs="+", default=(32, 8))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    records = []
    for batch in args.batch:
        report = probe(batch, library)
        records.append(report)
        print(json.dumps(report, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

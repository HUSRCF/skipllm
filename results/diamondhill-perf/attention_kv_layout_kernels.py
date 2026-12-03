"""Experimental Wave64 key/value gradient layouts used by the exact-tile probe."""

import triton
from triton import language as tl

from native_reader_wave64_attention import attention_tile, tile_offsets


@triton.jit
def probability_gradient(upstream, value, scores_t: tl.constexpr, dp_t: tl.constexpr):
    product = tl.dot(value, tl.trans(upstream)) if dp_t else tl.dot(upstream, tl.trans(value))
    return tl.trans(product) if dp_t != scores_t else product


@triton.jit
def apply_value_gradient(probabilities, upstream, accumulated, scores_t: tl.constexpr, output_t: tl.constexpr):
    p = probabilities.to(tl.bfloat16)
    if output_t:
        av = tl.dot(tl.trans(upstream), tl.trans(p) if scores_t else p, accumulated)
    else:
        av = tl.dot(p if scores_t else tl.trans(p), upstream, accumulated)
    return av


@triton.jit
def dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
              start, keypos, q_s: tl.constexpr, u_s: tl.constexpr, mask: tl.constexpr,
              key_columns: tl.constexpr = 32, compute_dk: tl.constexpr = True,
              compute_dv: tl.constexpr = True, transpose_scores: tl.constexpr = False,
              transpose_ak: tl.constexpr = False, transpose_av: tl.constexpr = False, issue: tl.constexpr = 0,
              transpose_dp: tl.constexpr = None):
    qpos = start + tl.arange(0, 64)
    dim = tl.arange(0, 64)
    q_tile = tl.load(q + tile_offsets(batch, head, qpos, dim, q_s))
    grad = tl.load(upstream + tile_offsets(batch, head, qpos, dim, u_s))
    idx = (batch * 12 + head) * 1024 + qpos
    lse2 = tl.load(lse + idx) * 1.4426950408889634
    dp_layout: tl.constexpr = transpose_scores if transpose_dp is None else transpose_dp
    if compute_dk and issue & 1:
        dp = probability_gradient(grad, value, transpose_scores, dp_layout)
    if transpose_scores:
        qk = tl.full((key_columns, 64), 0., tl.float32)
        if mask:
            qk = tl.where(qpos[None, :] >= keypos[:, None], qk, -float("inf"))
        qk = tl.dot(key, tl.trans(q_tile), qk)
        probabilities = tl.exp2((.125 * 1.44269504089) * qk - lse2[None, :])
    else:
        qk = tl.full((64, key_columns), 0., tl.float32)
        if mask:
            qk = tl.where(qpos[:, None] >= keypos[None, :], qk, -float("inf"))
        qk = tl.dot(q_tile, tl.trans(key), qk)
        probabilities = tl.exp2((.125 * 1.44269504089) * qk - lse2[:, None])
    if compute_dv and not issue & 2:
        av = apply_value_gradient(probabilities, grad, av, transpose_scores, transpose_av)
    if compute_dk:
        delta_tile = tl.load(delta + idx)
        if not issue & 1:
            dp = probability_gradient(grad, value, transpose_scores, dp_layout)
        correction = delta_tile[None, :] if transpose_scores else delta_tile[:, None]
        ds = (probabilities * (dp - correction)).to(tl.bfloat16)
        if transpose_ak:
            ak = tl.dot(tl.trans(q_tile), tl.trans(ds) if transpose_scores else ds, ak)
        else:
            ak = tl.dot(ds if transpose_scores else tl.trans(ds), q_tile, ak)
    if compute_dv and issue & 2:
        av = apply_value_gradient(probabilities, grad, av, transpose_scores, transpose_av)
    return ak, av


@triton.jit
def serial_heads_dkv(q, k, v, upstream, lse, delta, dk, dv, q_s: tl.constexpr,
                     k_s: tl.constexpr, v_s: tl.constexpr, u_s: tl.constexpr,
                     dk_s: tl.constexpr, dv_s: tl.constexpr, group: tl.constexpr,
                     single_loop: tl.constexpr, key_columns: tl.constexpr = 32,
                     head_unroll: tl.constexpr = 1, compute_dk: tl.constexpr = True,
                     compute_dv: tl.constexpr = True, transpose_scores: tl.constexpr = False,
                     transpose_outputs: tl.constexpr = False, issue: tl.constexpr = 0,
                     transpose_dp: tl.constexpr = None, mixed_outputs: tl.constexpr = 0):
    tl.static_assert(64 % key_columns == 0, "The key tile must fit within a 64-token query tile")
    tile, pair = attention_tile(1024 // key_columns, group, False)
    batch, kv = pair // 3, pair % 3
    start_key = tile * key_columns
    keypos = start_key + tl.arange(0, key_columns)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, keypos, dim, k_s))
    value = tl.load(v + tile_offsets(batch, kv, keypos, dim, v_s)) if compute_dk else None
    transpose_ak: tl.constexpr = transpose_outputs or (mixed_outputs & 1) != 0
    transpose_av: tl.constexpr = transpose_outputs or (mixed_outputs & 2) != 0
    ak_shape: tl.constexpr = (64, key_columns) if transpose_ak else (key_columns, 64)
    av_shape: tl.constexpr = (64, key_columns) if transpose_av else (key_columns, 64)
    ak = tl.full(ak_shape, 0., tl.float32)
    av = tl.full(av_shape, 0., tl.float32)
    diagonal = (start_key // 64) * 64
    for head_offset in tl.range(4, loop_unroll_factor=head_unroll):
        head = kv * 4 + head_offset
        # The installed kernel visits all full tiles, then the diagonal tile,
        # separately for each query head. Retain its FP32 accumulation order.
        if single_loop:
            for index in range(diagonal + 64, 1088, 64):
                at_diagonal = index == 1024
                start = tl.where(at_diagonal, diagonal, index)
                ak, av = dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
                                   start, keypos, q_s, u_s, True, key_columns, compute_dk, compute_dv,
                                   transpose_scores, transpose_ak, transpose_av, issue, transpose_dp)
        else:
            for start in range(diagonal + 64, 1024, 64):
                ak, av = dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
                                   start, keypos, q_s, u_s, False, key_columns, compute_dk, compute_dv,
                                   transpose_scores, transpose_ak, transpose_av, issue, transpose_dp)
            ak, av = dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
                               diagonal, keypos, q_s, u_s, True, key_columns, compute_dk, compute_dv,
                               transpose_scores, transpose_ak, transpose_av, issue, transpose_dp)
    if compute_dk:
        tl.store(dk + tile_offsets(batch, kv, keypos, dim, dk_s), (tl.trans(ak) if transpose_ak else ak) * .125)
    if compute_dv:
        tl.store(dv + tile_offsets(batch, kv, keypos, dim, dv_s), tl.trans(av) if transpose_av else av)

"""Keep batched attention KV accumulators in MFMA layout across query tiles."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDMFMALayout
from triton.experimental.gluon.language.amd.cdna3 import mfma

from attention_gluon_kv_probe import matrix_offsets, read_matrix


@gluon.jit
def pack(first, second):
    return gl.join(first, second).permute(2, 0, 1)


@gluon.jit
def unpack(paired, result_layout: gl.constexpr):
    return gl.split(gl.convert_layout(paired, result_layout).permute(1, 2, 0))


@gluon.jit
def update_pair(q, upstream, lse, delta, paired_memory, acc, batch, head, start_query, start_key,
                q_s: gl.constexpr, u_s: gl.constexpr, memory: gl.constexpr,
                score_layout: gl.constexpr, grad_layout: gl.constexpr, result_layout: gl.constexpr,
                mask: gl.constexpr):
    q_tile = read_matrix(q, batch, head, start_query, 64, q_s, memory, True)
    upstream_tile = read_matrix(upstream, batch, head, start_query, 64, u_s, memory, True)
    pos = start_query + gl.arange(0, 64, layout=gl.SliceLayout(1, memory))
    idx = (batch * 12 + head) * 1024 + pos
    normalizer = gl.load(lse + idx) * 1.4426950408889634
    correction = gl.load(delta + idx)
    zeros = gl.full((64, 32), 0., gl.float32, memory)
    if mask:
        key_pos = start_key + gl.arange(0, 32, layout=gl.SliceLayout(0, memory))
        start_score = gl.where(pos[:, None] >= key_pos[None, :], zeros, -float("inf"))
    else:
        start_score = zeros
    paired_query = pack(q_tile, upstream_tile)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, score_layout, 4)
    scores = mfma(gl.convert_layout(paired_query, dot_a), paired_memory,
                  gl.convert_layout(pack(start_score, zeros), score_layout))
    qk, dp = unpack(scores, result_layout)
    # Keep score scaling, BF16 casts, and the per-head accumulation in their original order.
    normalizer = gl.convert_layout(normalizer, gl.SliceLayout(1, qk.type.layout))
    correction = gl.convert_layout(correction, gl.SliceLayout(1, qk.type.layout))
    p = gl.exp2((.125 * 1.44269504089) * qk - normalizer[:, None])
    ds = (p * (dp - correction[:, None])).to(gl.bfloat16)
    values = pack(ds, p.to(gl.bfloat16)).permute(0, 2, 1)
    gradient_a: gl.constexpr = gl.DotOperandLayout(0, grad_layout, 4)
    gradient_b: gl.constexpr = gl.DotOperandLayout(1, grad_layout, 4)
    return mfma(gl.convert_layout(values, gradient_a), gl.convert_layout(paired_query, gradient_b), acc)


@gluon.jit
def persistent_pair(q, k, v, upstream, lse, delta, dk, dv, q_s: gl.constexpr, k_s: gl.constexpr,
                    v_s: gl.constexpr, u_s: gl.constexpr, dk_s: gl.constexpr, dv_s: gl.constexpr,
                    group: gl.constexpr, single_loop: gl.constexpr, waves: gl.constexpr,
                    score_waves: gl.constexpr, grad_waves: gl.constexpr):
    linear = gl.program_id(1) * 32 + gl.program_id(0)
    sample = linear // (32 * group) * group + linear % group
    start_key = linear // group % 32 * 32
    diagonal = start_key // 64 * 64
    batch, kv_head = sample // 3, sample % 3
    memory: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [waves, 1], [1, 0])
    result_layout: gl.constexpr = gl.BlockedLayout([2, 1, 8], [1, 8, 8], [1, waves, 1], [2, 1, 0])
    score: gl.constexpr = AMDMFMALayout(2, [32, 32, 8], True, [score_waves[0], score_waves[1], score_waves[2]])
    gradient: gl.constexpr = AMDMFMALayout(2, [32, 32, 8], True, [grad_waves[0], grad_waves[1], grad_waves[2]])
    key = read_matrix(k, batch, kv_head, start_key, 32, k_s, memory, True)
    value = read_matrix(v, batch, kv_head, start_key, 32, v_s, memory, True)
    score_b: gl.constexpr = gl.DotOperandLayout(1, score, 4)
    paired_memory = gl.convert_layout(pack(key, value).permute(0, 2, 1), score_b)
    accum = gl.full((2, 32, 64), 0., gl.float32, gradient)
    for offset in range(4):
        head = kv_head * 4 + offset
        if single_loop:
            for index in range(diagonal + 64, 1088, 64):
                start = gl.where(index == 1024, diagonal, index)
                accum = update_pair(q, upstream, lse, delta, paired_memory, accum, batch, head, start, start_key,
                                    q_s, u_s, memory, score, gradient, result_layout, True)
        else:
            for start in range(diagonal + 64, 1024, 64):
                accum = update_pair(q, upstream, lse, delta, paired_memory, accum, batch, head, start, start_key,
                                    q_s, u_s, memory, score, gradient, result_layout, False)
            accum = update_pair(q, upstream, lse, delta, paired_memory, accum, batch, head, diagonal, start_key,
                                q_s, u_s, memory, score, gradient, result_layout, True)
    key_grad, value_grad = unpack(accum, result_layout)
    layout: gl.constexpr = key_grad.type.layout
    gl.store(dk + matrix_offsets(batch, kv_head, start_key, 32, dk_s, layout), key_grad * .125)
    gl.store(dv + matrix_offsets(batch, kv_head, start_key, 32, dv_s, layout), value_grad)

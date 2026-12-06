"""Packed BF16 causal attention backward tiles for gfx90a."""

import math

import torch
import triton
from triton import language as tl


# Batch size to (workgroup batch/head pairs, single cyclic loop).
SERIAL_KV_SCHEDULE = {32: (32, False), 48: (16, True), 56: (8, True), 64: (32, False)}


@triton.jit
def tile_offsets(batch, head, positions, channels, strides: tl.constexpr):
    rows = batch * strides[0] + head * strides[1] + positions * strides[2]
    return rows[:, None] + channels[None, :]


@triton.jit
def attention_tile(tiles: tl.constexpr, pair_group: tl.constexpr, reverse: tl.constexpr):
    tile, pair = tl.program_id(0), tl.program_id(1)
    if pair_group > 1:
        program = pair * tiles + tile
        pair = (program // (tiles * pair_group)) * pair_group + program % pair_group
        tile = (program // pair_group) % tiles
    if reverse:
        tile = tiles - 1 - tile
    return tile, pair


@triton.jit
def make_delta(out, upstream, delta, length: tl.constexpr, width: tl.constexpr,
               out_s: tl.constexpr, up_s: tl.constexpr, rows: tl.constexpr, order: tl.constexpr = 0):
    if order == 0:
        tile, pair = tl.program_id(0), tl.program_id(1)
    elif order == 1:
        tile, pair = tl.program_id(1), tl.program_id(0)
    else:
        program = tl.program_id(0)
        pair = tl.program_id(1) * 12 + program % 12
        tile = program // 12
    batch, head = pair // 12, pair % 12
    position = tile * rows + tl.arange(0, rows)
    channel = tl.arange(0, width)
    y = tl.load(out + tile_offsets(batch, head, position, channel, out_s)).to(tl.float32)
    dy = tl.load(upstream + tile_offsets(batch, head, position, channel, up_s)).to(tl.float32)
    tl.store(delta + pair * length + position, tl.sum(y * dy, 1))


@triton.jit
def packed_dkv(q, k, v, upstream, lse, delta, dk, dv, query_accumulator,
               length: tl.constexpr, width: tl.constexpr, lse_scale: tl.constexpr,
               q_s: tl.constexpr, k_s: tl.constexpr, v_s: tl.constexpr, u_s: tl.constexpr,
               dk_s: tl.constexpr, dv_s: tl.constexpr, qm: tl.constexpr, kn: tl.constexpr,
               fuse_query: tl.constexpr, diagonal_mask_only: tl.constexpr = False,
               pair_group: tl.constexpr = 1, reverse_tiles: tl.constexpr = False):
    tile, pair = attention_tile(length // kn, pair_group, reverse_tiles)
    batch, kv = pair // 3, pair % 3
    keypos = tile * kn + tl.arange(0, kn)
    dim = tl.arange(0, width)
    key = tl.load(k + tile_offsets(batch, kv, keypos, dim, k_s))
    value = tl.load(v + tile_offsets(batch, kv, keypos, dim, v_s))
    base = tl.arange(0, qm)
    q_tokens: tl.constexpr = qm // 4
    tl.static_assert(length % kn == 0 and kn % q_tokens == 0,
                     "The dK/dV query tile must divide the key tile and sequence")
    head = kv * 4 + base // q_tokens
    stored_stats = (batch * 12 + head) * length
    acc_k = tl.zeros((kn, width), tl.float32)
    acc_v = tl.zeros((kn, width), tl.float32)
    for start in range(tile * kn, length, q_tokens):
        qpos = start + base % q_tokens
        query = tl.load(q + tile_offsets(batch, head, qpos, dim, q_s))
        grad = tl.load(upstream + tile_offsets(batch, head, qpos, dim, u_s))
        normalizer = tl.load(lse + stored_stats + qpos) * lse_scale
        scale_grad = tl.load(delta + stored_stats + qpos)
        logits = tl.dot(query, tl.trans(key)) * (0.125 * 1.4426950408889634)
        scores = logits - normalizer[:, None]
        if diagonal_mask_only:
            if start < (tile + 1) * kn:
                scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
        else:
            scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
        prob = tl.exp2(scores)
        dp = tl.dot(grad, tl.trans(value))
        ds = (prob * (dp - scale_grad[:, None])).to(tl.bfloat16)
        acc_k = tl.dot(tl.trans(ds), query, acc_k)
        acc_v = tl.dot(tl.trans(prob.to(tl.bfloat16)), grad, acc_v)
        if fuse_query:
            partial = tl.dot(ds, key) * 0.125
            tl.atomic_add(query_accumulator + tile_offsets(batch, head, qpos, dim, q_s), partial, sem="relaxed")
    tl.store(dk + tile_offsets(batch, kv, keypos, dim, dk_s), acc_k * 0.125)
    tl.store(dv + tile_offsets(batch, kv, keypos, dim, dv_s), acc_v)


@triton.jit
def tiled_dq(q, k, v, upstream, lse, delta, dq,
             length: tl.constexpr, width: tl.constexpr, lse_scale: tl.constexpr,
             q_s: tl.constexpr, k_s: tl.constexpr, v_s: tl.constexpr, u_s: tl.constexpr,
             dq_s: tl.constexpr, qm: tl.constexpr, kn: tl.constexpr, pack_heads: tl.constexpr,
             diagonal_mask_only: tl.constexpr = False, dk_acc=None, dv_acc=None,
             kv_bands: tl.constexpr = 0, pair_group: tl.constexpr = 1,
             reverse_tiles: tl.constexpr = False, rope_cos=None, rope_sin=None,
             rope_first_fma: tl.constexpr = False):
    query_tokens: tl.constexpr = qm // 4 if pack_heads else qm
    tile, pair = attention_tile(length // query_tokens, pair_group, reverse_tiles)
    index = tl.arange(0, qm)
    if pack_heads:
        batch, kv = pair // 3, pair % 3
        head = 4 * kv + index // query_tokens
        qpos = tile * query_tokens + index % query_tokens
    else:
        batch, head = pair // 12, pair % 12
        kv = head // 4
        qpos = tile * query_tokens + index
    dim = tl.arange(0, width)
    query = tl.load(q + tile_offsets(batch, head, qpos, dim, q_s))
    grad = tl.load(upstream + tile_offsets(batch, head, qpos, dim, u_s))
    stat_pos = (batch * 12 + head) * length + qpos
    normalizer = tl.load(lse + stat_pos) * lse_scale
    scale_grad = tl.load(delta + stat_pos)
    accumulator = tl.zeros((qm, width), tl.float32)
    for start in range(0, (tile + 1) * query_tokens, kn):
        keypos = start + tl.arange(0, kn)
        key = tl.load(k + tile_offsets(batch, kv, keypos, dim, k_s))
        value = tl.load(v + tile_offsets(batch, kv, keypos, dim, v_s))
        logits = tl.dot(query, tl.trans(key)) * (0.125 * 1.4426950408889634)
        scores = logits - normalizer[:, None]
        if diagonal_mask_only:
            if start + kn > tile * query_tokens:
                scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
        else:
            scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
        prob = tl.exp2(scores)
        dp = tl.dot(grad, tl.trans(value))
        ds = (prob * (dp - scale_grad[:, None])).to(tl.bfloat16)
        accumulator = tl.dot(ds, key, accumulator)
        if kv_bands:
            band = tile // (length // (query_tokens * kv_bands))
            offset = ((batch * 3 + kv) * kv_bands + band) * length * width
            address = offset + keypos[:, None] * width + dim[None, :]
            tl.atomic_add(dk_acc + address, tl.dot(tl.trans(ds), query), sem="relaxed")
            tl.atomic_add(dv_acc + address, tl.dot(tl.trans(prob.to(tl.bfloat16)), grad), sem="relaxed")
    gradient = accumulator * 0.125
    if rope_cos is not None:
        # The unfused path stores the rotated gradient in BF16 before the
        # FP32 multiply/adds in Inductor's RoPE backward. Retain that cast.
        half: tl.constexpr = width // 2
        rounded = gradient.to(tl.bfloat16).to(tl.float32)
        first, second = tl.split(rounded.reshape(qm, 2, half).permute(0, 2, 1))
        phases = qpos[:, None] * half + tl.arange(0, half)[None, :]
        c = tl.load(rope_cos + phases).to(tl.float32)
        s = tl.load(rope_sin + phases).to(tl.float32)
        if rope_first_fma:
            da = tl.fma(second, s, first * c)
            db = tl.fma(second, c, (-first) * s)
        else:
            da = second * s + first * c
            db = second * c + (-first) * s
        gradient = tl.join(da, db).permute(0, 2, 1).reshape(qm, width)
    tl.store(dq + tile_offsets(batch, head, qpos, dim, dq_s), gradient)


@triton.jit
def dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
              start, keypos, q_s: tl.constexpr, u_s: tl.constexpr, mask: tl.constexpr,
              query_rows: tl.constexpr = 64, pair_mma: tl.constexpr = 0):
    qpos = start + tl.arange(0, query_rows)
    dim = tl.arange(0, 64)
    q_tile = tl.load(q + tile_offsets(batch, head, qpos, dim, q_s))
    grad = tl.load(upstream + tile_offsets(batch, head, qpos, dim, u_s))
    idx = (batch * 12 + head) * 1024 + qpos
    lse2 = tl.load(lse + idx) * 1.4426950408889634
    delta_tile = tl.load(delta + idx)
    qk = tl.full((query_rows, 32), 0., tl.float32)
    if mask:
        qk = tl.where(qpos[:, None] >= keypos[None, :], qk, -float("inf"))
    if pair_mma & 1:
        queries = tl.join(q_tile, grad).permute(2, 0, 1)
        memory = tl.join(key, value).permute(2, 1, 0)
        scores = tl.dot(queries, memory, tl.join(qk, tl.full((query_rows, 32), 0., tl.float32)).permute(2, 0, 1))
        qk, dp = tl.split(scores.permute(1, 2, 0))
    else:
        qk = tl.dot(q_tile, tl.trans(key), qk)
    probabilities = tl.exp2((.125 * 1.44269504089) * qk - lse2[:, None])
    p = probabilities.to(tl.bfloat16)
    if not pair_mma & 2:
        av = tl.dot(tl.trans(p), grad, av)
    if not pair_mma & 1:
        dp = tl.dot(grad, tl.trans(value))
    ds = (probabilities * (dp - delta_tile[:, None])).to(tl.bfloat16)
    if pair_mma & 2:
        coefficients = tl.join(ds, p).permute(2, 1, 0)
        inputs = tl.join(q_tile, grad).permute(2, 0, 1)
        kv_grads = tl.dot(coefficients, inputs, tl.join(ak, av).permute(2, 0, 1))
        ak, av = tl.split(kv_grads.permute(1, 2, 0))
    else:
        ak = tl.dot(tl.trans(ds), q_tile, ak)
    return ak, av


@triton.jit
def serial_heads_dkv(q, k, v, upstream, lse, delta, dk, dv, q_s: tl.constexpr,
                     k_s: tl.constexpr, v_s: tl.constexpr, u_s: tl.constexpr,
                     dk_s: tl.constexpr, dv_s: tl.constexpr, group: tl.constexpr,
                     single_loop: tl.constexpr, pair_mma: tl.constexpr = 0, accumulate: tl.constexpr = False):
    tile, pair = attention_tile(32, group, False)
    batch, kv = pair // 3, pair % 3
    start_key = tile * 32
    keypos = start_key + tl.arange(0, 32)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, keypos, dim, k_s))
    value = tl.load(v + tile_offsets(batch, kv, keypos, dim, v_s))
    ak = tl.full((32, 64), 0., tl.float32)
    av = tl.full((32, 64), 0., tl.float32)
    diagonal = (start_key // 64) * 64
    for head_offset in range(4):
        head = kv * 4 + head_offset
        # The installed kernel visits all full tiles, then the diagonal tile,
        # separately for each query head. Retain its FP32 accumulation order.
        if single_loop:
            for index in range(diagonal + 64, 1088, 64):
                at_diagonal = index == 1024
                start = tl.where(at_diagonal, diagonal, index)
                ak, av = dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
                                   start, keypos, q_s, u_s, True, pair_mma=pair_mma)
        else:
            for start in range(diagonal + 64, 1024, 64):
                ak, av = dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
                                   start, keypos, q_s, u_s, False, pair_mma=pair_mma)
            ak, av = dkv_block(q, upstream, lse, delta, key, value, ak, av, batch, head,
                               diagonal, keypos, q_s, u_s, True, pair_mma=pair_mma)
    dk_slot = dk + tile_offsets(batch, kv, keypos, dim, dk_s)
    dv_slot = dv + tile_offsets(batch, kv, keypos, dim, dv_s)
    ak = ak * .125
    if accumulate:
        # Each Reader contribution was rounded before the BF16 gradient addition.
        ak = tl.load(dk_slot).to(tl.float32) + ak.to(tl.bfloat16).to(tl.float32)
        av = tl.load(dv_slot).to(tl.float32) + av.to(tl.bfloat16).to(tl.float32)
    tl.store(dk_slot, ak)
    tl.store(dv_slot, av)


@triton.jit
def dq_step(query, grad, norm, delta, k, v, batch, kv, start, qpos, acc,
            ks: tl.constexpr, vs: tl.constexpr, kn: tl.constexpr, mask: tl.constexpr):
    keypos = start + tl.arange(0, kn)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, keypos, dim, ks))
    value = tl.load(v + tile_offsets(batch, kv, keypos, dim, vs))
    logits = tl.dot(query, tl.trans(key)) * (0.125 * 1.4426950408889634)
    scores = logits - norm[:, None]
    if mask:
        scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
    prob = tl.exp2(scores)
    dp = tl.dot(grad, tl.trans(value))
    ds = (prob * (dp - delta[:, None])).to(tl.bfloat16)
    return tl.dot(ds, key, acc)


@triton.jit
def split_query(q, k, v, upstream, lse, delta, dq, cos, sin, qs: tl.constexpr, ks: tl.constexpr,
                vs: tl.constexpr, us: tl.constexpr, dqs: tl.constexpr, qm: tl.constexpr, kn: tl.constexpr,
                order: tl.constexpr, stages: tl.constexpr, out=None, os: tl.constexpr = None):
    tokens: tl.constexpr = qm // 4
    tile, pair = attention_tile(1024 // tokens, order, True)
    batch, kv = pair // 3, pair % 3
    index = tl.arange(0, qm)
    head = 4 * kv + index // tokens
    qpos = tile * tokens + index % tokens
    dim = tl.arange(0, 64)
    query = tl.load(q + tile_offsets(batch, head, qpos, dim, qs))
    grad = tl.load(upstream + tile_offsets(batch, head, qpos, dim, us))
    stat_pos = (batch * 12 + head) * 1024 + qpos
    norm = tl.load(lse + stat_pos) * 1.4426950408889634
    if out is None:
        scale_grad = tl.load(delta + stat_pos)
    else:
        output = tl.load(out + tile_offsets(batch, head, qpos, dim, os)).to(tl.float32)
        scale_grad = tl.sum(output * grad.to(tl.float32), 1)
        tl.store(delta + stat_pos, scale_grad)
    accumulator = tl.zeros((qm, 64), tl.float32)
    # For the selected tile sizes every query row fits in one causal diagonal tile.
    diagonal = tile * tokens // kn * kn
    for start in tl.range(0, diagonal, kn, num_stages=stages):
        accumulator = dq_step(query, grad, norm, scale_grad, k, v, batch, kv, start, qpos, accumulator,
                              ks, vs, kn, False)
    accumulator = dq_step(query, grad, norm, scale_grad, k, v, batch, kv, diagonal, qpos, accumulator,
                          ks, vs, kn, True)
    rounded = (accumulator * .125).to(tl.bfloat16).to(tl.float32)
    first, second = tl.split(rounded.reshape(qm, 2, 32).permute(0, 2, 1))
    phases = qpos[:, None] * 32 + tl.arange(0, 32)[None, :]
    c = tl.load(cos + phases).to(tl.float32)
    s = tl.load(sin + phases).to(tl.float32)
    da = second * s + first * c
    db = second * c + (-first) * s
    gradient = tl.join(da, db).permute(0, 2, 1).reshape(qm, 64)
    tl.store(dq + tile_offsets(batch, head, qpos, dim, dqs), gradient)


def packed_backward(q, k, v, out, upstream, lse, *, pipeline=True, side_stream=None, serial_kv=False,
                    query_rope=None, rope_first_fma=False, split_query_mask=False, fuse_query_delta=False,
                    schedule_delta=False, submit_kv=None, prepare_kv=None):
    """Dispatch tiled gradients for dense 12Q/3KV, T=1024, head width 64."""
    batch = q.size(0)
    if serial_kv and batch not in SERIAL_KV_SCHEDULE:
        raise ValueError("No serial-head dK/dV schedule is configured for this microbatch")
    split_mask = split_query_mask and serial_kv and pipeline and query_rope is not None and not rope_first_fma
    if fuse_query_delta and (not split_mask or side_stream is not None):
        raise ValueError("Fused delta requires split-mask dQ followed by dK/dV on the same stream")
    if schedule_delta and (fuse_query_delta or batch not in (32, 48)):
        raise ValueError("The standalone delta schedule supports B32 and B48 with a separate dQ kernel")
    if submit_kv is not None and side_stream is not None:
        raise ValueError("Use either the per-call side stream or the shared-bank gradient queue")
    if prepare_kv is not None and (submit_kv is None or fuse_query_delta):
        raise ValueError("An early KV event requires a submission queue and standalone delta")
    if upstream.stride(-1) != 1:
        upstream = upstream.contiguous()
    length, width = 1024, 64
    lse_scale = math.log2(math.e)
    delta = torch.empty_like(lse)
    if query_rope is None:
        dq, dk, dv = map(torch.empty_like, (q, k, v))
        cos = sin = None
    else:
        cos, sin = query_rope
        dq = q.new_empty((batch, length, 12, width)).transpose(1, 2)
        dk, dv = map(torch.empty_like, (k, v))
    if not fuse_query_delta:
        rows = 64 if schedule_delta and batch == 48 else 32
        grid = (12 * (length // rows), batch) if schedule_delta else (length // rows, batch * 12)
        make_delta[grid](out, upstream, delta, length, width, out.stride(), upstream.stride(), rows,
                         2 if schedule_delta else 0, num_warps=4)
    common = q, k, v, upstream, lse, delta
    strides = q.stride(), k.stride(), v.stride(), upstream.stride()
    query_rows, query_mfma, query_pack, query_active = (64, 32, 1, 3) if pipeline else (128, 16, 2, 2)
    stages = 1 if pipeline else 2
    # Start longer causal tiles first and spread them across independent KV groups.
    group = 16 if pipeline and batch in (32, 48) else 1
    if serial_kv and pipeline:
        group = min(16, SERIAL_KV_SCHEDULE[batch][0])
    if batch == 8:
        query_rows, query_mfma, query_pack, query_active = 64, 16, 2, 2

    def launch_kv(key_gradient=dk, value_gradient=dv, *, accumulate=False):
        if serial_kv:
            serial_heads_dkv[(32, batch * 3)](
                *common, key_gradient, value_gradient, *strides, key_gradient.stride(), value_gradient.stride(),
                *SERIAL_KV_SCHEDULE[batch], accumulate=accumulate,
                num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2,
            )
            return
        if accumulate:
            raise ValueError("Fused KV accumulation requires the serial-head kernel")
        packed_dkv[(length // 32, batch * 3)](
            *common, key_gradient, value_gradient, None, length, width, lse_scale,
            *strides, key_gradient.stride(), value_gradient.stride(),
            64, 32, False, True, pair_group=group, num_warps=2, num_stages=stages, matrix_instr_nonkdim=32,
            kpack=1, waves_per_eu=2,
        )

    kv_ready = prepare_kv(common) if prepare_kv is not None else None
    if side_stream is not None:
        primary = torch.cuda.current_stream(q.device)
        side_stream.wait_stream(primary)
        with torch.cuda.stream(side_stream):
            launch_kv()
    if split_mask:
        split_query[(length // 32, batch * 3)](
            *common, dq, cos, sin, *strides, dq.stride(), 128, 32, group, 1, num_warps=4,
            num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=3,
            out=out if fuse_query_delta else None, os=out.stride() if fuse_query_delta else None,
        )
    else:
        tiled_dq[(length // (query_rows // 4), batch * 3)](
            *common, dq, length, width, lse_scale, *strides, dq.stride(), query_rows, 32, True, True,
            pair_group=group, reverse_tiles=group > 1, rope_cos=cos, rope_sin=sin, rope_first_fma=rope_first_fma,
            num_warps=2, num_stages=stages, matrix_instr_nonkdim=query_mfma, kpack=query_pack,
            waves_per_eu=query_active,
        )
    if submit_kv is not None:
        if kv_ready is None:
            dk, dv = submit_kv(launch_kv, common, dk, dv)
        else:
            dk, dv = submit_kv(launch_kv, common, dk, dv, ready=kv_ready)
    elif side_stream is None:
        launch_kv()
    else:
        primary.wait_stream(side_stream)
    return dq, dk, dv

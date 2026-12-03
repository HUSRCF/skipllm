"""Measure sharing causal attention scores between the query and KV gradient passes."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_wave64_attention import attention_tile, make_delta, packed_backward, tile_offsets


# Sixteen query blocks of 64 tokens, with two additional key tiles per block.
SCORE_TILES = 272


@triton.jit
def prepare(q, k, v, up, lse, delta, p, ds, q_s: tl.constexpr, k_s: tl.constexpr,
            v_s: tl.constexpr, u_s: tl.constexpr):
    pair = tl.program_id(1)
    batch, head = pair // 12, pair % 12
    kv = head // 4
    slot = tl.program_id(0)
    # Tile i starts at i * (i + 1) and has 2 * (i + 1) entries.
    query_tile = ((tl.sqrt(1. + 4. * slot) - 1.) * .5).to(tl.int32)
    key_tile = slot - query_tile * (query_tile + 1)
    qi = tl.arange(0, 64)
    ki = tl.arange(0, 32)
    qpos = query_tile * 64 + qi
    kpos = key_tile * 32 + ki
    channels = tl.arange(0, 64)
    query = tl.load(q + tile_offsets(batch, head, qpos, channels, q_s))
    key = tl.load(k + tile_offsets(batch, kv, kpos, channels, k_s))
    value = tl.load(v + tile_offsets(batch, kv, kpos, channels, v_s))
    grad = tl.load(up + tile_offsets(batch, head, qpos, channels, u_s))
    normalization = tl.load(lse + pair * 1024 + qpos) * 1.4426950408889634
    correction = tl.load(delta + pair * 1024 + qpos)
    scores = tl.where(qpos[:, None] >= kpos[None, :], 0., -float("inf"))
    scores = tl.dot(query, tl.trans(key), scores)
    p_value = tl.exp2((.125 * 1.44269504089) * scores - normalization[:, None])
    dp = tl.dot(grad, tl.trans(value))
    ds_value = p_value * (dp - correction[:, None])
    offset = (pair * 272 + slot) * 2048 + qi[:, None] * 32 + ki[None, :]
    tl.store(p + offset, p_value)
    tl.store(ds + offset, ds_value)


@triton.jit
def query_gradient(ds, k, dq, k_s: tl.constexpr, dq_s: tl.constexpr, group: tl.constexpr):
    tile, pair = attention_tile(64, group, True)
    batch, kv = pair // 3, pair % 3
    row = tl.arange(0, 64)
    head = 4 * kv + row // 16
    qpos = tile * 16 + row % 16
    query_tile = tile // 4
    query_in_tile = qpos % 64
    col = tl.arange(0, 32)
    channels = tl.arange(0, 64)
    acc = tl.full((64, 64), 0., tl.float32)
    offset = ((batch * 12 + head) * 272 + query_tile * (query_tile + 1)) * 2048 + query_in_tile * 32
    for key_tile in range(0, (tile + 2) // 2):
        ds_tile = tl.load(ds + offset[:, None] + key_tile * 2048 + col[None, :])
        key = tl.load(k + tile_offsets(batch, kv, key_tile * 32 + col, channels, k_s))
        acc = tl.dot(ds_tile, key, acc)
    tl.store(dq + tile_offsets(batch, head, qpos, channels, dq_s), acc * .125)


@triton.jit
def key_value_gradient(p, ds, q, up, dk, dv, q_s: tl.constexpr, u_s: tl.constexpr,
                       dk_s: tl.constexpr, dv_s: tl.constexpr, group: tl.constexpr):
    key_tile, pair = attention_tile(32, group, False)
    batch, kv = pair // 3, pair % 3
    diag_tile = key_tile // 2
    row, col = tl.arange(0, 64), tl.arange(0, 32)
    acc_k = tl.full((32, 64), 0., tl.float32)
    acc_v = tl.full((32, 64), 0., tl.float32)
    for head_offset in range(4):
        head = 4 * kv + head_offset
        for sweep in range(diag_tile + 1, 17):
            query_tile = tl.where(sweep == 16, diag_tile, sweep)
            qpos = query_tile * 64 + row
            index = (batch * 12 + head) * 272 + query_tile * (query_tile + 1) + key_tile
            addresses = index * 2048 + row[:, None] * 32 + col[None, :]
            ds_tile = tl.load(ds + addresses)
            p_tile = tl.load(p + addresses)
            query = tl.load(q + tile_offsets(batch, head, qpos, row, q_s))
            grad = tl.load(up + tile_offsets(batch, head, qpos, row, u_s))
            acc_k = tl.dot(tl.trans(ds_tile), query, acc_k)
            acc_v = tl.dot(tl.trans(p_tile), grad, acc_v)
    key_positions = key_tile * 32 + col
    tl.store(dk + tile_offsets(batch, kv, key_positions, row, dk_s), acc_k * .125)
    tl.store(dv + tile_offsets(batch, kv, key_positions, row, dv_s), acc_v)


def build_scores(q, k, v, dy, out, lse, group):
    batch = q.size(0)
    delta = torch.empty_like(lse)
    p = q.new_empty((batch * 12, SCORE_TILES, 64, 32))
    ds = torch.empty_like(p)
    dq, dk, dv = map(torch.empty_like, (q, k, v))
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)
    prepare[(SCORE_TILES, batch * 12)](q, k, v, dy, lse, delta, p, ds, q.stride(), k.stride(), v.stride(),
                                       dy.stride(), num_warps=2, matrix_instr_nonkdim=32, kpack=1)
    query_gradient[(64, batch * 3)](ds, k, dq, k.stride(), dq.stride(), group,
                                    num_warps=2, matrix_instr_nonkdim=32, kpack=1)
    key_value_gradient[(32, batch * 3)](p, ds, q, dy, dk, dv, q.stride(), dy.stride(), dk.stride(),
                                        dv.stride(), group, num_warps=2, matrix_instr_nonkdim=32, kpack=1)
    return dq, dk, dv


def build_tensors(library, batch):
    q = torch.randn(batch, 12, 1024, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 3, 1024, 64, device="cuda", dtype=q.dtype)
    v = torch.randn(batch, 1024, 2, 3, 64, device="cuda", dtype=q.dtype)[:, :, 1].transpose(1, 2)
    dy = torch.randn(batch, 1024, 12, 64, device="cuda", dtype=q.dtype).transpose(1, 2)
    out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
    return q, k, v, dy, out, lse


def probe(library, batch):
    q, k, v, dy, out, lse = build_tensors(library, batch)

    def standard():
        return packed_backward(q, k, v, out, dy, lse, serial_kv=True)

    base_time = time_operator(standard)
    baseline = standard()
    rows = []
    for group in (4, 8, 16, 32):
        if batch * 3 % group:
            continue

        def shared():
            return build_scores(q, k, v, dy, out, lse, group)

        actual = shared()
        errors = [float((a.float() - b.float()).norm() / a.float().norm()) for a, b in zip(baseline, actual)]
        if not max(errors) < .006:
            raise ValueError(f"Score sharing changes the gradient: {errors}")
        rows.append(dict(group=group, us=time_operator(shared), relative_l2=errors,
                         bitwise=[torch.equal(a.view(torch.int16), b.view(torch.int16))
                                  for a, b in zip(baseline, actual)]))
    return dict(batch=batch, standard_us=base_time, scratch_mib=2 * batch * 12 * SCORE_TILES / 256,
                best=min(rows, key=lambda row: row["us"]), candidates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=(32, 48))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    result = []
    for batch in args.batches:
        row = probe(library, batch)
        result.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

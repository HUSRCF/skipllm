"""Sweep look-ahead reads for the ordered gfx90a attention KV gradients."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import (
    SERIAL_KV_SCHEDULE, attention_tile, make_delta, serial_heads_dkv, tile_offsets,
)
from shared_scores_attention_probe import build_tensors


@triton.jit
def query_inputs(q, upstream, batch, head, start, q_s: tl.constexpr, u_s: tl.constexpr,
                 cached: tl.constexpr, prefetch: tl.constexpr):
    positions = start + tl.arange(0, 64)
    channels = tl.arange(0, 64)
    query = tl.full((64, 64), 0., tl.bfloat16)
    gradient = tl.full((64, 64), 0., tl.bfloat16)
    if prefetch == 1 or prefetch == 3:
        query = tl.load(q + tile_offsets(batch, head, positions, channels, q_s), cache_modifier=cached)
    if prefetch == 2 or prefetch == 3:
        gradient = tl.load(upstream + tile_offsets(batch, head, positions, channels, u_s), cache_modifier=cached)
    return query, gradient


@triton.jit
def apply_query(q, upstream, lse, delta, key, value, acc_k, acc_v, query, gradient,
                batch, head, start, keypos, q_s: tl.constexpr, u_s: tl.constexpr,
                cached: tl.constexpr, prefetch: tl.constexpr, causal: tl.constexpr):
    positions = start + tl.arange(0, 64)
    channels = tl.arange(0, 64)
    if prefetch == 0 or prefetch == 2:
        query = tl.load(q + tile_offsets(batch, head, positions, channels, q_s), cache_modifier=cached)
    if prefetch == 0 or prefetch == 1:
        gradient = tl.load(upstream + tile_offsets(batch, head, positions, channels, u_s), cache_modifier=cached)
    stat_pos = (batch * 12 + head) * 1024 + positions
    lse2 = tl.load(lse + stat_pos) * 1.4426950408889634
    correction = tl.load(delta + stat_pos)
    score = tl.full((64, 32), 0., tl.float32)
    if causal:
        score = tl.where(positions[:, None] >= keypos[None, :], score, -float("inf"))
    score = tl.dot(query, tl.trans(key), score)
    prob = tl.exp2((.125 * 1.44269504089) * score - lse2[:, None])
    acc_v = tl.dot(tl.trans(prob.to(tl.bfloat16)), gradient, acc_v)
    dp = tl.dot(gradient, tl.trans(value))
    ds = (prob * (dp - correction[:, None])).to(tl.bfloat16)
    acc_k = tl.dot(tl.trans(ds), query, acc_k)
    return acc_k, acc_v


@triton.jit
def kv_with_prefetch(q, k, v, up, lse, delta, dk, dv, q_s: tl.constexpr,
                     k_s: tl.constexpr, v_s: tl.constexpr, u_s: tl.constexpr,
                     dk_s: tl.constexpr, dv_s: tl.constexpr, group: tl.constexpr,
                     cached: tl.constexpr, prefetch: tl.constexpr, kv_outer: tl.constexpr,
                     batch_size: tl.constexpr, unroll: tl.constexpr):
    tile, pair = attention_tile(32, group, False)
    if kv_outer:
        batch, kv_head = pair % batch_size, pair // batch_size
    else:
        batch, kv_head = pair // 3, pair % 3
    key_start = tile * 32
    diagonal = (key_start // 64) * 64
    keypos = key_start + tl.arange(0, 32)
    channels = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv_head, keypos, channels, k_s))
    value = tl.load(v + tile_offsets(batch, kv_head, keypos, channels, v_s))
    acc_k = tl.full((32, 64), 0., tl.float32)
    acc_v = tl.full((32, 64), 0., tl.float32)
    first = tl.where(diagonal == 960, diagonal, diagonal + 64)
    for head_offset in range(4):
        head = kv_head * 4 + head_offset
        query, gradient = query_inputs(q, up, batch, head, first, q_s, u_s, cached, prefetch)
        for start in tl.range(diagonal + 64, 1024, 64, loop_unroll_factor=unroll):
            # All full tiles precede the diagonal for this head. The last
            # prefetch wraps to that diagonal and never crosses the sequence.
            following = tl.where(start == 960, diagonal, start + 64)
            next_q, next_grad = query_inputs(q, up, batch, head, following, q_s, u_s, cached, prefetch)
            acc_k, acc_v = apply_query(q, up, lse, delta, key, value, acc_k, acc_v, query, gradient,
                                        batch, head, start, keypos, q_s, u_s, cached, prefetch, False)
            query, gradient = next_q, next_grad
        acc_k, acc_v = apply_query(q, up, lse, delta, key, value, acc_k, acc_v, query, gradient,
                                    batch, head, diagonal, keypos, q_s, u_s, cached, prefetch, True)
    tl.store(dk + tile_offsets(batch, kv_head, keypos, channels, dk_s), acc_k * .125)
    tl.store(dv + tile_offsets(batch, kv_head, keypos, channels, dv_s), acc_v)


def probe(library, batch):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)
    standard = tuple(map(torch.empty_like, (k, v)))
    candidate = tuple(map(torch.empty_like, standard))
    layout = tuple(t.stride() for t in (q, k, v, dy, *candidate))
    data = q, k, v, dy, lse, delta
    grid = 32, batch * 3
    group = SERIAL_KV_SCHEDULE[batch][0]
    defaults = dict(num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2)

    def baseline():
        return serial_heads_dkv[grid](*data, *standard, *layout, *SERIAL_KV_SCHEDULE[batch], **defaults)

    first = time_operator(baseline)
    configurations = [(cache, mode, False, 1, 2) for cache in ("", ".cg", ".ca")
                      for mode in (0, 1, 2, 3)]
    configurations.extend([(cache, mode, kv_outer, unroll, waves)
                           for cache, mode, kv_outer, unroll, waves in (
                               ("", 0, True, 1, 2), ("", 3, True, 1, 2), ("", 3, False, 2, 2),
                               ("", 3, False, 1, 1), ("", 3, False, 1, 3),
                           )])
    rows = []
    for cache, mode, kv_outer, unroll, waves in configurations:
        options = dict(defaults, waves_per_eu=waves)

        def trial():
            return kv_with_prefetch[grid](*data, *candidate, *layout, group, cache, mode, kv_outer,
                                           batch, unroll, **options)

        details = dict(cache=cache, prefetch=mode, kv_outer=kv_outer, unroll=unroll, waves=waves)
        try:
            kernel = trial()
        except (triton.CompilationError, triton.OutOfResources) as error:
            rows.append(dict(details, error=str(error)[-1400:]))
            continue
        bit_errors = [int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
                      for a, b in zip(standard, candidate)]
        rows.append(dict(details, us=time_operator(trial), mismatches=bit_errors,
                         regs=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared))
        print(json.dumps(rows[-1]), flush=True)
    last = time_operator(baseline)
    best = min((row for row in rows if not any(row.get("mismatches", (1,)))),
               key=lambda row: row["us"], default=None)
    return dict(batch=batch, baseline_us=[first, last], best_exact=best, trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(32, 48), required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    result = probe(library, args.batch)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

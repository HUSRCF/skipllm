"""Test a pipelined dK/dV loop while preserving the stock order of FP32 sums."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import (
    SERIAL_KV_SCHEDULE, attention_tile, dkv_block, make_delta, serial_heads_dkv, tile_offsets,
)
from shared_scores_attention_probe import build_tensors


@triton.jit
def flat_kv_loop(q, k, v, up, lse, delta, dk, dv, batch_size: tl.constexpr,
                 q_s: tl.constexpr, k_s: tl.constexpr, v_s: tl.constexpr, u_s: tl.constexpr,
                 dk_s: tl.constexpr, dv_s: tl.constexpr, group: tl.constexpr,
                 stages: tl.constexpr, unroll: tl.constexpr, kv_first: tl.constexpr):
    tile, pair = attention_tile(32, group, False)
    if kv_first:
        batch, kv = pair % batch_size, pair // batch_size
    else:
        batch, kv = pair // 3, pair % 3
    offset = tile * 32
    diagonal = (offset // 64) * 64
    pos = offset + tl.arange(0, 32)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, pos, dim, k_s))
    value = tl.load(v + tile_offsets(batch, kv, pos, dim, v_s))
    acc_k = tl.full((32, 64), 0., tl.float32)
    acc_v = tl.full((32, 64), 0., tl.float32)
    head = kv * 4
    next_tile = diagonal + 64
    for _ in tl.range(0, 4 * (16 - diagonal // 64), num_stages=stages, loop_unroll_factor=unroll):
        at_diagonal = next_tile == 1024
        query_start = tl.where(at_diagonal, diagonal, next_tile)
        acc_k, acc_v = dkv_block(q, up, lse, delta, key, value, acc_k, acc_v, batch,
                                  head, query_start, pos, q_s, u_s, True)
        head += at_diagonal.to(tl.int32)
        next_tile = tl.where(at_diagonal, diagonal + 64, next_tile + 64)
    tl.store(dk + tile_offsets(batch, kv, pos, dim, dk_s), acc_k * .125)
    tl.store(dv + tile_offsets(batch, kv, pos, dim, dv_s), acc_v)


def probe(library, batch):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)
    expected = tuple(map(torch.empty_like, (k, v)))
    output = tuple(map(torch.empty_like, expected))
    layout = tuple(t.stride() for t in (q, k, v, dy, *output))
    data = q, k, v, dy, lse, delta
    grid = 32, batch * 3

    def standard():
        return serial_heads_dkv[grid](*data, *expected, *layout, *SERIAL_KV_SCHEDULE[batch],
                                     num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1,
                                     waves_per_eu=2)

    standard_us = time_operator(standard)
    candidates = []
    groups = [group for group in (4, 8, 16, 32) if batch * 3 % group == 0]
    tiles = [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (3, 1)]
    configurations = [(16, stages, unroll, False) for stages, unroll in tiles]
    configurations.extend((group, stages, 1, True) for group in groups for stages in (1, 2))
    for group, stages, unroll, kv_first in configurations:
        def trial():
            return flat_kv_loop[grid](*data, *output, batch, *layout, group, stages, unroll, kv_first,
                                      num_warps=2, num_stages=stages, matrix_instr_nonkdim=32,
                                      kpack=1, waves_per_eu=2)

        config = dict(group=group, stages=stages, unroll=unroll, kv_first=kv_first)
        try:
            kernel = trial()
        except (triton.CompilationError, triton.OutOfResources) as error:
            candidates.append(dict(config, failure=type(error).__name__))
            continue
        exact = all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(expected, output))
        candidates.append(dict(config, exact=exact, us=time_operator(trial), regs=kernel.n_regs,
                               spills=kernel.n_spills, lds=kernel.metadata.shared))
    fastest = min((row for row in candidates if row.get("exact")), key=lambda row: row["us"], default=None)
    return dict(batch=batch, standard_us=standard_us, best=fastest, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", choices=tuple(SERIAL_KV_SCHEDULE), default=(32, 48))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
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

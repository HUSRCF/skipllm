"""Reuse each Q/dO read across more keys without reordering the dK/dV sums."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from attention_kv_layout_kernels import dkv_block
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_wave64_attention import (
    SERIAL_KV_SCHEDULE, attention_tile, make_delta, serial_heads_dkv, tile_offsets,
)
from shared_scores_attention_probe import build_tensors


@triton.jit
def step(q, up, lse, delta, key, value, ak, av, batch, head, start, keypos,
         qs: tl.constexpr, us: tl.constexpr, keys: tl.constexpr, causal: tl.constexpr,
         scores_t: tl.constexpr, output_t: tl.constexpr):
    return dkv_block(q, up, lse, delta, key, value, ak, av, batch, head, start, keypos,
                     qs, us, causal, keys, True, True, scores_t, output_t, output_t)


@triton.jit
def wide_keys(q, k, v, up, lse, delta, dk, dv,
              qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr, us: tl.constexpr,
              dks: tl.constexpr, dvs: tl.constexpr, keys: tl.constexpr,
              group: tl.constexpr, cyclic: tl.constexpr, scores_t: tl.constexpr, output_t: tl.constexpr):
    tile, pair = attention_tile(1024 // keys, group, False)
    batch, kv = pair // 3, pair % 3
    base = tile * keys
    # The 32-key reference uses one 64-query diagonal for both halves.
    diagonal = (base // 64) * 64
    keypos = base + tl.arange(0, keys)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, keypos, dim, ks))
    value = tl.load(v + tile_offsets(batch, kv, keypos, dim, vs))
    shape: tl.constexpr = (64, keys) if output_t else (keys, 64)
    ak = tl.full(shape, 0., tl.float32)
    av = tl.full(shape, 0., tl.float32)
    position = keypos[None, :] if output_t else keypos[:, None]
    lower = position < diagonal + 64
    for head_offset in range(4):
        head = kv * 4 + head_offset
        if keys == 128:
            # This query tile is fully visible to the lower half and must
            # precede its shared loop. The upper half visits it last.
            xk, xv = step(q, up, lse, delta, key, value, ak, av, batch, head,
                          diagonal + 64, keypos, qs, us, keys, False, scores_t, output_t)
            ak, av = tl.where(lower, xk, ak), tl.where(lower, xv, av)
        if cyclic and keys <= 64:
            for index in range(diagonal + 64, 1088, 64):
                start = tl.where(index == 1024, diagonal, index)
                ak, av = step(q, up, lse, delta, key, value, ak, av, batch, head,
                              start, keypos, qs, us, keys, True, scores_t, output_t)
        else:
            end_of_diagonal = diagonal + (128 if keys == 128 else 64)
            for start in range(end_of_diagonal, 1024, 64):
                ak, av = step(q, up, lse, delta, key, value, ak, av, batch, head,
                              start, keypos, qs, us, keys, False, scores_t, output_t)
            xk, xv = step(q, up, lse, delta, key, value, ak, av, batch, head,
                          diagonal, keypos, qs, us, keys, True, scores_t, output_t)
            if keys == 128:
                ak, av = tl.where(lower, xk, ak), tl.where(lower, xv, av)
                xk, xv = step(q, up, lse, delta, key, value, ak, av, batch, head,
                              diagonal + 64, keypos, qs, us, keys, True, scores_t, output_t)
                ak, av = tl.where(lower, ak, xk), tl.where(lower, av, xv)
            else:
                ak, av = xk, xv
    tl.store(dk + tile_offsets(batch, kv, keypos, dim, dks), (tl.trans(ak) if output_t else ak) * .125)
    tl.store(dv + tile_offsets(batch, kv, keypos, dim, dvs), tl.trans(av) if output_t else av)


def measure(library, batch, reverse, transpose, profile=None):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    expected = [torch.empty_like(k), torch.empty_like(v)]
    output = [torch.empty_like(k), torch.empty_like(v)]
    common = dict(num_stages=1, matrix_instr_nonkdim=32, kpack=1)
    native_group, single_loop = SERIAL_KV_SCHEDULE[batch]

    def prepare():
        make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)

    def standard():
        strides = tuple(t.stride() for t in (q, k, v, dy, *expected))
        return serial_heads_dkv[(32, batch * 3)](q, k, v, dy, lse, delta, *expected, *strides,
                                                native_group, single_loop, num_warps=2, waves_per_eu=2, **common)

    def candidate(keys, group, cyclic, warps, resident, scores_t, output_t):
        strides = tuple(t.stride() for t in (q, k, v, dy, *output))
        return wide_keys[(1024 // keys, batch * 3)](q, k, v, dy, lse, delta, *output, *strides, keys, group, cyclic,
                                                   scores_t, output_t, num_warps=warps,
                                                   waves_per_eu=resident, **common)

    def differences():
        return [int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16))) for a, b in zip(expected, output)]

    prepare()
    if profile is not None:
        if profile == "stock":
            launch = standard
        else:
            chosen = (128, native_group, 0, 8, 2, False, True)
            launch = lambda: candidate(*chosen)
        for _ in range(5):
            launch()
        torch.cuda.synchronize()
        return None
    control = time_operator(standard)
    layouts = ((False, True), (True, True), (True, False)) if transpose else ((False, False),)
    configs = [(keys, group, cycle, warps, resident, scores_t, output_t)
               for keys in (64, 128)
               for group in ((native_group,) if transpose else (8, 16))
               for cycle in ((int(single_loop),) if keys == 64 else (0,))
               for warps, resident in ((2, 2), (4, 2), (4, 3), (8, 2))
               for scores_t, output_t in layouts]
    candidates = []
    for config in configs[::-1] if reverse else configs:
        try:
            kernel = candidate(*config)
            result = dict(us=time_operator(lambda: candidate(*config)), mismatches=differences(),
                          vgpr=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared)
        except (triton.CompilationError, triton.OutOfResources) as error:
            result = dict(error=f"{type(error).__name__}: {str(error)[-300:]}")
        candidates.append(dict(config=config, **result))
        print(json.dumps(candidates[-1], allow_nan=False), flush=True)
    best = min((row for row in candidates if not any(row.get("mismatches", [1]))), key=lambda r: r["us"], default=None)
    after = time_operator(standard)
    checks = []
    if best:
        for name in ("peaked", "signed-zero"):
            if name == "peaked":
                q = q * 8
            else:
                dy = dy * 0
            out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
            prepare()
            standard()
            candidate(*best["config"])
            checks.append(dict(input=name, mismatches=differences()))
    return dict(batch=batch, baseline_us=[control, after],
                candidates=candidates, best=best, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--transpose", action="store_true")
    parser.add_argument("--profile", choices=("stock", "wide"))
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    if args.out is None and args.profile is None:
        parser.error("--out is required for a timing sweep")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    row = measure(library, args.rows // 1024, args.reverse, args.transpose, args.profile)
    if row is not None:
        args.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

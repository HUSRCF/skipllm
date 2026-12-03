"""Benchmark exact MFMA-lane packing for the repeated attention Q and dO reads."""

import argparse
import json
import re
from pathlib import Path

import torch
import triton
from triton import language as tl

from attention_gluon_kv_probe import gluon_kv
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv, split_query
from shared_scores_attention_probe import build_tensors


@triton.jit
def mfma_tile_offset(major, minor):
    return ((minor // 8 * 2 + major // 32) * 64 + minor % 8 // 4 * 32 + major % 32) * 4 + minor % 4


@triton.jit
def pack_query_tile(q, dy, score_q, score_dy, pull_q, pull_dy, qs: tl.constexpr, ys: tl.constexpr,
                    mode: tl.constexpr):
    tile, pair = tl.program_id(0), tl.program_id(1)
    batch, head = pair // 12, pair % 12
    element = tl.arange(0, 4096)
    row, channel = element // 64, element % 64
    position = tile * 64 + row
    query = tl.load(q + batch * qs[0] + head * qs[1] + position * qs[2] + channel)
    upstream = tl.load(dy + batch * ys[0] + head * ys[1] + position * ys[2] + channel)
    out_base = pair * 1024 * 64 + tile * 4096
    if mode & 1:
        offsets = out_base + mfma_tile_offset(row, channel)
        tl.store(score_q + offsets, query)
        tl.store(score_dy + offsets, upstream)
    if mode & 2:
        offsets = out_base + mfma_tile_offset(channel, row)
        tl.store(pull_q + offsets, query)
        tl.store(pull_dy + offsets, upstream)


def probe(library, batch, reverse, word_load):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    expected, output = (torch.empty_like(k), torch.empty_like(v)), (torch.empty_like(k), torch.empty_like(v))
    dq = torch.empty((batch, 1024, 12, 64), dtype=q.dtype, device=q.device).transpose(1, 2)
    phases = torch.randn((1024, 32), dtype=torch.float32, device=q.device)
    cos, sin = phases.cos().to(q.dtype), phases.sin().to(q.dtype)
    buffers = [torch.empty_like(q, memory_format=torch.contiguous_format) for _ in range(4)]
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    grid = (32, batch * 3)

    def inputs():
        return q, k, v, dy, lse, delta

    def layouts(destination):
        return tuple(t.stride() for t in (q, k, v, dy, *destination))

    def prepare():
        make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)

    def query():
        split_query[grid](*inputs(), dq, cos, sin, *layouts(output)[:4], dq.stride(), 128, 32,
                          min(16, group), 1, num_warps=4, num_stages=1, matrix_instr_nonkdim=32,
                          kpack=1, waves_per_eu=3)

    def stock():
        return serial_heads_dkv[grid](*inputs(), *expected, *layouts(expected), group, cyclic, num_warps=2,
                                      num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2)

    def pack(mode):
        if mode:
            pack_query_tile[(16, batch * 12)](q, dy, *buffers, q.stride(), dy.stride(), mode, num_warps=8)

    def candidate(mode, waves, resident, score_t, grad_t):
        return gluon_kv[grid](*inputs(), *output, *layouts(output), group, 64, waves, 8, score_t, grad_t,
                              cyclic, 0, True, mode, *buffers, word_load, num_warps=waves,
                              num_stages=1, waves_per_eu=resident)

    def differences():
        return [int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16))) for a, b in zip(expected, output)]

    def full(reference):
        prepare()
        query()
        reference()

    prepare()
    before = time_operator(stock)
    full_before = time_operator(lambda: full(stock))
    setups = [(mode, waves, resident, score_t, grad_t) for mode in (0, 1, 2, 3)
              for waves, resident in ((1, 2), (2, 2), (2, 3), (4, 2))
              for score_t, grad_t in ((True, True), (False, True))]
    if word_load:
        setups = [(mode, waves, resident, True, True) for mode in (1, 2, 3)
                  for waves, resident in ((1, 2), (2, 2), (2, 3), (4, 2))]
    candidates = []
    for config in setups[::-1] if reverse else setups:
        mode, *_ = config

        def run():
            pack(mode)
            candidate(*config)

        try:
            pack(mode)
            kernel = candidate(*config)
            asm = kernel.asm.get("amdgcn", "")
            record = dict(mismatches=differences(), packed_us=time_operator(run),
                          kernel_us=time_operator(lambda: candidate(*config)),
                          regs=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared,
                          buffer_loads={kind: len(re.findall(r"\bbuffer_load_" + kind + r"\b", asm))
                                        for kind in ("ushort", "dword", "dwordx2", "dwordx4")})
        except (triton.CompilationError, triton.OutOfResources) as error:
            record = dict(error=f"{type(error).__name__}: {str(error)[:1500]}")
        candidates.append(dict(config=config, **record))
        print(json.dumps(candidates[-1], allow_nan=False), flush=True)

    after = time_operator(stock)
    full_after = time_operator(lambda: full(stock))
    winner = min((row for row in candidates if row["config"][0] and not any(row.get("mismatches", [1]))),
                 key=lambda row: row["packed_us"], default=None)
    checks = []
    if winner:
        config = winner["config"]

        def chosen():
            pack(config[0])
            candidate(*config)

        winner["full_backward_us"] = time_operator(lambda: full(chosen))
        for name in ("sharp", "signed-zero"):
            if name == "sharp":
                q = q * 8
            else:
                dy = dy * 0
            out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
            prepare()
            stock()
            chosen()
            checks.append(dict(input=name, mismatches=differences()))
    return dict(batch=batch, word_load=word_load, baseline_us=[before, after], full_baseline_us=[full_before, full_after],
                candidates=candidates, best_exact_packed=winner, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--word-load", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    row = probe(library, args.rows // 1024, args.reverse, args.word_load)
    args.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Skip the fully masked half of the causal diagonal in the ordered dK/dV kernel."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_wave64_attention import (
    SERIAL_KV_SCHEDULE, attention_tile, dkv_block, make_delta, serial_heads_dkv, tile_offsets,
)
from shared_scores_attention_probe import build_tensors


@triton.jit
def half_diagonal_dkv(q, k, v, up, lse, delta, dk, dv, qs: tl.constexpr, ks: tl.constexpr,
                      vs: tl.constexpr, us: tl.constexpr, dks: tl.constexpr, dvs: tl.constexpr,
                      group: tl.constexpr, cyclic: tl.constexpr, parity: tl.constexpr):
    if parity >= 0:
        sub_tile, pair = attention_tile(16, group, False)
        tile = 2 * sub_tile + parity
        half: tl.constexpr = parity == 1
    else:
        tile, pair = attention_tile(32, group, False)
        half = tile % 2 != 0
    batch, kv = pair // 3, pair % 3
    key_start = tile * 32
    positions = key_start + tl.arange(0, 32)
    channels = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, positions, channels, ks))
    value = tl.load(v + tile_offsets(batch, kv, positions, channels, vs))
    ak = tl.full((32, 64), 0., tl.float32)
    av = tl.full((32, 64), 0., tl.float32)
    diagonal = key_start // 64 * 64
    for offset in range(4):
        head = kv * 4 + offset
        if cyclic:
            for index in range(diagonal + 64, 1088, 64):
                end = index == 1024
                if end & half:
                    ak, av = dkv_block(q, up, lse, delta, key, value, ak, av, batch, head,
                                       diagonal + 32, positions, qs, us, True, 32)
                else:
                    start = tl.where(end, diagonal, index)
                    ak, av = dkv_block(q, up, lse, delta, key, value, ak, av, batch, head,
                                       start, positions, qs, us, True)
        else:
            for index in range(diagonal + 64, 1024, 64):
                ak, av = dkv_block(q, up, lse, delta, key, value, ak, av, batch, head,
                                   index, positions, qs, us, False)
            if half:
                ak, av = dkv_block(q, up, lse, delta, key, value, ak, av, batch, head,
                                   diagonal + 32, positions, qs, us, True, 32)
            else:
                ak, av = dkv_block(q, up, lse, delta, key, value, ak, av, batch, head,
                                   diagonal, positions, qs, us, True)
    tl.store(dk + tile_offsets(batch, kv, positions, channels, dks), ak * .125)
    tl.store(dv + tile_offsets(batch, kv, positions, channels, dvs), av)


def measure(library, batch, partitioned):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    grad_expected = tuple(map(torch.empty_like, (k, v)))
    grad_actual = tuple(map(torch.empty_like, (k, v)))
    config = dict(num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2)
    grid = 32, batch * 3
    stride = tuple(item.stride() for item in (q, k, v, dy, *grad_actual))

    def prepare():
        make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)

    def baseline():
        return serial_heads_dkv[grid](q, k, v, dy, lse, delta, *grad_expected, *stride,
                                      *SERIAL_KV_SCHEDULE[batch], **config)

    def candidate(group, cyclic):
        if partitioned:
            return tuple(half_diagonal_dkv[(16, batch * 3)](
                q, k, v, dy, lse, delta, *grad_actual, *stride, group, cyclic, parity, **config,
            ) for parity in (0, 1))
        return half_diagonal_dkv[grid](q, k, v, dy, lse, delta, *grad_actual, *stride,
                                        group, cyclic, -1, **config),

    def count_errors():
        return [int((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
                for a, b in zip(grad_expected, grad_actual, strict=True)]

    prepare()
    before = time_operator(baseline)
    trials = []
    for group in (8, 16, 32):
        if batch * 3 % group:
            continue
        for cyclic in (False, True):
            kernels = candidate(group, cyclic)
            trials.append({"group": group, "cyclic": cyclic,
                           "us": time_operator(lambda: candidate(group, cyclic)),
                           "bit_mismatches": count_errors(), "registers": [kernel.n_regs for kernel in kernels],
                           "spills": [kernel.n_spills for kernel in kernels],
                           "lds_bytes": [kernel.metadata.shared for kernel in kernels]})
    after = time_operator(baseline)
    exact = [row for row in trials if not any(row["bit_mismatches"])]
    best = min(exact, key=lambda row: row["us"]) if exact else None
    checks = []
    if best:
        for name, query, gradient in (("peaked", q * 8, dy), ("signed_zero_gradient", q, dy * 0)):
            q, dy = query, gradient
            out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
            prepare()
            baseline()
            candidate(best["group"], best["cyclic"])
            checks.append({"input": name, "bit_mismatches": count_errors()})
    return {"batch": batch, "partitioned": partitioned, "baseline_us": [before, after], "candidates": trials,
            "best_exact_random": best, "additional_checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partitioned", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    report = []
    for batch in (32, 48):
        row = measure(library, batch, args.partitioned)
        report.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

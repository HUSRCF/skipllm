"""Test whether independent dK and dV tiles repay recomputing attention scores."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from attention_delta_probe import HEAD_MAJOR, KEY_MAJOR, SEQUENCE_MAJOR, VALUE_INTERLEAVED, compile_gfx90a
from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_gpu_availability import check_timing_gpu
from native_reader_wave64_attention import (
    SERIAL_KV_SCHEDULE, attention_tile, make_delta, serial_heads_dkv, tile_offsets,
)
from shared_scores_attention_probe import build_tensors


@triton.jit
def gradient_tile(q, upstream, lse, delta, key, value, acc, batch, head, start, keypos,
                  q_s: tl.constexpr, u_s: tl.constexpr, mask: tl.constexpr, key_gradient: tl.constexpr):
    qpos = start + tl.arange(0, 64)
    dim = tl.arange(0, 64)
    query = tl.load(q + tile_offsets(batch, head, qpos, dim, q_s))
    grad = tl.load(upstream + tile_offsets(batch, head, qpos, dim, u_s))
    idx = (batch * 12 + head) * 1024 + qpos
    lse2 = tl.load(lse + idx) * 1.4426950408889634
    scores = tl.full((64, 32), 0., tl.float32)
    if mask:
        scores = tl.where(qpos[:, None] >= keypos[None, :], scores, -float("inf"))
    scores = tl.dot(query, tl.trans(key), scores)
    p = tl.exp2((.125 * 1.44269504089) * scores - lse2[:, None])
    if key_gradient:
        dp = tl.dot(grad, tl.trans(value))
        ds = (p * (dp - tl.load(delta + idx)[:, None])).to(tl.bfloat16)
        return tl.dot(tl.trans(ds), query, acc)
    return tl.dot(tl.trans(p.to(tl.bfloat16)), grad, acc)


@triton.jit
def one_gradient(q, k, v, upstream, lse, delta, output, q_s: tl.constexpr, k_s: tl.constexpr,
                 v_s: tl.constexpr, u_s: tl.constexpr, output_s: tl.constexpr, group: tl.constexpr,
                 single_loop: tl.constexpr, key_gradient: tl.constexpr, accumulate: tl.constexpr):
    tile, pair = attention_tile(32, group, False)
    batch, kv = pair // 3, pair % 3
    start_key = tile * 32
    keypos = start_key + tl.arange(0, 32)
    dim = tl.arange(0, 64)
    key = tl.load(k + tile_offsets(batch, kv, keypos, dim, k_s))
    value = None
    if key_gradient:
        value = tl.load(v + tile_offsets(batch, kv, keypos, dim, v_s))
    acc = tl.full((32, 64), 0., tl.float32)
    diagonal = (start_key // 64) * 64
    for head_offset in range(4):
        head = kv * 4 + head_offset
        if single_loop:
            for index in range(diagonal + 64, 1088, 64):
                start = tl.where(index == 1024, diagonal, index)
                acc = gradient_tile(q, upstream, lse, delta, key, value, acc, batch, head,
                                    start, keypos, q_s, u_s, True, key_gradient)
        else:
            for start in range(diagonal + 64, 1024, 64):
                acc = gradient_tile(q, upstream, lse, delta, key, value, acc, batch, head,
                                    start, keypos, q_s, u_s, False, key_gradient)
            acc = gradient_tile(q, upstream, lse, delta, key, value, acc, batch, head,
                                diagonal, keypos, q_s, u_s, True, key_gradient)
    slot = output + tile_offsets(batch, kv, keypos, dim, output_s)
    if key_gradient:
        acc = acc * .125
    if accumulate:
        acc = tl.load(slot).to(tl.float32) + acc.to(tl.bfloat16).to(tl.float32)
    tl.store(slot, acc)


CONFIGS = ((2, 2), (2, 3), (4, 2), (4, 3))


def launch_options(waves, occupancy):
    return dict(num_warps=waves, waves_per_eu=occupancy, num_stages=1, matrix_instr_nonkdim=32, kpack=1)


def offline():
    reports = []
    value_output = (3 * 1024 * 64, 64, 3 * 64, 1)
    for batch in (32, 48):
        group, cyclic = SERIAL_KV_SCHEDULE[batch]
        constants = dict(q_s=HEAD_MAJOR, k_s=KEY_MAJOR, v_s=VALUE_INTERLEAVED, u_s=SEQUENCE_MAJOR,
                         group=group, single_loop=cyclic, accumulate=True)
        stock = compile_gfx90a(serial_heads_dkv, {**constants, "dk_s": KEY_MAJOR, "dv_s": value_output,
                                                "pair_mma": 0}, {"lse", "delta"}, launch_options(2, 2))
        outputs = []
        for key_gradient, output_s in ((True, KEY_MAJOR), (False, value_output)):
            for options in CONFIGS:
                resources = compile_gfx90a(one_gradient, {**constants, "output_s": output_s,
                                           "key_gradient": key_gradient}, {"lse", "delta"}, launch_options(*options))
                outputs.append(dict(key_gradient=key_gradient, config=options, **resources))
        reports.append(dict(batch=batch, stock=stock, outputs=outputs))
    return reports


def benchmark(library, batch, reverse):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)
    grid = 32, batch * 3
    data = q, k, v, dy, lse, delta
    layout = tuple(t.stride() for t in (q, k, v, dy))
    schedule = SERIAL_KV_SCHEDULE[batch]
    initial = torch.randn_like(k), torch.randn_like(v)
    control = tuple(t.clone() for t in initial)
    trial = tuple(t.clone() for t in initial)

    def combined(accumulate=True):
        return serial_heads_dkv[grid](*data, *control, *layout, *(t.stride() for t in control),
                                     *schedule, accumulate=accumulate, **launch_options(2, 2))

    def separate(key, options, accumulate=True):
        output = trial[0 if key else 1]
        return one_gradient[grid](*data, output, *layout, output.stride(), *schedule, key,
                                  accumulate, **launch_options(*options))

    def mismatch(key):
        a, b = [t[0 if key else 1].view(torch.int16) for t in (control, trial)]
        return int(torch.count_nonzero(a != b))

    measured = []
    selected = {}
    for key in (True, False):
        exact = []
        for options in CONFIGS:
            combined(False)
            kernel = separate(key, options, False)
            fresh_diff = mismatch(key)
            for a, b, start in zip(control, trial, initial, strict=True):
                a.copy_(start)
                b.copy_(start)
            for _ in range(3):
                combined()
                separate(key, options)
            accumulated_diff = mismatch(key)
            row = dict(config=options, fresh_mismatches=fresh_diff, accumulated_mismatches=accumulated_diff,
                       us=time_operator(lambda: separate(key, options)), registers=kernel.n_regs,
                       spills=kernel.n_spills, lds_bytes=kernel.metadata.shared)
            exact.append(row)
        valid = [row for row in exact if row["fresh_mismatches"] == row["accumulated_mismatches"] == 0]
        measured.append(dict(key_gradient=key, candidates=exact))
        if valid:
            selected[key] = min(valid, key=lambda row: row["us"])["config"]

    report = dict(batch=batch, tuning=measured, stock_us=time_operator(combined))
    if len(selected) != 2:
        return report

    def both():
        separate(True, selected[True])
        separate(False, selected[False])

    paired = dict(combined=[], separate=[])
    order = ("separate", "combined") if reverse else ("combined", "separate")
    for mode in (*order, *order[::-1]):
        paired[mode].append(time_operator(combined if mode == "combined" else both))
    report.update(paired_us=paired, selected={"key": selected[True], "value": selected[False]})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152))
    parser.add_argument("--library", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.offline:
        report = offline()
    else:
        if args.rows is None or args.library is None:
            parser.error("Supply --rows and --library for a GPU run")
        check_timing_gpu()
        torch.manual_seed(379)
        library = load_library(args.library)
        setup_forward(library)
        report = benchmark(library, args.rows // 1024, args.reverse)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

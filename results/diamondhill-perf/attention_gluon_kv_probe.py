"""Compare explicit MFMA layouts for ordered BF16 attention KV gradients."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDMFMALayout
from triton.experimental.gluon.language.amd.cdna3 import buffer_load, mfma

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv
from shared_scores_attention_probe import build_tensors


@gluon.jit
def matrix_offsets(batch, head, first, rows: gl.constexpr, strides: gl.constexpr, layout: gl.constexpr):
    position = first + gl.arange(0, rows, layout=gl.SliceLayout(1, layout))
    channel = gl.arange(0, 64, layout=gl.SliceLayout(0, layout))
    return (batch * strides[0] + head * strides[1] + position[:, None] * strides[2] + channel[None, :])


@gluon.jit
def read_matrix(source, batch, head, first, rows: gl.constexpr, strides: gl.constexpr,
                layout: gl.constexpr, use_buffer: gl.constexpr):
    if use_buffer:
        base = source + batch * strides[0] + head * strides[1] + first * strides[2]
        values = buffer_load(base, matrix_offsets(0, 0, 0, rows, strides, layout))
    else:
        values = gl.load(source + matrix_offsets(batch, head, first, rows, strides, layout))
    return values


@gluon.jit
def read_packed_operand(source, batch, head, first, layout: gl.constexpr, score: gl.constexpr,
                        word_load: gl.constexpr, waves: gl.constexpr):
    tile = (batch * 12 + head) * 1024 * 64 + first * 64
    if word_load:
        word_layout: gl.constexpr = (gl.BlockedLayout([1, 1], [32, 2], [waves, 1], [0, 1])
                                     if score else gl.BlockedLayout([1, 1], [2, 32], [1, waves], [1, 0]))
        row = gl.arange(0, 64 if score else 16, layout=gl.SliceLayout(1, word_layout))[:, None]
        col = gl.arange(0, 16 if score else 64, layout=gl.SliceLayout(0, word_layout))[None, :]
        major = row if score else col
        quartet = col if score else row
        offset = (quartet // 2 * 2 + major // 32) * 64 + quartet % 2 * 32 + major % 32
        source_word = (source + tile).to(gl.pointer_type(gl.uint64))
        packed_word = buffer_load(source_word, offset)
        a = packed_word.to(gl.uint16).to(gl.bfloat16, bitcast=True)
        b = (packed_word >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        c = (packed_word >> 32).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        d = (packed_word >> 48).to(gl.uint16).to(gl.bfloat16, bitcast=True)
        joined = gl.join(gl.join(a, b), gl.join(c, d)).permute(0, 1, 3, 2)
        values = (joined if score else joined.permute(0, 2, 3, 1)).reshape(64, 64)
        result = gl.convert_layout(values, layout)
    else:
        row = gl.arange(0, 64, layout=gl.SliceLayout(1, layout))[:, None]
        col = gl.arange(0, 64, layout=gl.SliceLayout(0, layout))[None, :]
        major = row if score else col
        minor = col if score else row
        # Groups of four BF16 values, with 32 rows/channels and two K groups per wave.
        offset = ((minor // 8 * 2 + major // 32) * 64 + minor % 8 // 4 * 32 + major % 32) * 4 + minor % 4
        result = buffer_load(source + tile, offset)
    return result


@gluon.jit
def ordered_block(q, up, lse, delta, batch, head, first, key_start, key, value, ak, av,
                  q_s: gl.constexpr, u_s: gl.constexpr, rows: gl.constexpr, causal: gl.constexpr,
                  memory: gl.constexpr, score_memory: gl.constexpr, grad_memory: gl.constexpr,
                  score_layout: gl.constexpr, kv_layout: gl.constexpr, direct: gl.constexpr,
                  use_buffer: gl.constexpr, packed: gl.constexpr = 0,
                  score_q=None, score_up=None, pull_q=None, pull_up=None,
                  word_load: gl.constexpr = False, waves: gl.constexpr = 2):
    score_a: gl.constexpr = gl.DotOperandLayout(0, score_layout, 4)
    grad_a: gl.constexpr = gl.DotOperandLayout(0, kv_layout, 4)
    grad_b: gl.constexpr = gl.DotOperandLayout(1, kv_layout, 4)
    if direct != 3 and packed != 3:
        query = read_matrix(q, batch, head, first, rows, q_s, memory, use_buffer)
        dy = read_matrix(up, batch, head, first, rows, u_s, memory, use_buffer)
    qpos = first + gl.arange(0, rows, layout=gl.SliceLayout(1, score_layout))
    index = (batch * 12 + head) * 1024 + qpos
    lse2 = gl.load(lse + index) * 1.4426950408889634
    correction = gl.load(delta + index)
    zeros = gl.full((rows, 32), 0.0, gl.float32, score_layout)
    initial = zeros
    if causal:
        kpos = key_start + gl.arange(0, 32, layout=gl.SliceLayout(0, score_layout))
        initial = gl.where(qpos[:, None] >= kpos[None, :], zeros, -float("inf"))
    if packed & 1:
        score_query = read_packed_operand(score_q, batch, head, first, score_a, True, word_load, waves)
    elif direct == 1 or direct == 3:
        score_query = read_matrix(q, batch, head, first, rows, q_s, score_memory, use_buffer)
    else:
        score_query = query
    qk = mfma(gl.convert_layout(score_query, score_a), key, initial)
    probability = gl.exp2((.125 * 1.44269504089) * qk - lse2[:, None])
    if packed & 2:
        value_grad = read_packed_operand(pull_up, batch, head, first, grad_b, False, word_load, waves)
    elif direct == 2 or direct == 3:
        value_grad = read_matrix(up, batch, head, first, rows, u_s, grad_memory, use_buffer)
    else:
        value_grad = dy
    av = mfma(gl.convert_layout(probability.to(gl.bfloat16).permute(1, 0), grad_a),
              gl.convert_layout(value_grad, grad_b), av)
    if packed & 1:
        score_grad = read_packed_operand(score_up, batch, head, first, score_a, True, word_load, waves)
    elif direct == 1 or direct == 3:
        score_grad = read_matrix(up, batch, head, first, rows, u_s, score_memory, use_buffer)
    else:
        score_grad = dy
    dp = mfma(gl.convert_layout(score_grad, score_a), value, zeros)
    ds = (probability * (dp - correction[:, None])).to(gl.bfloat16)
    if packed & 2:
        key_grad = read_packed_operand(pull_q, batch, head, first, grad_b, False, word_load, waves)
    elif direct == 2 or direct == 3:
        key_grad = read_matrix(q, batch, head, first, rows, q_s, grad_memory, use_buffer)
    else:
        key_grad = query
    ak = mfma(gl.convert_layout(ds.permute(1, 0), grad_a), gl.convert_layout(key_grad, grad_b), ak)
    return ak, av


@gluon.jit
def gluon_kv(q, k, v, up, lse, delta, dk, dv, q_s: gl.constexpr, k_s: gl.constexpr,
             v_s: gl.constexpr, u_s: gl.constexpr, dk_s: gl.constexpr, dv_s: gl.constexpr,
             group: gl.constexpr, rows: gl.constexpr, waves: gl.constexpr, read_width: gl.constexpr,
             score_t: gl.constexpr, grad_t: gl.constexpr, cyclic: gl.constexpr, direct: gl.constexpr,
             use_buffer: gl.constexpr, packed: gl.constexpr = 0,
             score_q=None, score_up=None, pull_q=None, pull_up=None, word_load: gl.constexpr = False):
    gl.static_assert(not packed or rows == 64, "Packed query inputs require a 64-token tile")
    program = gl.program_id(1) * 32 + gl.program_id(0)
    pair = (program // (32 * group)) * group + program % group
    tile = (program // group) % 32
    batch, kv_head = pair // 3, pair % 3
    key_start = tile * 32
    diagonal = (key_start // 64) * 64
    memory: gl.constexpr = gl.BlockedLayout([1, read_width], [read_width, 64 // read_width], [waves, 1], [1, 0])
    score_memory: gl.constexpr = gl.BlockedLayout([1, 4], [32, 2], [waves, 1], [0, 1])
    grad_memory: gl.constexpr = gl.BlockedLayout([4, 1], [2, 32], [1, waves], [1, 0])
    score_layout: gl.constexpr = AMDMFMALayout(2, [32, 32, 8], score_t, [waves, 1])
    kv_layout: gl.constexpr = AMDMFMALayout(2, [32, 32, 8], grad_t, [1, waves])
    score_b: gl.constexpr = gl.DotOperandLayout(1, score_layout, 4)
    key_memory: gl.constexpr = gl.BlockedLayout([1, 4], [32, 2], [1, waves], [0, 1]) if direct else memory
    key = read_matrix(k, batch, kv_head, key_start, 32, k_s, key_memory, use_buffer)
    value = read_matrix(v, batch, kv_head, key_start, 32, v_s, key_memory, use_buffer)
    key = gl.convert_layout(key.permute(1, 0), score_b)
    value = gl.convert_layout(value.permute(1, 0), score_b)
    ak = gl.full((32, 64), 0.0, gl.float32, kv_layout)
    av = gl.full((32, 64), 0.0, gl.float32, kv_layout)
    for head_offset in range(4):
        head = kv_head * 4 + head_offset
        if cyclic:
            for index in range(diagonal + 64, 1024 + 64, rows):
                first = gl.where(index >= 1024, diagonal + index - 1024, index)
                ak, av = ordered_block(q, up, lse, delta, batch, head, first, key_start, key, value, ak, av,
                                       q_s, u_s, rows, True, memory, score_memory, grad_memory,
                                       score_layout, kv_layout, direct, use_buffer, packed,
                                       score_q, score_up, pull_q, pull_up, word_load, waves)
        else:
            for first in range(diagonal + 64, 1024, rows):
                ak, av = ordered_block(q, up, lse, delta, batch, head, first, key_start, key, value, ak, av,
                                       q_s, u_s, rows, False, memory, score_memory, grad_memory,
                                       score_layout, kv_layout, direct, use_buffer, packed,
                                       score_q, score_up, pull_q, pull_up, word_load, waves)
            for tail in gl.static_range(64 // rows):
                first = diagonal + tail * rows
                ak, av = ordered_block(q, up, lse, delta, batch, head, first, key_start, key, value, ak, av,
                                       q_s, u_s, rows, True, memory, score_memory, grad_memory,
                                       score_layout, kv_layout, direct, use_buffer, packed,
                                       score_q, score_up, pull_q, pull_up, word_load, waves)
    gl.store(dk + matrix_offsets(batch, kv_head, key_start, 32, dk_s, kv_layout), ak * .125)
    gl.store(dv + matrix_offsets(batch, kv_head, key_start, 32, dv_s, kv_layout), av)


def probe(library, batch, mode):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)
    expected = tuple(map(torch.empty_like, (k, v)))
    output = tuple(map(torch.empty_like, expected))
    layout = tuple(t.stride() for t in (q, k, v, dy, *output))
    data = q, k, v, dy, lse, delta
    grid = 32, batch * 3
    group, cyclic = SERIAL_KV_SCHEDULE[batch]

    def baseline():
        return serial_heads_dkv[grid](*data, *expected, *layout, group, cyclic,
                                     num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1,
                                     waves_per_eu=2)

    first = time_operator(baseline)
    configs = [(waves, rows, read_width, score_t, grad_t, occ, cyclic)
               for waves, rows in ((2, 64), (1, 64), (1, 32), (2, 32))
               for read_width, score_t, grad_t, occ in ((8, True, True, 2), (4, True, True, 2),
                                                       (8, True, False, 2))]
    configs.extend([(1, 64, 8, True, True, 3, cyclic), (1, 32, 8, True, True, 3, cyclic),
                    (1, 32, 4, False, False, 2, cyclic), (1, 32, 4, False, True, 2, cyclic),
                    (1, 32, 8, True, True, 2, not cyclic), (2, 64, 8, True, True, 2, not cyclic)])
    if mode == "direct":
        configs = [(waves, rows, 8, True, True, occ, cyclic, direct)
                   for waves, rows, occ in ((1, 32, 2), (1, 64, 2), (2, 64, 2), (1, 32, 3), (2, 64, 1))
                   for direct in (1, 2, 3)]
    elif mode == "buffer":
        configs = [(waves, rows, width, True, True, occ, loop, direct)
                   for waves, rows, width, occ, loop in (
                       (2, 64, 8, 2, cyclic), (2, 64, 4, 2, cyclic), (2, 64, 8, 2, not cyclic),
                       (1, 64, 8, 2, cyclic), (1, 32, 8, 2, cyclic), (2, 64, 8, 1, cyclic))
                   for direct in (0, 3)]
    else:
        configs = [(*config, 0) for config in configs]
    trials = []
    for waves, query_rows, read_width, score_t, grad_t, occ, loop, direct in configs:
        use_buffer = mode == "buffer"
        details = dict(waves=waves, query_rows=query_rows, read_width=read_width,
                       score_t=score_t, grad_t=grad_t, occ=occ, cyclic=loop,
                       direct=direct, buffer=use_buffer)

        def trial():
            return gluon_kv[grid](*data, *output, *layout, group, query_rows, waves, read_width,
                                  score_t, grad_t, loop, direct, use_buffer, num_warps=waves, num_stages=1,
                                  waves_per_eu=occ)

        try:
            kernel = trial()
        except (triton.CompilationError, triton.OutOfResources) as error:
            trials.append(dict(details, error=str(error)[-1700:]))
            print(json.dumps(trials[-1]), flush=True)
            continue
        counts = [int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
                  for a, b in zip(expected, output)]
        trials.append(dict(details, us=time_operator(trial), mismatches=counts,
                           regs=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared))
        print(json.dumps(trials[-1]), flush=True)
    last = time_operator(baseline)
    selected = min((row for row in trials if not any(row.get("mismatches", (1,)))),
                   key=lambda row: row["us"], default=None)
    return dict(batch=batch, baseline_us=[first, last], best_exact=selected, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(32, 48), required=True)
    parser.add_argument("--mode", choices=("layout", "direct", "buffer"), default="layout")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    result = probe(library, args.batch, args.mode)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

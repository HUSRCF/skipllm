"""Tune a paired Gate/Up GEMM with a SwiGLU epilogue on gfx90a."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.cuda import tunable
from torch.nn import functional as F
from triton.language.extra import libdevice

from gemm_probe import time_operator
from native_reader_wave64_swiglu import wave64_swiglu


@triton.jit
def gate_epilogue(
    hidden, weight, saved, output, width: tl.constexpr, inner: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr, group: tl.constexpr,
    paired_dot: tl.constexpr,
):
    pid = tl.program_id(0)
    output_tiles: tl.constexpr = inner // block_n
    tiles_per_group: tl.constexpr = output_tiles * group
    group_id = pid // tiles_per_group
    local = pid % tiles_per_group
    row = (group_id * group + local % group) * block_m + tl.arange(0, block_m)
    col = (local // group) * block_n + tl.arange(0, block_n)
    steps = tl.arange(0, block_k)
    if paired_dot:
        pair = tl.arange(0, 2 * block_n)
        pair_col = (local // group) * block_n + pair % block_n + (pair // block_n) * inner
        dot = tl.full((block_m, 2 * block_n), 0, tl.float32)
        for start in range(width // block_k):
            indices = start * block_k + steps
            x = tl.load(hidden + row[:, None] * width + indices[None, :])
            w = tl.load(weight + pair_col[None, :] * width + indices[:, None])
            dot = tl.dot(x, w, dot)
        gate, up = tl.split(dot.reshape(block_m, 2, block_n).permute(0, 2, 1))
    else:
        gate = tl.full((block_m, block_n), 0, tl.float32)
        up = tl.full((block_m, block_n), 0, tl.float32)
        for start in range(width // block_k):
            indices = start * block_k + steps
            x = tl.load(hidden + row[:, None] * width + indices[None, :])
            w0 = tl.load(weight + col[None, :] * width + indices[:, None])
            w1 = tl.load(weight + (inner + col[None, :]) * width + indices[:, None])
            gate = tl.dot(x, w0, gate)
            up = tl.dot(x, w1, up)
    gate_bf = gate.to(tl.bfloat16)
    up_bf = up.to(tl.bfloat16)
    pair_offset = row[:, None] * (2 * inner) + col[None, :]
    tl.store(saved + pair_offset, gate_bf)
    tl.store(saved + pair_offset + inner, up_bf)
    g = gate_bf.to(tl.float32)
    silu = g / (1.0 + libdevice.exp(-g))
    tl.store(output + row[:, None] * inner + col[None, :], silu * up_bf.to(tl.float32))


def run(hidden, weight, config, *, paired_dot=False, group=8):
    bm, bn, bk, waves, stages, mfma = config
    tokens, width = hidden.shape
    inner = weight.size(0) // 2
    if tokens % (bm * group) or inner % bn or width % bk:
        raise ValueError("The probe requires aligned tiles")
    saved = hidden.new_empty((tokens, 2 * inner))
    output = hidden.new_empty((tokens, inner))
    gate_epilogue[(tokens // bm * (inner // bn),)](
        hidden, weight, saved, output, width, inner, bm, bn, bk, group, paired_dot,
        num_warps=waves, num_stages=stages, matrix_instr_nonkdim=mfma,
    )
    return saved, output


def probe(tokens, paired_dot):
    inner = 2048
    hidden = torch.randn(tokens, 768, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(2 * inner, 768, dtype=torch.bfloat16, device="cuda") * .02

    def baseline():
        projected = F.linear(hidden, weight)
        return projected, wave64_swiglu(projected)

    baseline_us = time_operator(baseline)
    index = torch.linspace(0, tokens - 1, 113, device=hidden.device).long()
    exact = hidden[index].float() @ weight.float().T
    gate, up = exact.chunk(2, dim=-1)
    reference = exact, F.silu(gate) * up
    candidates = []
    configs = (
        (64, 64, 32, 4, 2, 16), (64, 64, 64, 4, 2, 16),
        (64, 128, 32, 4, 2, 16), (64, 128, 64, 4, 2, 16),
        (128, 64, 32, 4, 2, 16), (128, 64, 64, 4, 2, 32),
        (128, 128, 32, 4, 2, 32), (128, 128, 64, 8, 2, 32),
        (64, 128, 32, 4, 1, 32), (128, 64, 32, 4, 1, 32),
    )
    if paired_dot:
        configs += ((128, 64, 128, 4, 2, 32), (64, 64, 128, 4, 2, 32),
                    (128, 32, 64, 4, 2, 16), (256, 32, 32, 4, 2, 16))
    for config in configs:
        results = run(hidden, weight, config, paired_dot=paired_dot)
        errors = [float((a[index].float() - b).norm() / b.norm()) for a, b in zip(results, reference, strict=True)]
        if max(errors) > .006:
            raise ValueError(f"Invalid FP32 comparison for {config}: {errors}")
        candidates.append(dict(config=config, us=time_operator(lambda: run(hidden, weight, config, paired_dot=paired_dot)),
                               fp32_relative_l2=errors))
    base_errors = [float((a[index].float() - b).norm() / b.norm())
                   for a, b in zip(baseline(), reference, strict=True)]
    return dict(tokens=tokens, paired_dot=paired_dot, baseline_us=baseline_us, baseline_fp32_relative_l2=base_errors,
                best=min(candidates, key=lambda row: row["us"]), candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--paired-dot", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise ValueError(f"Cannot load {args.table}")
    rows = []
    for tokens in (8192, 32768):
        values = probe(tokens, args.paired_dot)
        rows.append(values)
        print(json.dumps(values, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

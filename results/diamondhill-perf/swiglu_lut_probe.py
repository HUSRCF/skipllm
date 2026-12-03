"""Benchmark exact FP32 SwiGLU coefficients indexed by the BF16 gate bits."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl
from triton.language.extra import libdevice

from gemm_probe import time_operator
from native_reader_wave64_swiglu import swiglu_backward, swiglu_forward


WIDTH = 2048
ENTRIES = 65536


@triton.jit
def build_table(table, interleaved: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    gate = index.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    silu = gate / denominator
    sigmoid = 1.0 / denominator
    correction = 1.0 + gate * (1.0 - sigmoid)
    offset = index * 4 if interleaved else index
    stride: tl.constexpr = 1 if interleaved else 65536
    tl.store(table + offset, silu)
    tl.store(table + offset + stride, sigmoid)
    tl.store(table + offset + 2 * stride, correction)


@triton.jit
def lookup(packed, upstream, output, table, count: tl.constexpr, width: tl.constexpr,
           block: tl.constexpr, interleaved: tl.constexpr, backward: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    address = index + (index // width) * width
    gate_bits = tl.load(packed + address, index < count, 0).to(tl.uint16, bitcast=True).to(tl.int32)
    offset = gate_bits * 4 if interleaved else gate_bits
    stride: tl.constexpr = 1 if interleaved else 65536
    silu = tl.load(table + offset)
    up = tl.load(packed + address + width, index < count, 0).to(tl.float32)
    if backward:
        grad = tl.load(upstream + index, index < count, 0).to(tl.float32)
        sigmoid = tl.load(table + offset + stride)
        correction = tl.load(table + offset + 2 * stride)
        grad_silu = (grad * up) * sigmoid
        tl.store(output + address, grad_silu * correction, index < count)
        tl.store(output + address + width, grad * silu, index < count)
    else:
        tl.store(output + index, silu * up, index < count)


def check(packed, upstream, tables, sweep):
    count = upstream.numel()
    expected, expected_gradient = torch.empty_like(upstream), torch.empty_like(packed)
    output, gradient = torch.empty_like(upstream), torch.empty_like(packed)
    shape = triton.cdiv(count, 2048),

    def forward():
        swiglu_forward[shape](packed, expected, count, WIDTH, 2048, num_warps=8)

    def backward():
        swiglu_backward[shape](packed, upstream, expected_gradient, count, WIDTH, 2048, num_warps=8)

    forward()
    backward()
    timings = {}
    if sweep:
        timings = dict(forward_us=time_operator(forward), backward_us=time_operator(backward))
    candidates = []
    configurations = [(1024, 4), (2048, 4), (2048, 8), (4096, 4), (4096, 8), (8192, 8)]
    for interleaved, table in tables.items():
        for block, waves in configurations if sweep else [(2048, 8)]:
            grid = triton.cdiv(count, block),

            def cached_forward():
                lookup[grid](packed, upstream, output, table, count, WIDTH, block,
                             interleaved, False, num_warps=waves)

            def cached_backward():
                lookup[grid](packed, upstream, gradient, table, count, WIDTH, block,
                             interleaved, True, num_warps=waves)

            cached_forward()
            cached_backward()
            # Compare raw BF16 encodings, including negative zero and NaN payloads.
            row = dict(interleaved=interleaved, block=block, waves=waves,
                       forward_bit_mismatches=(output.view(torch.int16) != expected.view(torch.int16))
                       .count_nonzero().item(),
                       backward_bit_mismatches=(gradient.view(torch.int16) != expected_gradient.view(torch.int16))
                       .count_nonzero().item())
            if sweep:
                row.update(forward_us=time_operator(cached_forward), backward_us=time_operator(cached_backward))
            candidates.append(row)
    return dict(tokens=packed.size(0), baseline=timings, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tables = {kind: torch.empty(ENTRIES * (4 if kind else 3), device="cuda", dtype=torch.float32)
              for kind in (False, True)}
    for interleaved, table in tables.items():
        build_table[(ENTRIES // 1024,)](table, interleaved, 1024, num_warps=4)
    packed = torch.randn(32, WIDTH * 2, dtype=torch.bfloat16, device="cuda")
    encodings = torch.arange(ENTRIES, device="cuda", dtype=torch.int32).to(torch.int16)
    packed[:, :WIDTH].copy_(encodings.view(torch.bfloat16).reshape(32, WIDTH))
    upstream = torch.randn(32, WIDTH, dtype=torch.bfloat16, device="cuda")
    exhaustive = check(packed, upstream, tables, False)
    print(json.dumps({"all_gate_encodings": exhaustive}), flush=True)
    report = {"all_gate_encodings": exhaustive, "representative_shapes": []}
    for rows in (32768, 49152):
        packed = torch.randn(rows, WIDTH * 2, dtype=torch.bfloat16, device="cuda")
        upstream = torch.randn(rows, WIDTH, dtype=torch.bfloat16, device="cuda") * 0.01
        result = check(packed, upstream, tables, True)
        report["representative_shapes"].append(result)
        print(json.dumps(result), flush=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

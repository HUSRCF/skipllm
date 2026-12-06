"""Test sharing the SiLU reciprocal between both SwiGLU backward outputs."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from gemm_probe import time_operator
from native_reader_wave64_swiglu import swiglu_backward


@triton.jit
def swiglu_reciprocal(packed, upstream, output, width: tl.constexpr, block: tl.constexpr,
                      correction: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    offset = index + (index // width) * width
    gate = tl.load(packed + offset).to(tl.float32)
    up = tl.load(packed + offset + width).to(tl.float32)
    grad = tl.load(upstream + index).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    sigmoid = 1.0 / denominator
    estimate = gate * sigmoid
    if correction:
        residual = tl.fma(-estimate, denominator, gate)
        refined = tl.fma(residual, sigmoid, estimate)
        # The estimate already propagates signed zero and the non-finite cases.
        silu = tl.where((tl.abs(gate) < float("inf")) & (denominator < float("inf")) & (gate != 0),
                        refined, estimate)
    else:
        silu = estimate
    grad_silu = (grad * up) * sigmoid
    tl.store(output + offset, grad_silu * (1.0 + gate * (1.0 - sigmoid)))
    tl.store(output + offset + width, grad * silu)


def check(actual, expected):
    return dict(gate=int((actual[:, :2048].view(torch.int16) != expected[:, :2048].view(torch.int16)).count_nonzero()),
                up=int((actual[:, 2048:].view(torch.int16) != expected[:, 2048:].view(torch.int16)).count_nonzero()))


def replay(rows, reverse, exhaustive=False):
    shape = dict(device="cuda", dtype=torch.bfloat16)
    packed = torch.randn(rows, 4096, **shape)
    grad = torch.randn(rows, 2048, **shape)
    if exhaustive:
        values = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        packed[:, :2048].copy_(values.view(32, 2048))
    output, reference = torch.empty_like(packed), torch.empty_like(packed)
    count = grad.numel()

    def baseline():
        return swiglu_backward[(count // 2048,)](packed, grad, reference, count, 2048, 2048, num_warps=8)

    standard = baseline()
    before = None if exhaustive else time_operator(baseline)
    results = []
    options = ((2048, 8, False), (2048, 8, True), (4096, 8, False), (4096, 8, True))
    for block, waves, refined in reversed(options) if reverse else options:
        def candidate():
            return swiglu_reciprocal[(count // block,)](packed, grad, output, 2048, block, refined, num_warps=waves)

        kernel = candidate()
        results.append(dict(block=block, waves=waves, corrected=refined, changed_bits=check(output, reference),
                            us=None if exhaustive else time_operator(candidate), vgpr=kernel.n_regs,
                            spills=kernel.n_spills))
    return dict(rows=rows, exhaustive=exhaustive, baseline_us=[before, None if exhaustive else time_operator(baseline)],
                baseline_vgpr=standard.n_regs, baseline_spills=standard.n_spills, candidates=results)


def cross_bf16_encodings():
    """Compare the rounded Up-gradient for every Gate and upstream BF16 pair."""
    width, chunk, codes = 2048, 1024, 65536
    encodings = torch.arange(codes, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gates = encodings.view(-1, width)
    rows = chunk * gates.size(0)
    packed = torch.empty(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
    packed[:, :width].view(chunk, -1, width).copy_(gates)
    packed[:, width:].fill_(1.)
    grad = torch.empty(rows, width, dtype=packed.dtype, device=packed.device)
    output, expected = torch.empty_like(packed), torch.empty_like(packed)
    grid = (grad.numel() // width,)
    per_gate = torch.zeros(codes, dtype=torch.int64, device="cuda")
    for start in range(0, codes, chunk):
        grad.view(chunk, -1, width).copy_(encodings[start:start + chunk, None, None])
        swiglu_backward[grid](packed, grad, expected, grad.numel(), width, width, num_warps=8)
        swiglu_reciprocal[grid](packed, grad, output, width, width, True, num_warps=8)
        changed = output[:, width:].view(torch.int16) != expected[:, width:].view(torch.int16)
        per_gate += changed.view(chunk, codes).sum(0, dtype=torch.int64)
    indices = per_gate.nonzero().flatten()
    return dict(pair_count=codes * codes, mismatching_up=int(per_gate.sum()), affected_gate_codes=indices.numel(),
                first_affected_codes=indices[:40].cpu().tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--all-upstream", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    with torch.inference_mode():
        output = dict(production=replay(args.rows, args.reverse), exhaustive=replay(32, args.reverse, True))
        if args.all_upstream:
            output["all_bf16_pairs"] = cross_bf16_encodings()
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

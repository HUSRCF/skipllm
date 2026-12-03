"""Compare bandwidth-oriented wave64 SwiGLU with the compiled FineWeb operator."""

import argparse
import json
from pathlib import Path

import torch
import triton
from torch.nn import functional as F

from gemm_probe import time_operator
from native_reader_wave64_swiglu import swiglu_backward, swiglu_forward, wave64_swiglu


def swiglu(packed):
    gate, up = packed.chunk(2, dim=-1)
    return F.silu(gate) * up


def launch(packed, grad, tile, waves):
    tokens, twice_width = packed.shape
    width = twice_width // 2
    count = tokens * width
    result = torch.empty_like(grad)
    derivative = torch.empty_like(packed)
    grid = (triton.cdiv(count, tile),)
    swiglu_forward[grid](packed, result, count, width, tile, num_warps=waves)
    swiglu_backward[grid](packed, grad, derivative, count, width, tile, num_warps=waves)
    return result, derivative


@torch.no_grad()
def relative_error(reference, actual):
    difference = torch.zeros((), device=reference.device)
    norm = torch.zeros_like(difference)
    for before, after in zip(reference.split(1024), actual.split(1024), strict=True):
        before, after = before.float(), after.float()
        difference += (before - after).square().sum()
        norm += before.square().sum()
    return float((difference / norm).sqrt())


def probe(tokens, compiled):
    packed = torch.randn(tokens, 4096, dtype=torch.bfloat16, device="cuda").requires_grad_()
    upstream = torch.randn(tokens, 2048, dtype=torch.bfloat16, device="cuda") * .01

    def baseline():
        result = compiled(packed)
        return result, torch.autograd.grad(result, packed, upstream)[0]

    result, gradient = baseline()
    base_us = time_operator(baseline)
    sample = packed.detach()[:257].float().requires_grad_()
    expected = swiglu(sample)
    expected_grad = torch.autograd.grad(expected, sample, upstream[:257].float())[0]
    base_error = [relative_error(expected, result[:257]), relative_error(expected_grad, gradient[:257])]
    candidates = []
    for block in (256, 512, 1024, 2048, 4096):
        for waves in (4, 8):
            elapsed = time_operator(lambda: launch(packed, upstream, block, waves))
            candidates.append(dict(tile=block, waves=waves, microseconds=elapsed))
    best = min(candidates, key=lambda row: row["microseconds"])
    out, grad = launch(packed, upstream, best["tile"], best["waves"])
    fp32 = [relative_error(expected, out[:257]), relative_error(expected_grad, grad[:257])]
    error = [relative_error(result, out), relative_error(gradient, grad)]
    if max(fp32) > .005 or max(error) > .005:
        raise ValueError(f"BF16 gradients differ from references: {fp32}, {error}")
    checked = wave64_swiglu(packed)
    checked_grad = torch.autograd.grad(checked, packed, upstream)[0]
    registered_error = [relative_error(result, checked), relative_error(gradient, checked_grad)]
    if max(registered_error) > .005:
        raise ValueError("The registered backward differs from the compiled reference")
    return dict(tokens=tokens, baseline_us=base_us, baseline_fp32_relative_l2=base_error,
                tuned_fp32_relative_l2=fp32, tuned_vs_compiled_relative_l2=error,
                registered_vs_compiled_relative_l2=registered_error, tuned=best, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    compiled = torch.compile(swiglu, fullgraph=True, dynamic=False,
                             options={"triton.cudagraphs": False})
    rows = []
    for tokens in (8192, 32768):
        row = probe(tokens, compiled)
        rows.append(row)
        print(json.dumps(row), flush=True)
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

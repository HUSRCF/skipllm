"""Replay the tuned Gate/Up GEMM with adjacent BF16 gate and up outputs."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from gemm_probe import time_operator
from native_reader_wave64_swiglu import swiglu_backward, swiglu_forward


WIDTH = 2048


@triton.jit
def interleaved_swiglu(pairs, grad, output, width: tl.constexpr, block: tl.constexpr,
                       backward: tl.constexpr, grain: tl.constexpr = 1):
    index = tl.program_id(0) * block + tl.arange(0, block)
    if grain == 1:
        word = tl.load(pairs + index).to(tl.uint32, bitcast=True)
        gate = word.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        up = (word >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    else:
        physical = index + (index // grain) * grain
        gate = tl.load(pairs + physical).to(tl.float32)
        up = tl.load(pairs + physical + grain).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    if backward:
        upstream = tl.load(grad + index).to(tl.float32)
        sigmoid = 1.0 / denominator
        grad_silu = (upstream * up) * sigmoid
        offset = index + (index // width) * width
        tl.store(output + offset, grad_silu * (1.0 + gate * (1.0 - sigmoid)))
        tl.store(output + offset + width, upstream * (gate / denominator))
    else:
        tl.store(output + index, (gate / denominator) * up)


def pack_gate_up(source, destination, grain):
    gates, up = source.chunk(2, dim=0)
    columns = source.size(1)
    pairs = destination.view(-1, 2, grain, columns)
    pairs[:, 0].copy_(gates.view(-1, grain, columns))
    pairs[:, 1].copy_(up.view(-1, grain, columns))


def equal(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def reference_activation(projected, upstream, activation, packed_gradient):
    count = upstream.numel()
    grid = (count // 2048,)
    swiglu_forward[grid](projected, activation, count, WIDTH, 2048, num_warps=8)
    swiglu_backward[grid](projected, upstream, packed_gradient, count, WIDTH, 2048, num_warps=8)


def verify_encodings(block, waves, grain):
    dtype = dict(device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn(32, WIDTH, **dtype)
    gates = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    gates = gates.view_as(upstream)
    up = torch.randn_like(upstream)
    projected = torch.cat((gates, up), 1)
    pairs = torch.stack((gates.view(32, -1, grain), up.view(32, -1, grain)), dim=2)
    if grain == 1:
        pairs = pairs.view(32, 2 * WIDTH).view(torch.int32)
    reference, candidate = torch.empty_like(upstream), torch.empty_like(upstream)
    ref_grad, candidate_grad = torch.empty_like(projected), torch.empty_like(projected)
    reference_activation(projected, upstream, reference, ref_grad)
    grid = (upstream.numel() // block,)
    interleaved_swiglu[grid](pairs, upstream, candidate, WIDTH, block, False, grain, num_warps=waves)
    interleaved_swiglu[grid](pairs, upstream, candidate_grad, WIDTH, block, True, grain, num_warps=waves)
    return equal(candidate, reference), equal(candidate_grad, ref_grad)


@torch.inference_mode()
def measure(rows, reverse, grains):
    dtype = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(rows, 768, **dtype) * .24
    weight = torch.empty_strided((2 * WIDTH, 768), (832, 1), **dtype)
    weight.copy_(torch.randn(weight.shape, **dtype) * .02)
    packed_weight = torch.empty_strided(weight.shape, weight.stride(), **dtype)
    standard, projected = (torch.empty(rows, 2 * WIDTH, **dtype) for _ in range(2))
    upstream = torch.randn(rows, WIDTH, **dtype) * .005
    reference, activation = torch.empty_like(upstream), torch.empty_like(upstream)
    ref_grad, candidate_grad = torch.empty_like(standard), torch.empty_like(standard)
    count = upstream.numel()

    def base_mm():
        torch.mm(x, weight.T, out=standard)

    def packed_mm():
        torch.mm(x, packed_weight.T, out=projected)

    def base_forward():
        swiglu_forward[(count // 2048,)](standard, reference, count, WIDTH, 2048, num_warps=8)

    def base_backward():
        swiglu_backward[(count // 2048,)](standard, upstream, ref_grad, count, WIDTH, 2048, num_warps=8)

    def base_pipeline():
        base_mm()
        base_forward()
        base_backward()

    base_pipeline()
    gate, up = standard.chunk(2, dim=-1)
    # The split gradient remains in the original layout for both backward GEMMs.
    def baseline():
        return dict(gemm_us=time_operator(base_mm), activation_us=time_operator(base_forward),
                    backward_us=time_operator(base_backward), pipeline_us=time_operator(base_pipeline))

    first = baseline()
    packed_weight.copy_(weight)
    packed_mm()
    identity_projection_exact = equal(projected, standard)
    base_mm()
    repeat_projection_exact = equal(projected, standard)
    candidates = []
    for grain in reversed(grains) if reverse else grains:
        pack_gate_up(weight, packed_weight, grain)
        packed_mm()
        physical = projected.view(rows, -1, 2, grain)
        logical_gate = gate.view(rows, -1, grain)
        logical_up = up.view(rows, -1, grain)
        projection_mismatches = [int((actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero())
                                 for actual, expected in ((physical[:, :, 0], logical_gate),
                                                           (physical[:, :, 1], logical_up))]
        matrix = projected.view(torch.int32) if grain == 1 else projected
        block, waves = 4096, 8
        grid = (count // block,)

        def forward():
            interleaved_swiglu[grid](matrix, upstream, activation, WIDTH, block, False, grain, num_warps=waves)

        def backward():
            interleaved_swiglu[grid](matrix, upstream, candidate_grad, WIDTH, block, True, grain, num_warps=waves)

        def pipeline():
            packed_mm()
            forward()
            backward()

        pipeline()
        exhaustive_forward, exhaustive_backward = verify_encodings(block, waves, grain)
        row = dict(grain=grain, block=block, waves=waves, activation_us=time_operator(forward),
                   backward_us=time_operator(backward), pipeline_us=time_operator(pipeline),
                   activation_exact=equal(activation, reference), backward_exact=equal(candidate_grad, ref_grad),
                   all_encodings_forward=exhaustive_forward, all_encodings_backward=exhaustive_backward,
                   projection_mismatches=projection_mismatches, packed_gemm_us=time_operator(packed_mm),
                   pack_weights_us=time_operator(lambda: pack_gate_up(weight, packed_weight, grain)))
        candidates.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    return dict(rows=rows, baseline=[first, baseline()], identity_projection_exact=identity_projection_exact,
                repeat_projection_exact=repeat_projection_exact, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--grains", type=int, nargs="+", default=(1, 4, 16, 32, 64, 128, 256),
                        choices=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    from torch.cuda import tunable

    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        parser.error("Cannot load the production GEMM tuning table")
    report = measure(args.rows, args.reverse, args.grains)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

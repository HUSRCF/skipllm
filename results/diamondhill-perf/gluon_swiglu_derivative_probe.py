"""Benchmark a Wave64 FFN input-gradient GEMM with a BF16 SwiGLU epilogue."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable
from triton.compiler.errors import CompilationError
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import AMDMFMALayout
from triton.experimental.gluon.language.amd.cdna3 import buffer_load, buffer_store, mfma
from triton.experimental.gluon.language.extra import libdevice
from triton.runtime.errors import OutOfResources

from gemm_probe import time_operator
from native_reader_wave64_swiglu import swiglu_backward
from swiglu_probe import relative_error
from swiglu_vector_layout_probe import swiglu_vector


@gluon.jit
def derivative(upstream, weight, packed, output, rows: gl.constexpr, bm: gl.constexpr,
               bn: gl.constexpr, bk: gl.constexpr, vector: gl.constexpr, grouping: gl.constexpr,
               wave_shape: gl.constexpr, instruction: gl.constexpr, transpose: gl.constexpr,
               pipeline: gl.constexpr, epi_acc_layout: gl.constexpr, loads: gl.constexpr,
               buffer_epilogue: gl.constexpr):
    width: gl.constexpr = 2048
    channels: gl.constexpr = 768
    row_tiles: gl.constexpr = rows // bm
    col_tiles: gl.constexpr = width // bn
    tile = gl.program_id(0)
    group = tile // (grouping * col_tiles) * grouping
    live_rows = gl.minimum(grouping, row_tiles - group)
    position = tile % (grouping * col_tiles)
    start_m = (group + position % live_rows) * bm
    start_n = (position // live_rows) * bn

    waves: gl.constexpr = wave_shape[0] * wave_shape[1]
    memory: gl.constexpr = gl.BlockedLayout([1, vector], [vector, 64 // vector], [waves, 1], [1, 0])
    accum: gl.constexpr = AMDMFMALayout(2, [instruction[0], instruction[1], instruction[2]],
                                       transpose, [wave_shape[0], wave_shape[1]])
    operand_a: gl.constexpr = gl.DotOperandLayout(0, accum, 4)
    operand_b: gl.constexpr = gl.DotOperandLayout(1, accum, 4)
    a_memory: gl.constexpr = operand_a if loads == "direct-a" else memory
    b_memory: gl.constexpr = (operand_b if loads == "direct-b" else gl.BlockedLayout(
        [1, vector], [vector, 64 // vector], [1, waves], [1, 0],
    ) if loads == "column-waves" else memory)
    mi = gl.arange(0, bm, layout=gl.SliceLayout(1, a_memory))
    ni = gl.arange(0, bn, layout=gl.SliceLayout(0, b_memory))
    ka = gl.arange(0, bk, layout=gl.SliceLayout(0, a_memory))
    kb = gl.arange(0, bk, layout=gl.SliceLayout(1, b_memory))
    a_offsets = mi[:, None] * channels + ka[None, :]
    b_offsets = kb[:, None] * width + ni[None, :]
    a_base = upstream + start_m * channels
    b_base = weight + start_n
    total = gl.full((bm, bn), 0, gl.float32, accum)
    if pipeline:
        a = buffer_load(a_base, a_offsets)
        b = buffer_load(b_base, b_offsets)
        for offset in range(1, channels // bk):
            next_a = buffer_load(a_base + offset * bk, a_offsets)
            next_b = buffer_load(b_base + offset * bk * width, b_offsets)
            total = mfma(gl.convert_layout(a, operand_a), gl.convert_layout(b, operand_b), total)
            a, b = next_a, next_b
        total = mfma(gl.convert_layout(a, operand_a), gl.convert_layout(b, operand_b), total)
    else:
        for offset in range(channels // bk):
            a = buffer_load(a_base + offset * bk, a_offsets)
            b = buffer_load(b_base + offset * bk * width, b_offsets)
            total = mfma(gl.convert_layout(a, operand_a), gl.convert_layout(b, operand_b), total)

    epilogue: gl.constexpr = accum if epi_acc_layout else memory
    row = gl.arange(0, bm, layout=gl.SliceLayout(1, epilogue))
    col = gl.arange(0, bn, layout=gl.SliceLayout(0, epilogue))
    offset = row[:, None] * (2 * width) + col[None, :]
    packed_base = packed + start_m * (2 * width) + start_n
    output_base = output + start_m * (2 * width) + start_n
    if buffer_epilogue:
        gate = buffer_load(packed_base, offset).to(gl.float32)
        up = buffer_load(packed_base + width, offset).to(gl.float32)
    else:
        gate = gl.load(packed_base + offset).to(gl.float32)
        up = gl.load(packed_base + offset + width).to(gl.float32)
    grad = gl.convert_layout(total.to(gl.bfloat16), epilogue).to(gl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    sigmoid = 1.0 / denominator
    grad_silu = (grad * up) * sigmoid
    dgate = (grad_silu * (1.0 + gate * (1.0 - sigmoid))).to(gl.bfloat16)
    dup = (grad * (gate / denominator)).to(gl.bfloat16)
    if buffer_epilogue:
        buffer_store(dgate, output_base, offset)
        buffer_store(dup, output_base + width, offset)
    else:
        gl.store(output_base + offset, dgate)
        gl.store(output_base + offset + width, dup)


def candidates():
    for bm, bn, bk, wave_shape, instruction in (
        (64, 64, 32, (2, 2), (16, 16, 16)),
        (64, 128, 64, (2, 2), (16, 16, 16)),
        (128, 64, 32, (4, 1), (16, 16, 16)),
        (128, 128, 32, (2, 2), (32, 32, 8)),
        (128, 128, 64, (2, 2), (32, 32, 8)),
        (128, 256, 32, (2, 4), (32, 32, 8)),
        (256, 64, 32, (4, 1), (32, 32, 8)),
    ):
        for vector, grouping, transpose, pipeline, epi_acc_layout in (
            (4, 8, True, False, False), (4, 8, True, True, False),
            (4, 8, True, True, True), (8, 16, True, True, False),
            (4, 8, False, True, True),
        ):
            yield (bm, bn, bk, vector, grouping, wave_shape, instruction, transpose, pipeline,
                   epi_acc_layout, "shared", False)


def load_candidates():
    for bm, bn, bk, wave_shape in ((64, 128, 64, (2, 2)), (64, 128, 32, (2, 2)),
                                   (64, 64, 64, (2, 2)), (64, 128, 64, (2, 1))):
        for layout, buffered, vector in (
            ("shared", True, 4), ("shared", True, 8),
            ("column-waves", True, 4), ("column-waves", True, 8),
            ("direct-a", True, 4), ("direct-b", True, 4),
        ):
            yield bm, bn, bk, vector, 8, wave_shape, (16, 16, 16), True, False, False, layout, buffered


def measure(rows, settings):
    packed = torch.randn((rows, 4096), dtype=torch.bfloat16, device="cuda") * .55
    upstream = torch.randn((rows, 768), dtype=torch.bfloat16, device=packed.device) * .01
    weight = torch.randn((768, 2048), dtype=torch.bfloat16, device=packed.device) * .004
    grad = torch.empty((rows, 2048), dtype=packed.dtype, device=packed.device)
    output, reference = torch.empty_like(packed), torch.empty_like(packed)
    count = grad.numel()

    def staged(vectorized):
        torch.mm(upstream, weight, out=grad)
        if vectorized:
            return swiglu_vector[(count // 2048,)](
                packed, grad, reference, 2048, 2048, 2, 4, True, True,
                num_warps=4,
            )
        return swiglu_backward[(count // 2048,)](packed, grad, reference, count, 2048, 2048, num_warps=8)

    before = [time_operator(lambda: staged(vectorized)) for vectorized in (False, True)]
    vector_reference = reference.clone()
    staged(False)
    exact_staged = torch.equal(vector_reference.view(torch.int16), reference.view(torch.int16))
    del vector_reference
    measurements = []
    for config in settings:
        bm, bn, _, _, _, wave_shape, *_ = config

        def fused():
            return derivative[(rows // bm * (2048 // bn),)](
                upstream, weight, packed, output, rows, *config,
                num_warps=wave_shape[0] * wave_shape[1],
            )

        try:
            kernel = fused()
            elapsed = time_operator(fused)
            row = dict(us=elapsed, registers=kernel.n_regs, spills=kernel.n_spills,
                       bitwise_equal=torch.equal(output.view(torch.int16), reference.view(torch.int16)),
                       relative_l2=relative_error(reference, output))
        except (CompilationError, OutOfResources, ValueError) as error:
            row = dict(error=f"{type(error).__name__}: {str(error)[-350:]}")
        measurements.append(dict(config=config, **row))
        print(json.dumps(dict(rows=rows, **measurements[-1])), flush=True)
    after = [time_operator(lambda: staged(vectorized)) for vectorized in (False, True)]
    return dict(rows=rows, staged_us=[before[0], after[0]], vector_staged_us=[before[1], after[1]],
                staged_bitwise_equal=exact_staged, candidates=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, choices=(32768, 49152), default=(32768, 49152))
    parser.add_argument("--limit", type=int, default=35)
    parser.add_argument("--scan-loads", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    results = []
    settings = list(load_candidates() if args.scan_loads else candidates())[:args.limit]
    for rows in args.rows:
        result = measure(rows, settings)
        results.append(result)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        if not any("us" in candidate for candidate in result["candidates"]):
            raise RuntimeError(f"No valid kernel for {rows} rows")


if __name__ == "__main__":
    main()

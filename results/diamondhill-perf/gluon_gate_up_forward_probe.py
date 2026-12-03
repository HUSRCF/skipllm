"""Measure BF16 Gate/Up plus SwiGLU in one gfx90a kernel."""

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

from ffn_stride_probe import shape_for
from gemm_probe import check_fp32, time_operator
from swiglu_vector_layout_probe import swiglu_vector
from vocab_column_algorithms_probe import relative_l2
from vocab_lt_scan import projection_matrices


@gluon.jit
def gate_up(
    x, w, packed, activated, inner: gl.constexpr, width: gl.constexpr,
    ws: gl.constexpr, bm: gl.constexpr, bn: gl.constexpr, bk: gl.constexpr,
    wave_shape: gl.constexpr, instruction: gl.constexpr, group_rows: gl.constexpr,
    prefetch: gl.constexpr,
):
    work = gl.program_id(0)
    cols: gl.constexpr = width // bn
    row_base = (work // (cols * group_rows) * group_rows + work % group_rows) * bm
    col_base = (work // group_rows % cols) * bn
    waves: gl.constexpr = wave_shape[0] * wave_shape[1]
    a_memory: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [waves, 1], [1, 0])
    b_memory: gl.constexpr = gl.BlockedLayout([8, 1], [8, 8], [1, waves], [0, 1])
    accum: gl.constexpr = AMDMFMALayout(2, [instruction[0], instruction[1], instruction[2]], True,
                                     [wave_shape[0], wave_shape[1]])
    dot_a: gl.constexpr = gl.DotOperandLayout(0, accum, 4)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, accum, 4)
    x_offset = (gl.arange(0, bm, layout=gl.SliceLayout(1, a_memory))[:, None] * inner
                + gl.arange(0, bk, layout=gl.SliceLayout(0, a_memory))[None, :])
    w_offset = (gl.arange(0, bk, layout=gl.SliceLayout(1, b_memory))[:, None]
                + gl.arange(0, bn, layout=gl.SliceLayout(0, b_memory))[None, :] * ws)
    xb = x + row_base * inner
    gate_w = w + col_base * ws
    up_w = gate_w + width * ws
    gate = gl.full((bm, bn), 0, gl.float32, accum)
    up = gl.full((bm, bn), 0, gl.float32, accum)
    if prefetch:
        a = buffer_load(xb, x_offset)
        b_gate = buffer_load(gate_w, w_offset)
        b_up = buffer_load(up_w, w_offset)
        for k in range(1, inner // bk):
            next_a = buffer_load(xb + k * bk, x_offset)
            next_gate = buffer_load(gate_w + k * bk, w_offset)
            next_up = buffer_load(up_w + k * bk, w_offset)
            x_tile = gl.convert_layout(a, dot_a)
            gate = mfma(x_tile, gl.convert_layout(b_gate, dot_b), gate)
            up = mfma(x_tile, gl.convert_layout(b_up, dot_b), up)
            a, b_gate, b_up = next_a, next_gate, next_up
        x_tile = gl.convert_layout(a, dot_a)
        gate = mfma(x_tile, gl.convert_layout(b_gate, dot_b), gate)
        up = mfma(x_tile, gl.convert_layout(b_up, dot_b), up)
    else:
        for k in range(inner // bk):
            x_tile = gl.convert_layout(buffer_load(xb + k * bk, x_offset), dot_a)
            b_gate = gl.convert_layout(buffer_load(gate_w + k * bk, w_offset), dot_b)
            b_up = gl.convert_layout(buffer_load(up_w + k * bk, w_offset), dot_b)
            gate = mfma(x_tile, b_gate, gate)
            up = mfma(x_tile, b_up, up)

    store: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [waves, 1], [1, 0])
    mi = gl.arange(0, bm, layout=gl.SliceLayout(1, store))
    ni = gl.arange(0, bn, layout=gl.SliceLayout(0, store))
    packed_base = packed + row_base * 2 * width + col_base
    gate_bf16 = gl.convert_layout(gate.to(gl.bfloat16), store)
    up_bf16 = gl.convert_layout(up.to(gl.bfloat16), store)
    packed_offset = mi[:, None] * (2 * width) + ni[None, :]
    buffer_store(gate_bf16, packed_base, packed_offset)
    buffer_store(up_bf16, packed_base + width, packed_offset)
    gate_f32, up_f32 = gate_bf16.to(gl.float32), up_bf16.to(gl.float32)
    activation = (gate_f32 / (1.0 + libdevice.exp(-gate_f32))) * up_f32
    buffer_store(activation.to(gl.bfloat16), activated + row_base * width + col_base,
                 mi[:, None] * width + ni[None, :])


def scan(shape, rows):
    shape = shape_for(shape, "right", 64)
    left, packed, right = shape.left, shape.out, shape.right
    width = packed.size(1) // 2
    activated = torch.empty((rows, width), device=packed.device, dtype=packed.dtype)
    reference_activation = torch.empty_like(activated)
    waves_activation = 8 if rows == 32768 else 4

    def activate(source, target):
        swiglu_vector[(target.numel() // 4096,)](
            source, target, target, width, 4096, 4, waves_activation, True, False, num_warps=waves_activation,
        )

    def control():
        torch.mm(left, right, out=packed)
        activate(packed, activated)

    before = time_operator(control)
    reference_packed = packed.clone()
    reference_activation.copy_(activated)
    separate_activation = torch.empty_like(activated)
    results = []
    for bm, bn, bk, wave, instruction in (
        (64, 64, 64, (2, 2), (16, 16, 16)),
        (64, 64, 64, (2, 2), (32, 32, 8)),
        (128, 64, 32, (2, 2), (32, 32, 8)),
        (128, 64, 64, (2, 2), (32, 32, 8)),
        (128, 64, 64, (4, 1), (16, 16, 16)),
        (128, 128, 32, (2, 4), (32, 32, 8)),
        (128, 128, 64, (2, 4), (32, 32, 8)),
        (256, 64, 32, (4, 1), (32, 32, 8)),
    ):
        for prefetch in (False, True):
            group = 8
            if rows % (group * bm):
                continue
            config = (bm, bn, bk, wave, instruction, group, prefetch)

            def dispatch():
                return gate_up[(rows * width // (bm * bn),)](
                    left, right, packed, activated, left.size(1), width, right.stride(1),
                    *config, num_warps=wave[0] * wave[1], waves_per_eu=2,
                )

            try:
                kernel = dispatch()
                activate(packed, separate_activation)
                result = {"us": time_operator(dispatch), "registers": kernel.n_regs, "spills": kernel.n_spills,
                          "epilogue_exact": torch.equal(activated.view(torch.int16),
                                                        separate_activation.view(torch.int16)),
                          "packed_exact": torch.equal(packed.view(torch.int16), reference_packed.view(torch.int16)),
                          "projection_fp32_l2": check_fp32(packed, left, right),
                          "activated_relative_l2": relative_l2(reference_activation, activated)}
            except (CompilationError, OutOfResources, ValueError) as error:
                result = {"error": f"{type(error).__name__}: {str(error)[-400:]}"}
            results.append({"config": config, **result})
            print(json.dumps({"rows": rows, **results[-1]}, allow_nan=False), flush=True)
    return {"rows": rows, "baseline_us": [before, time_operator(control)], "candidates": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", choices=(32768, 49152), default=(49152, 32768))
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError("Could not load the production table")
    measured = []
    for rows in args.rows:
        shape = next(item for item in projection_matrices(rows) if item.name == "gate-up-forward")
        measured.append(scan(shape, rows))
        args.out.write_text(json.dumps(measured, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

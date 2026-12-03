"""Probe a single-accumulator Gate/Up GEMM with paired columns and a SwiGLU epilogue."""

import argparse
import json
import re
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, CompilationError
from triton.experimental.gluon._runtime import GluonASTSource
from triton.language.extra import libdevice
from triton.runtime.errors import OutOfResources

from gemm_probe import time_operator
from gluon_gate_up_forward_probe import gate_up as separate_accumulators
from native_reader_gpu_availability import check_timing_gpu
from native_reader_wave64_swiglu import backward as swiglu_backward, swiglu_forward
from swiglu_vector_layout_probe import swiglu_vector


@triton.jit
def gate_up_paired(x, w, packed, activated, rows: tl.constexpr, inner: tl.constexpr,
                   width: tl.constexpr, ws: tl.constexpr, paired_weight: tl.constexpr,
                   block_rows: tl.constexpr, block_pairs: tl.constexpr, block_k: tl.constexpr,
                   group_rows: tl.constexpr):
    tile = tl.program_id(0)
    cols: tl.constexpr = width // block_pairs
    row_base = (tile // (cols * group_rows) * group_rows + tile % group_rows) * block_rows
    col_base = (tile // group_rows % cols) * block_pairs
    row = row_base + tl.arange(0, block_rows)
    column = tl.arange(0, 2 * block_pairs)
    if paired_weight:
        weight_row = 2 * col_base + column
    else:
        weight_row = col_base + column // 2 + column % 2 * width
    k = tl.arange(0, block_k)
    acc = tl.full((block_rows, 2 * block_pairs), 0, tl.float32)
    for part in range(inner // block_k):
        index = part * block_k + k
        x_part = tl.load(x + row[:, None] * inner + index[None, :], row[:, None] < rows, 0)
        w_part = tl.load(w + weight_row[None, :] * ws + index[:, None])
        acc = tl.dot(x_part, w_part, acc)
    gate, up = tl.split(acc.to(tl.bfloat16).reshape((block_rows, block_pairs, 2)))
    pair = col_base + tl.arange(0, block_pairs)
    packed_offsets = row[:, None] * 2 * width + pair[None, :]
    tl.store(packed + packed_offsets, gate, row[:, None] < rows)
    tl.store(packed + packed_offsets + width, up, row[:, None] < rows)
    gate_f32, up_f32 = gate.to(tl.float32), up.to(tl.float32)
    value = (gate_f32 / (1.0 + libdevice.exp(-gate_f32))) * up_f32
    tl.store(activated + row[:, None] * width + pair[None, :], value.to(tl.bfloat16), row[:, None] < rows)


CONFIGS = (
    (32, 32, 32, 4, 2),
    (64, 32, 32, 4, 1),
    (64, 32, 32, 4, 2),
    (64, 64, 32, 4, 1),
    (64, 64, 32, 4, 2),
    (64, 64, 64, 4, 2),
    (128, 32, 32, 4, 2),
    (128, 64, 32, 4, 2),
    (128, 64, 64, 4, 2),
    (64, 64, 32, 8, 2),
)


def options(config, *, hip):
    _, _, _, warps, stages = config
    result = dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    if hip:
        result.update(matrix_instr_nonkdim=32, waves_per_eu=2)
    return result


def constants(rows, config, paired, stride=832):
    bm, bp, bk, _, _ = config
    return dict(rows=rows, inner=768, width=2048, ws=stride, paired_weight=paired,
                block_rows=bm, block_pairs=bp, block_k=bk, group_rows=8)


def compile_kernel(entry, source_type, constexprs, compile_options):
    signature = {name: ("constexpr" if name in constexprs else "*bf16") for name in entry.arg_names}
    # PyTorch's allocations are aligned, and the observed tensor strides preserve vector alignment.
    attrs = {(index,): [["tt.divisibility", 16]] for index, name in enumerate(entry.arg_names)
             if name not in constexprs}
    source = source_type(entry, signature=signature, constexprs=constexprs, attrs=attrs)
    kernel = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=compile_options)
    assembly = kernel.asm["amdgcn"]

    def read(field):
        found = re.search(rf"\.{field}:\s+(\d+)", assembly)
        return int(found.group(1)) if found else None

    return {"vgprs": read("vgpr_count"), "sgprs": read("sgpr_count"),
            "vgpr_spills": read("vgpr_spill_count"), "sgpr_spills": read("sgpr_spill_count"),
            "lds_bytes": int(kernel.metadata.shared), "mfma_instructions": len(re.findall(r"\bv_mfma_", assembly))}


def offline(rows):
    old_parameters = dict(inner=768, width=2048, ws=832, bm=128, bn=64, bk=64, wave_shape=(2, 2),
                          instruction=(32, 32, 8), group_rows=8, prefetch=True)
    control = compile_kernel(separate_accumulators, GluonASTSource, old_parameters,
                             dict(num_warps=4, waves_per_eu=2))
    matched_tiles = []
    for bm, bn, bk in ((64, 32, 32), (64, 64, 32)):
        params = dict(old_parameters, bm=bm, bn=bn, bk=bk)
        variant = compile_kernel(separate_accumulators, GluonASTSource, params,
                                 dict(num_warps=4, waves_per_eu=2))
        matched_tiles.append({"config": (bm, bn, bk, 4, 2), **variant})
    measurements = []
    for paired in (False, True):
        for config in CONFIGS:
            try:
                result = compile_kernel(gate_up_paired, ASTSource, constants(rows, config, paired),
                                        options(config, hip=True))
            except (CompilationError, OutOfResources, ValueError) as error:
                result = {"error": f"{type(error).__name__}: {str(error)[-420:]}"}
            measurements.append({"config": config, "paired_weight": paired, **result})
    if not any(row.get("mfma_instructions", 0) for row in measurements):
        raise RuntimeError("No candidate lowered to gfx90a MFMA")
    return {"rows": rows, "original_fused": control, "original_on_smaller_tiles": matched_tiles,
            "candidates": measurements}


def measure(rows, *, reverse=False, stride=832):
    if rows % (8 * max(config[0] for config in CONFIGS)):
        raise ValueError("Select a row count covering complete workgroup clusters")
    dtype = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((rows, 768), **dtype)
    w = torch.empty_strided((4096, 768), (stride, 1), **dtype)
    w.copy_(torch.randn(w.shape, **dtype) * .02)
    interleaved = torch.empty_strided(w.shape, w.stride(), **dtype)
    packed = torch.empty((rows, 4096), **dtype)
    activated = torch.empty((rows, 2048), **dtype)
    replay = torch.empty_like(activated)
    upstream = torch.randn(activated.shape, **dtype)

    def repack():
        interleaved[0::2].copy_(w[:2048])
        interleaved[1::2].copy_(w[2048:])

    def activate(target):
        count = target.numel()
        if torch.version.hip:
            waves = 8 if rows == 32768 else 4
            swiglu_vector[(count // 4096,)](packed, target, target, 2048, 4096, 4, waves, True, False,
                                           num_warps=waves)
        else:
            swiglu_forward[(count // 2048,)](packed, target, count, 2048, 2048, num_warps=8)

    def control():
        torch.mm(x, w.T, out=packed)
        activate(activated)

    padding_us = time_operator(repack)
    first = time_operator(control)
    control()
    expected = activated.clone()
    expected_packed = packed.clone()
    expected_gate_grad = swiglu_backward(expected_packed, upstream)
    reference_dx = expected_gate_grad @ w
    reference_dw = expected_gate_grad.T @ x
    fp32 = x[::1021].float() @ w.T.float()
    rows_report = []
    def relative(a, b):
        return float((a.float() - b.float()).norm() / b.float().norm())

    def exact(a, b):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))

    cases = [(paired, config) for paired in (False, True) for config in CONFIGS]
    for paired, config in reversed(cases) if reverse else cases:
        args_weight = interleaved if paired else w
        bm, bp, _, _, _ = config
        launch = gate_up_paired[(rows // bm * (2048 // bp),)]

        def run():
            launch(x, args_weight, packed, activated, **constants(rows, config, paired, stride),
                   **options(config, hip=bool(torch.version.hip)))

        try:
            elapsed = time_operator(run)
            activate(replay)
            grad = swiglu_backward(packed, upstream)
            dx, dw = grad @ w, grad.T @ x
            result = {"us": elapsed, "epilogue_bitwise_equal": exact(activated, replay),
                      "projection_bitwise_equal": exact(packed, expected_packed),
                      "dx_bitwise_equal": exact(dx, reference_dx), "dw_bitwise_equal": exact(dw, reference_dw),
                      "activation_relative_l2": relative(activated, expected),
                      "packed_fp32_sample_relative_l2": relative(packed[::1021], fp32),
                      "dx_relative_l2": relative(dx, reference_dx), "dw_relative_l2": relative(dw, reference_dw)}
            del grad, dx, dw
        except (CompilationError, OutOfResources, ValueError) as error:
            result = {"error": f"{type(error).__name__}: {str(error)[-420:]}"}
        rows_report.append({"config": config, "paired_weight": paired, **result})
    if not any(row.get("epilogue_bitwise_equal") for row in rows_report):
        raise RuntimeError("No candidate reproduced SwiGLU's BF16 rounding")
    return {"rows": rows, "baseline_us": [first, time_operator(control)], "weight_repack_us": padding_us,
            "candidates": rows_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", choices=(16384, 32768, 49152), default=(32768, 49152))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--stride", type=int, choices=(768, 832), default=832,
                        help="Runtime weight row stride in BF16 elements")
    parser.add_argument("--table", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.offline and torch.cuda.device_count() != 1:
        parser.error("Expose one GPU for runtime measurement")
    if args.offline and args.stride != 832:
        parser.error("The offline comparison uses the production gfx90a weight stride")
    if args.table is not None:
        from torch.cuda import tunable

        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.table)):
            parser.error("Could not load the supplied TunableOp table")
    target = "gfx90a offline compiler" if args.offline else torch.cuda.get_device_name()
    report = {"compilation_only": args.offline, "target": target, "triton": triton.__version__,
              "weight_stride": args.stride, "measurements": []}
    for rows in args.rows:
        if not args.offline:
            check_timing_gpu()
            torch.manual_seed(379)
        report["measurements"].append(offline(rows) if args.offline else
                                      measure(rows, reverse=args.reverse, stride=args.stride))
        if not args.offline:
            check_timing_gpu()
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

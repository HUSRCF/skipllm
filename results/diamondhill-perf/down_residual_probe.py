"""Replay the FineWeb Down projection with a BF16-rounded residual epilogue."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.compiler import ASTSource, CompilationError
from triton.runtime.errors import OutOfResources

from gate_up_paired_mfma_probe import compile_kernel
from gemm_probe import time_operator
from native_reader_gpu_availability import check_timing_gpu


@triton.jit
def down_residual(x, weight, residual, out, weight_stride: tl.constexpr, bm: tl.constexpr,
                  bn: tl.constexpr, bk: tl.constexpr, row_group: tl.constexpr, project_only: tl.constexpr):
    tile = tl.program_id(0)
    cols: tl.constexpr = 768 // bn
    row = (tile // (cols * row_group) * row_group + tile % row_group) * bm + tl.arange(0, bm)
    col = tile // row_group % cols * bn + tl.arange(0, bn)
    k = tl.arange(0, bk)
    offsets = row[:, None] * 768 + col[None, :]
    acc = tl.full((bm, bn), 0, tl.float32)
    for step in range(2048 // bk):
        inner = step * bk + k
        a = tl.load(x + row[:, None] * 2048 + inner[None, :])
        b = tl.load(weight + col[None, :] * weight_stride + inner[:, None])
        acc = tl.dot(a, b, acc)
    # The trainer's Down linear returns BF16 before its BF16 residual add.
    rounded = acc.to(tl.bfloat16)
    if project_only:
        tl.store(out + offsets, rounded)
    else:
        skip = tl.load(residual + offsets).to(tl.float32)
        tl.store(out + offsets, (skip + rounded.to(tl.float32)).to(tl.bfloat16))


# Rows, output columns, reduction tile, waves, pipeline stages, MFMA non-K dimension.
CONFIGS = (
    (64, 64, 32, 4, 1, 16), (64, 64, 32, 4, 2, 16),
    (64, 128, 32, 4, 2, 16), (64, 128, 64, 4, 2, 16),
    (128, 64, 32, 4, 1, 16), (128, 64, 32, 4, 2, 16),
    (128, 64, 64, 4, 2, 16), (128, 128, 32, 4, 2, 16),
    (128, 128, 64, 4, 2, 16), (128, 128, 64, 8, 2, 16),
    (64, 64, 32, 4, 1, 32), (64, 64, 32, 4, 2, 32),
    (64, 128, 32, 4, 2, 32), (64, 128, 64, 4, 2, 32),
    (128, 64, 32, 4, 1, 32), (128, 64, 32, 4, 2, 32),
    (128, 64, 64, 4, 2, 32), (128, 128, 32, 4, 2, 32),
    (128, 128, 64, 4, 2, 32), (128, 128, 64, 8, 2, 32),
    (128, 128, 32, 4, 3, 32), (256, 64, 32, 4, 2, 32),
    (128, 256, 32, 8, 2, 32), (256, 128, 32, 8, 2, 32),
)


def arguments(config, stride, *, hip):
    bm, bn, bk, warps, stages, matrix = config
    constants = dict(weight_stride=stride, bm=bm, bn=bn, bk=bk, row_group=8, project_only=False)
    options = dict(num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    if hip:
        options.update(matrix_instr_nonkdim=matrix, waves_per_eu=2)
    return constants, options


def measure(rows, stride, reverse):
    dtype = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn((rows, 2048), **dtype) * 0.25
    weight = torch.empty_strided((768, 2048), (stride, 1), **dtype)
    weight.copy_(torch.randn(weight.shape, **dtype) * 0.005)
    residual = torch.randn((rows, 768), **dtype) * 0.4
    projected = torch.empty_like(residual)
    output = torch.empty_like(residual)
    rounded_candidate = torch.empty_like(residual)

    def projection():
        torch.mm(x, weight.T, out=projected)

    def control():
        projection()
        torch.add(residual, projected, out=output)

    first = time_operator(control)
    projection_us = time_operator(projection)
    projected_ref = projected.clone()
    # Cancellation makes an incorrectly skipped intermediate BF16 cast visible even
    # where the final result is small. Both amplitudes appear in the same replay.
    residual[::7] = -projected_ref[::7]
    control()
    cancellation = output.clone()
    residual[::7] = torch.randn(residual[::7].shape, **dtype) * 0.4
    control()
    expected = output.clone()
    sample = x[::1021].float() @ weight.T.float()
    sample_rounded = (residual[::1021] + sample.bfloat16()).float()
    hip = bool(torch.version.hip)
    # The MFMA dimension affects the AMD lowering only.
    configurations = tuple(c for c in CONFIGS if hip or c[-1] == 32)
    results = []
    for config in reversed(configurations) if reverse else configurations:
        constants, options = arguments(config, stride, hip=hip)
        bm, bn = constants["bm"], constants["bn"]
        if rows % (bm * constants["row_group"]):
            raise ValueError("The launch requires complete row groups")
        launch = down_residual[(rows // bm * (768 // bn),)]

        def candidate():
            launch(x, weight, residual, output, **constants, **options)

        try:
            elapsed = time_operator(candidate)
            diff = output.float() - expected.float()
            error = (output[::1021].float() - sample_rounded).norm() / sample_rounded.norm()
            pure_projection = {**constants, "project_only": True}
            launch(x, weight, residual, rounded_candidate, **pure_projection, **options)
            replay = residual + rounded_candidate
            entry = dict(us=elapsed, output_bitwise_equal=torch.equal(output.view(torch.int16),
                                                                      expected.view(torch.int16)),
                         different_elements=int(torch.count_nonzero(diff)), max_abs=float(diff.abs().max()),
                         epilogue_bitwise_equal=torch.equal(output.view(torch.int16), replay.view(torch.int16)),
                         different_projection_elements=int(torch.count_nonzero(projected_ref != rounded_candidate)),
                         fp32_sample_relative_l2=float(error))
            residual_buffer = residual[::7].clone()
            residual[::7] = -projected_ref[::7]
            try:
                candidate()
                entry["cancellation_bitwise_equal"] = torch.equal(output.view(torch.int16),
                                                                   cancellation.view(torch.int16))
                entry["cancellation_nonzero"] = int(torch.count_nonzero(output[::7]))
            finally:
                residual[::7] = residual_buffer
        except (CompilationError, OutOfResources) as error:
            entry = {"error": f"{type(error).__name__}: {str(error)[-420:]}"}
        results.append(dict(config=config, **entry))
    return dict(rows=rows, control_us=[first, time_operator(control)], projection_us=projection_us, results=results)


def offline(stride):
    results = []
    for config in CONFIGS:
        constants, options = arguments(config, stride, hip=True)
        try:
            resources = compile_kernel(down_residual, ASTSource, constants, options)
        except (CompilationError, OutOfResources) as error:
            resources = {"error": f"{type(error).__name__}: {str(error)[-420:]}"}
        results.append(dict(config=config, **resources))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--rows", type=int, nargs="+", choices=(32768, 49152), default=(32768, 49152))
    parser.add_argument("--stride", type=int, choices=(2048, 2112), default=2112)
    parser.add_argument("--table", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.offline and torch.cuda.device_count() != 1:
        parser.error("Expose one idle GPU")
    if args.table is not None:
        from torch.cuda import tunable

        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.table)):
            parser.error("Could not load the supplied TunableOp table")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    target = "gfx90a offline compiler" if args.offline else torch.cuda.get_device_name()
    report = dict(target=target, triton=triton.__version__, weight_stride=args.stride, measurements=[])
    if args.offline:
        report["measurements"] = offline(args.stride)
    else:
        for rows in args.rows:
            check_timing_gpu()
            torch.manual_seed(379)
            report["measurements"].append(measure(rows, args.stride, args.reverse))
        check_timing_gpu()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

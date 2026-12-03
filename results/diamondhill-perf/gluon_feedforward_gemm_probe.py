"""Measure explicit gfx90a MFMA layouts against the padded FineWeb FFN GEMMs."""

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
from triton.runtime.errors import OutOfResources

from ffn_stride_probe import shape_for
from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import projection_matrices


@gluon.jit
def project(x, w, out, m: gl.constexpr, n: gl.constexpr, k: gl.constexpr,
            xs: gl.constexpr, ws: gl.constexpr, bm: gl.constexpr, bn: gl.constexpr, bk: gl.constexpr,
            chunk_rows: gl.constexpr, vector: gl.constexpr, instruction: gl.constexpr,
            wave_shape: gl.constexpr, pipeline: gl.constexpr, native_transpose: gl.constexpr,
            indirect_load: gl.constexpr):
    work = gl.program_id(0)
    row_tiles: gl.constexpr = m // bm
    col_tiles: gl.constexpr = n // bn
    group = work // (chunk_rows * col_tiles) * chunk_rows
    live_rows = gl.minimum(chunk_rows, row_tiles - group)
    in_group = work % (chunk_rows * col_tiles)
    start_m = (group + in_group % live_rows) * bm
    start_n = (in_group // live_rows) * bn
    waves: gl.constexpr = wave_shape[0] * wave_shape[1]
    mem: gl.constexpr = gl.BlockedLayout([1, vector], [vector, 64 // vector], [waves, 1], [1, 0])
    acc_layout: gl.constexpr = AMDMFMALayout(2, [instruction[0], instruction[1], instruction[2]],
                                           native_transpose, [wave_shape[0], wave_shape[1]])
    layout_a: gl.constexpr = gl.DotOperandLayout(0, acc_layout, 4)
    layout_b: gl.constexpr = gl.DotOperandLayout(1, acc_layout, 4)
    direct_a: gl.constexpr = layout_a if indirect_load else mem
    direct_b: gl.constexpr = layout_b if indirect_load else gl.BlockedLayout(
        [vector, 1], [64 // vector, vector], [1, waves], [0, 1],
    )
    pos_m = gl.arange(0, bm, layout=gl.SliceLayout(1, direct_a))
    pos_n = gl.arange(0, bn, layout=gl.SliceLayout(0, direct_b))
    rk_a = gl.arange(0, bk, layout=gl.SliceLayout(0, direct_a))
    rk_b = gl.arange(0, bk, layout=gl.SliceLayout(1, direct_b))
    ao = pos_m[:, None] * xs + rk_a[None, :]
    bo = rk_b[:, None] + pos_n[None, :] * ws
    acc = gl.full((bm, bn), 0, gl.float32, acc_layout)
    x_base = x + start_m * xs
    w_base = w + start_n * ws
    if pipeline:
        a = buffer_load(x_base, ao)
        b = buffer_load(w_base, bo)
        for tile in range(1, k // bk):
            upcoming_a = buffer_load(x_base + tile * bk, ao)
            upcoming_b = buffer_load(w_base + tile * bk, bo)
            acc = mfma(gl.convert_layout(a, layout_a), gl.convert_layout(b, layout_b), acc)
            a, b = upcoming_a, upcoming_b
        acc = mfma(gl.convert_layout(a, layout_a), gl.convert_layout(b, layout_b), acc)
    else:
        for tile in range(k // bk):
            a = buffer_load(x_base + tile * bk, ao)
            b = buffer_load(w_base + tile * bk, bo)
            acc = mfma(gl.convert_layout(a, layout_a), gl.convert_layout(b, layout_b), acc)
    store: gl.constexpr = gl.BlockedLayout([1, vector], [vector, 64 // vector], [waves, 1], [1, 0])
    mi = gl.arange(0, bm, layout=gl.SliceLayout(1, store))
    ni = gl.arange(0, bn, layout=gl.SliceLayout(0, store))
    buffer_store(gl.convert_layout(acc.to(gl.bfloat16), store), out + start_m * n + start_n,
                 mi[:, None] * n + ni[None, :])


def candidates():
    for bm, bn, bk, wave, instruction in (
        (128, 128, 32, (2, 2), (32, 32, 8)),
        (128, 128, 64, (2, 2), (32, 32, 8)),
        (128, 256, 32, (2, 2), (32, 32, 8)),
        (256, 128, 32, (2, 2), (32, 32, 8)),
        (128, 128, 64, (4, 1), (16, 16, 16)),
        (128, 64, 64, (4, 1), (16, 16, 16)),
        (128, 128, 32, (2, 2), (16, 16, 16)),
        (128, 256, 32, (2, 4), (32, 32, 8)),
    ):
        for grouping, vector, stages, transpose, direct in (
            (8, 8, False, True, False), (8, 8, True, True, False), (16, 4, True, True, False),
            (8, 8, False, True, True), (8, 8, True, True, True), (8, 8, True, False, False),
        ):
            yield bm, bn, bk, grouping, vector, instruction, wave, stages, transpose, direct


def measure(shape, rows, progress):
    shape = shape_for(shape, "right", 64)
    left, right, output = shape.left, shape.right, shape.out
    m, k = left.shape
    n = right.size(1)

    def baseline():
        torch.mm(left, right, out=output)

    before = time_operator(baseline)
    reference = output.clone()
    results = []
    for settings in candidates():
        bm, bn, bk, _, _, _, waves, _, _, _ = settings
        if m % bm or n % bn or k % bk:
            continue

        def run():
            return project[(m // bm * (n // bn),)](left, right, output, m, n, k, left.stride(0),
                                                    right.stride(1), *settings,
                                                    num_warps=waves[0] * waves[1], waves_per_eu=2)
        try:
            kernel = run()
            result = {"us": time_operator(run), "fp32_sample_relative_l2": check_fp32(output, left, right),
                      "bitwise_equal": torch.equal(reference.view(torch.int16), output.view(torch.int16)),
                      "registers": kernel.n_regs}
        except (CompilationError, OutOfResources, ValueError) as error:
            result = {"error": f"{type(error).__name__}: {str(error)[-350:]}"}
        results.append({"config": settings, **result})
        print(json.dumps({"rows": rows, "projection": shape.name, **results[-1]}), flush=True)
    progress.append({"rows": rows, "projection": shape.name, "baseline_us": [before, time_operator(baseline)],
                     "candidates": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--direction", choices=("gate-up-forward", "down-forward"), required=True)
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
    shape = next(item for item in projection_matrices(args.rows) if item.name == args.direction)
    results = []
    measure(shape, args.rows, results)
    args.out.write_text(json.dumps(results[0], indent=2, allow_nan=False) + "\n")
    if not any("us" in result for result in results[0]["candidates"]):
        raise RuntimeError("No valid Gluon configuration was measured")


if __name__ == "__main__":
    main()

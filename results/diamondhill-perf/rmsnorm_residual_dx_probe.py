"""Replay the trained FineWeb residual RMSNorm pullback with multiple rows per workgroup."""

import argparse
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.cuda import tunable
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource

from attention_delta_probe import compile_gfx90a
from ffn_gradient_orientation_probe import kernels
from gemm_probe import time_operator
from rmsnorm_schedule_probe import kernel_module


KERNEL = "triton_per_fused__fused_rms_norm__fused_rms_norm_backward__to_copy__unsafe_view_add_0"
WIDTH = 768
SETTINGS = tuple((waves, width) for waves in (1, 2, 4, 8) for width in (1, 2, 4, 8))


@gluon.jit
def residual_dx(a, b, inverse, incoming, weight, residual, output, waves: gl.constexpr, pack: gl.constexpr):
    # Each wave owns a complete reduction row, independent of other waves in the workgroup.
    layout: gl.constexpr = gl.BlockedLayout([1, pack], [1, 64], [waves, 1], [1, 0])
    row = gl.program_id(0) * waves + gl.arange(0, waves, layout=gl.SliceLayout(1, layout))
    col = gl.arange(0, 1024, layout=gl.SliceLayout(0, layout))
    address = row[:, None] * 768 + col[None, :]
    mask = col[None, :] < 768
    z = gl.load(a + address, mask, 0.).to(gl.float32) + gl.load(b + address, mask, 0.).to(gl.float32)
    inv = gl.load(inverse + row)[:, None]
    scaled = z * inv
    weighted = gl.load(incoming + address, mask, 0.).to(gl.float32) * gl.load(weight + col, col < 768, 0.)[None, :]
    dot = gl.sum(gl.where(mask, scaled * weighted, 0.), 1)
    correction = (scaled * (1. / 768)) * dot[:, None]
    grad = (weighted - correction) * inv
    bypass = gl.load(residual + address, mask, 0.).to(gl.float32)
    gl.store(output + address, bypass + grad, mask)


def reference_source(directory, rows):
    signature = f"def {KERNEL}(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1,"
    for path in sorted(directory.glob("*/*.py")):
        text = path.read_text()
        if signature not in text or f"xnumel = {rows}\n" not in text:
            continue
        for statement in ast.parse(text).body:
            if not isinstance(statement, ast.Assign) or not isinstance(statement.value, ast.Call):
                continue
            args = statement.value.args
            if len(args) >= 2 and isinstance(args[1], ast.Constant) and isinstance(args[1].value, str):
                source = args[1].value
                if signature in source and f"xnumel = {rows}\n" in source:
                    return source
    raise ValueError(f"No compiled {KERNEL} for {rows} rows in {directory}")


def offline():
    return [dict(waves=waves, pack=pack, **compile_gfx90a(
        residual_dx, dict(waves=waves, pack=pack), {"inverse", "weight"},
        dict(num_warps=waves, enable_fp_fusion=True), source_type=GluonASTSource)) for waves, pack in SETTINGS]


def concurrent(rows, reverse, incoming, expected, output, stock, candidate, exact):
    ffn = next(shape for shape in kernels(rows, "dw") if shape.name == "gate-up")
    gradient = ffn.left.T
    weights = torch.randn_like(ffn.out)
    accumulation = torch.zeros_like(ffn.out, dtype=torch.float32)
    main, side = torch.cuda.current_stream(), torch.cuda.Stream()

    def chain(operation):
        side.wait_stream(main)
        with torch.cuda.stream(side):
            torch.mm(ffn.left, ffn.right, out=ffn.out)
            accumulation.add_(ffn.out)
        torch.mm(gradient, weights, out=incoming)
        operation()
        torch.mm(gradient, weights, out=incoming)
        main.wait_stream(side)

    reports = []
    for row in exact:
        config = row["waves"], row["pack"]
        order = ("candidate", "stock") if reverse else ("stock", "candidate")
        operations = {"stock": stock, "candidate": lambda: candidate(*config)}
        measured = {name: [] for name in order}
        for name in (*order, *order[::-1]):
            measured[name].append(time_operator(lambda: chain(operations[name])))
        mismatch = int(torch.count_nonzero(output.view(torch.int16) != expected.view(torch.int16)))
        reports.append(dict(config=config, paired_us=measured, mismatches=mismatch))
    return reports


def benchmark(reference, rows, reverse, *, with_gemm):
    device = torch.device("cuda")
    matrices = [torch.randn((rows, WIDTH), dtype=torch.bfloat16, device=device) for _ in range(4)]
    a, b, incoming, residual = matrices
    inverse = (torch.rand(rows, device=device) + .5) * 2
    weight = torch.randn((WIDTH,), device=device) * .25 + 1
    expected, output = torch.empty_like(a), torch.empty_like(a)
    inputs = a, b, inverse, incoming, weight, residual
    stream = torch._C._cuda_getCurrentRawStream(0)

    def stock():
        reference.run(*inputs, expected, rows, WIDTH, stream=stream)

    def candidate(waves, pack):
        return residual_dx[(rows // waves,)](*inputs, output, waves, pack, num_warps=waves, enable_fp_fusion=True)

    def compare():
        diff = (expected.view(torch.int16) != output.view(torch.int16)).count_nonzero().item()
        fp32_error = 0.0 if not diff else float((expected.float() - output.float()).norm() / expected.float().norm())
        return dict(mismatches=diff, relative_l2=fp32_error)

    control = time_operator(stock)
    settings = SETTINGS[::-1] if reverse else SETTINGS
    results = []
    for waves, pack in settings:
        kernel = candidate(waves, pack)
        results.append(dict(waves=waves, pack=pack, **compare(), us=time_operator(lambda: candidate(waves, pack)),
                            registers=kernel.n_regs, spills=kernel.n_spills, lds_bytes=kernel.metadata.shared))
    exact = [row for row in results if row["mismatches"] == 0]
    checks, paired, overlap = [], None, None
    if exact:
        best = min(exact, key=lambda row: row["us"])
        config = best["waves"], best["pack"]
        order = ("candidate", "stock") if reverse else ("stock", "candidate")
        paired = {name: [] for name in order}
        for mode in (*order, *order[::-1]):
            paired[mode].append(time_operator(stock if mode == "stock" else lambda: candidate(*config)))
        if with_gemm:
            overlap = concurrent(rows, reverse, incoming, expected, output, stock, candidate, exact)
        b.copy_((-a.float() + .02 * b.float()).to(torch.bfloat16))
        stock()
        candidate(*config)
        checks.append(dict(case="cancellation", **compare()))
        residual.copy_(torch.copysign(torch.zeros_like(residual), residual))
        incoming.zero_()
        stock()
        candidate(*config)
        checks.append(dict(case="signed-zero", **compare()))
    return dict(rows=rows, baseline_config=str(reference.launchers[0].config), stock_us=control,
                trials=results, stress=checks, paired_us=paired, concurrent=overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/torchinductor_pc"))
    parser.add_argument("--rows", type=int, choices=(32768, 49152))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--table", type=Path, help="Also replay the RMSNorm alongside the tuned FFN GEMMs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.offline:
        report = offline()
    else:
        if args.rows is None or not torch.version.hip or torch.cuda.device_count() != 1:
            parser.error("Supply --rows and expose exactly one ROCm GCD for a GPU run")
        if args.table:
            tunable.set_filename("/dev/null")
            tunable.enable(True)
            tunable.tuning_enable(False)
            if not tunable.read_file(str(args.table)):
                raise RuntimeError(f"Cannot load the training tuning table {args.table}")
        torch.manual_seed(379)
        source = reference_source(args.cache, args.rows)
        with TemporaryDirectory(prefix="rmsnorm-residual-dx-") as directory:
            reference = kernel_module(Path(directory) / "original.py", source, KERNEL)
            report = benchmark(reference, args.rows, args.reverse, with_gemm=args.table is not None)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

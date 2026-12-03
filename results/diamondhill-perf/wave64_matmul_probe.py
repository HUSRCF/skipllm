"""Screen gfx90a BF16 MFMA tiles with the FP32 weight cast inside the kernel."""

import argparse
import json
import re
import statistics
from pathlib import Path

import torch
import triton
from torch.nn import functional as F
from triton import language as tl


@triton.jit
def mfma_linear(xs, ws, ys, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
                xm: tl.constexpr, xk: tl.constexpr, wn: tl.constexpr, wk: tl.constexpr,
                bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    columns = tl.cdiv(n, bn)
    row = tl.program_id(0) // columns * bm + tl.arange(0, bm)
    col = tl.program_id(0) % columns * bn + tl.arange(0, bn)
    inner = tl.arange(0, bk)
    acc = tl.full((bm, bn), 0, tl.float32)
    for block in range(tl.cdiv(k, bk)):
        offset = block * bk + inner
        a = tl.load(xs + row[:, None] * xm + offset[None, :] * xk,
                    (row[:, None] < m) & (offset[None, :] < k), 0).to(tl.bfloat16)
        b = tl.load(ws + col[None, :] * wn + offset[:, None] * wk,
                    (col[None, :] < n) & (offset[:, None] < k), 0).to(tl.bfloat16)
        acc = tl.dot(a, b, acc)
    tl.store(ys + row[:, None] * n + col[None, :], acc, (row[:, None] < m) & (col[None, :] < n))


TILES = (
    (32, 32, 32, 4, 16, 2), (32, 64, 32, 4, 16, 2), (64, 32, 32, 4, 16, 2),
    (64, 64, 32, 4, 16, 2), (64, 64, 64, 4, 16, 2), (64, 64, 32, 4, 32, 2),
    (64, 128, 32, 4, 16, 2), (128, 64, 32, 4, 16, 2), (128, 64, 64, 4, 32, 1),
)


def linear(x, w, tile, *, get_kernel=False):
    m, k = x.shape
    n = w.size(0)
    bm, bn, bk, warps, mfma, waves = tile
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    kernel = mfma_linear[grid](x, w, out, m, n, k, *x.stride(), *w.stride(), bm, bn, bk,
                             num_warps=warps, num_stages=2, matrix_instr_nonkdim=mfma, waves_per_eu=waves)
    return (out, kernel) if get_kernel else out


def time_operator(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(12):
                fn()
        readings = []
        for _ in range(3):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(16):
                graph.replay()
            end.record()
            end.synchronize()
            readings.append(start.elapsed_time(end) * 1000 / 192)
    return statistics.median(readings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tuning", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(147)
    if torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx90a"):
        raise RuntimeError("Select one gfx90a device")
    from torch.cuda import tunable

    if args.tuning:
        tunable.set_filename(str(args.out.with_suffix(".cache.csv")))
        tunable.tuning_enable(False)
        if not tunable.read_file(str(args.tuning)):
            raise ValueError(f"Cannot load {args.tuning}")
    rows = []
    for name, m, n, k, transposed in (
        ("narrow-q", 2232, 192, 192, False), ("narrow-ffn-down", 2232, 192, 576, False),
        ("narrow-ffn-up", 2232, 1152, 192, False), ("narrow-ffn-up-dx", 2232, 192, 1152, True),
        ("web-q", 4096, 768, 768, False), ("web-ffn-down", 4096, 768, 2048, False),
    ):
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        w = torch.randn((k, n) if transposed else (n, k), dtype=torch.float32, device="cuda")
        if transposed:
            w = w.T
        cached = w.bfloat16()
        reference = F.linear(x, cached)
        baselines = {}
        for blas in ("cublas", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(blas)
            baselines[blas] = dict(cached_us=time_operator(lambda: F.linear(x, cached)),
                                   cast_and_gemm_us=time_operator(lambda: F.linear(x, w.bfloat16())))
        if args.tuning:
            torch.backends.cuda.preferred_blas_library("cublas")
            tunable.enable(True)
            baselines["tuned"] = dict(cached_us=time_operator(lambda: F.linear(x, cached)),
                                       cast_and_gemm_us=time_operator(lambda: F.linear(x, w.bfloat16())))
            tunable.enable(False)
        candidates = []
        for tile in TILES:
            trial, kernel = linear(x, w, tile, get_kernel=True)
            error = float((trial.float() - reference.float()).norm() / reference.float().norm())
            if error > .01:
                raise FloatingPointError(f"{name} tile {tile} relative L2 {error}")
            instructions = sorted(set(re.findall(r"\bv_mfma_\w+", kernel.asm.get("amdgcn", ""))))
            candidates.append(dict(tile=tile, us=time_operator(lambda: linear(x, w, tile)), relative_l2=error,
                                   matrix_instructions=instructions))
        selected = min(candidates, key=lambda row: row["us"])
        rows.append(dict(name=name, dimensions=(m, n, k), transposed=transposed, baselines=baselines,
                         selected=selected, candidates=candidates))
        print(name, "best", selected, "BLAS", baselines, flush=True)
    args.out.write_text(json.dumps(dict(torch=str(torch.__version__), triton=triton.__version__, rows=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()

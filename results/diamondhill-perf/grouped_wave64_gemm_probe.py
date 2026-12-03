"""Screen direct and two-pass Wave64 BF16 GEMMs at the real training layouts."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.cuda import tunable
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import projection_matrices


@triton.jit
def wave_gemm(a, b, out, m: tl.constexpr, n: tl.constexpr, k: tl.constexpr,
              am: tl.constexpr, ak: tl.constexpr, bk: tl.constexpr, bn: tl.constexpr,
              tm: tl.constexpr, tn: tl.constexpr, tk: tl.constexpr,
              group: tl.constexpr, splits: tl.constexpr):
    tiles_m: tl.constexpr = m // tm
    tiles_n: tl.constexpr = n // tn
    pid = tl.program_id(0)
    split = tl.program_id(1)
    group_start = pid // (group * tiles_n) * group
    group_rows = tl.minimum(group, tiles_m - group_start)
    grouped_id = pid % (group * tiles_n)
    block_m = group_start + grouped_id % group_rows
    block_n = grouped_id // group_rows
    row = block_m * tm + tl.arange(0, tm)
    col = block_n * tn + tl.arange(0, tn)
    reduction = split * (k // splits) + tl.arange(0, tk)
    lhs = a + row[:, None] * am + reduction[None, :] * ak
    rhs = b + reduction[:, None] * bk + col[None, :] * bn
    acc = tl.full((tm, tn), 0., tl.float32)
    for step in range(k // (tk * splits)):
        left = tl.load(lhs + step * tk * ak)
        right = tl.load(rhs + step * tk * bk)
        acc = tl.dot(left, right, acc)
    tl.store(out + split * m * n + row[:, None] * n + col[None, :], acc)


@triton.jit
def merge_split(partials, out, cells: tl.constexpr, splits: tl.constexpr,
                width: tl.constexpr):
    row = tl.arange(0, splits)
    col = tl.program_id(0) * width + tl.arange(0, width)
    pieces = tl.load(partials + row[:, None] * cells + col[None, :], col[None, :] < cells, 0.)
    tl.store(out + col, tl.sum(pieces, 0), col < cells)


def geometries(dw):
    if dw:
        tiles = ((32,64,32,4,16,2), (64,64,32,4,16,2), (64,64,64,4,16,2),
                 (128,64,64,4,32,1), (64,128,64,4,32,1), (128,128,32,4,32,2),
                 (128,64,32,4,32,2), (128,128,64,4,16,2))
        return [(m,n,k,w,mma,kpack,4,stage,2,split)
                for m,n,k,w,mma,kpack in tiles for split in (2,4,8,16,32)
                for stage in (2,3)]
    tiles = ((64,64,32,4,16,2), (64,128,32,4,16,2), (128,64,32,4,16,2),
             (128,128,32,4,16,2), (128,128,64,4,16,2), (128,256,32,4,32,1),
             (256,128,32,4,32,1), (256,64,64,4,32,1), (128,64,64,4,32,2),
             (128,128,64,4,32,1), (64,128,64,4,32,2))
    return [(m,n,k,w,mma,kpack,group,stage,waves,1)
            for m,n,k,w,mma,kpack in tiles for stage in (2,3)
            for group,waves in ((4,2),(8,1),(8,2))]


def projected_gemm(left, right, out, workspace, cfg):
    tm, tn, tk, warps, mfma, kpack, group, stages, waves, splits = cfg
    m, k = left.shape
    n = right.size(1)
    if m % tm or n % tn or k % (tk * splits):
        raise ValueError("An unmasked tile crossed a matrix boundary")
    final = out if splits == 1 else workspace
    kernel = wave_gemm[(m // tm * (n // tn), splits)](
        left, right, final, m, n, k, *left.stride(), *right.stride(),
        tm, tn, tk, group, splits, num_warps=warps, matrix_instr_nonkdim=mfma,
        kpack=kpack, num_stages=stages, waves_per_eu=waves,
    )
    if splits != 1:
        merge_split[(triton.cdiv(m * n, 256),)](workspace, out, m * n, splits, 256, num_warps=4)
    return kernel


def approximate_error(out, reference):
    if out.stride()!=reference.stride():
        raise ValueError("Unexpected GEMM layout")
    delta = torch.zeros((), device=out.device)
    norm = torch.zeros_like(delta)
    for page, control in zip(out.flatten().split(2**21), reference.flatten().split(2**21), strict=True):
        a, b = page.float(), control.float()
        delta += (a-b).square().sum()
        norm += b.square().sum()
    return (delta / norm).sqrt().item()


def scan(shape, reference_us):
    reference = shape.out.clone()
    left, right, out = shape.left, shape.right, shape.out
    m, k = left.shape
    n = right.size(1)
    configs = geometries(shape.name.endswith("-dw"))
    workspace = torch.empty(32 * m * n, dtype=torch.float32, device=out.device) if shape.name.endswith("-dw") else None
    candidates = []
    for cfg in configs:
        if m % cfg[0] or n % cfg[1] or k % (cfg[2]*cfg[-1]):
            continue

        def launch():
            return projected_gemm(left, right, out, workspace, cfg)

        try:
            kernel = launch()
            val = check_fp32(out, left, right)
            us = time_operator(launch)
            candidates.append(dict(config=cfg, us=us, sampled_fp32_l2=val,
                                   registers=kernel.n_regs, spills=kernel.n_spills))
        except (CompilationError, OutOfResources) as error:
            candidates.append(dict(config=cfg, error=type(error).__name__))
    selected = sorted((row for row in candidates if "us" in row), key=lambda row: row["us"])[:4]
    for row in selected:
        projected_gemm(left,right,out,workspace,row["config"])
        row["relative_l2"] = approximate_error(out,reference)
        row["bitwise"] = torch.equal(reference.view(torch.int16), out.view(torch.int16))
    return dict(name=shape.name, problem=(m,n,k), production_us=reference_us, best=selected, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--directions", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx90a"):
        parser.error("Select one gfx90a device")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.set_filename("/dev/null")
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot read the production tuning table {args.table}")
    found = []
    for shape in projection_matrices(args.rows):
        if shape.name in args.directions:
            baseline_us = time_operator(lambda: torch.mm(shape.left, shape.right, out=shape.out))
            row = scan(shape, baseline_us)
            found.append(row)
            print(json.dumps({k:v for k,v in row.items() if k!="candidates"}), flush=True)
            args.out.write_text(json.dumps(found, indent=2) + "\n")
    if len(found)!=len(args.directions):
        raise ValueError("An unknown projection was requested")


if __name__ == "__main__":
    main()

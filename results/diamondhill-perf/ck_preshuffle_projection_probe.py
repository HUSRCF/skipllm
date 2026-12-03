"""Time CK B-preshuffle with real projection shapes and include one pack per update."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
import triton
from triton import language as tl
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import projection_matrices


@triton.jit
def rearrange(source, packed, count: tl.constexpr, k: tl.constexpr,
              stride_k: tl.constexpr, stride_n: tl.constexpr, n_lane: tl.constexpr,
              k_pack: tl.constexpr, block: tl.constexpr):
    linear = tl.program_id(0) * block + tl.arange(0, block)
    lane = (linear // k_pack) % 64
    k_lane: tl.constexpr = 64 // n_lane
    k_group = (linear // (64 * k_pack)) % (k // (k_lane * k_pack))
    inner_k = (k_group * k_lane + lane // n_lane) * k_pack + linear % k_pack
    column = (linear // (n_lane * k)) * n_lane + lane % n_lane
    values = tl.load(source + inner_k * stride_k + column * stride_n, linear < count, 0)
    tl.store(packed + linear, values, linear < count)


def check_layout(function, variant, gemm, base, reference):
    left, right, output = gemm.left, gemm.right, gemm.out
    m, n = output.shape
    k = left.size(1)
    dimensions = variant, m, n, k
    code = function(*dimensions, None, None, None, None)
    lanes, k_pack = divmod(code, 256)
    if not lanes or not k_pack:
        return dict(variant=variant, status="invalid layout")
    if n % lanes or k % (64 // lanes * k_pack):
        return dict(variant=variant, status="unaligned layout", n_lane=lanes, k_pack=k_pack)
    packed = torch.empty(right.numel(), dtype=right.dtype, device=right.device)

    def pack():
        rearrange[(triton.cdiv(right.numel(), 4096),)](
            right, packed, right.numel(), k, *right.stride(), lanes, k_pack, 4096, num_warps=4)

    def launch():
        return function(*dimensions, left.data_ptr(), packed.data_ptr(), output.data_ptr(),
                        torch.cuda.current_stream().cuda_stream)

    pack()
    status = launch()
    if status:
        return dict(variant=variant, status=status, n_lane=lanes, k_pack=k_pack)
    try:
        error = check_fp32(output, left, right)
    except ValueError as error:
        return dict(variant=variant, status=str(error), n_lane=lanes, k_pack=k_pack)
    bitwise = torch.equal(reference.view(torch.int16), output.view(torch.int16))
    pack_us = time_operator(pack)
    compute_us = time_operator(launch)
    return dict(variant=variant, n_lane=lanes, k_pack=k_pack, fp32_l2=error, bitwise=bitwise,
                compute_us=compute_us, pack_us=pack_us, amortized_us=compute_us + pack_us / 11,
                relative_time=(compute_us + pack_us / 11) / base)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(49152, 32768))
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--variants", type=int, nargs="+", default=range(8))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    function = ct.CDLL(str(args.library.resolve())).projection_ck_preshuffled
    function.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 4
    function.restype = ct.c_int
    report = []
    for rows in args.rows:
        for problem in projection_matrices(rows):
            if problem.name.endswith("-dw") or args.only and problem.name not in args.only:
                continue
            base_us = time_operator(lambda: torch.mm(problem.left, problem.right, out=problem.out))
            expected = problem.out.clone()
            candidates = [check_layout(function, variant, problem, base_us, expected) for variant in args.variants]
            fastest = min((row for row in candidates if "amortized_us" in row),
                          key=lambda row: row["amortized_us"], default=None)
            row = dict(name=problem.name, rows=rows, production_us=base_us, best=fastest, candidates=candidates)
            report.append(row)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

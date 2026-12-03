"""Enumerate Tensile GEMM solutions for the measured FineWeb projection and head shapes."""

import argparse
import csv
import ctypes as ct
import json
import os
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import matrices, projection_matrices


class Rocblas:
    def __init__(self, workspace_mib):
        # Reuse the same loaded binary as PyTorch. Identical sonames from a
        # different ROCm distribution can have incompatible solution IDs.
        self.lib = ct.CDLL("librocblas.so.5", mode=os.RTLD_NOLOAD)
        loaded = {line.rsplit(maxsplit=1)[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                  if "/librocblas.so." in line}
        if len(loaded) != 1:
            raise RuntimeError(f"Expected exactly one loaded rocBLAS image, found {sorted(loaded)}")
        self.path = loaded.pop()
        self.handle = ct.c_void_p()
        i32, ptr = ct.c_int, ct.c_void_p
        self.lib.rocblas_create_handle.argtypes = [ct.POINTER(ptr)]
        self.lib.rocblas_destroy_handle.argtypes = [ptr]
        self.lib.rocblas_set_stream.argtypes = [ptr, ptr]
        self.lib.rocblas_set_device_memory_size.argtypes = [ptr, ct.c_size_t]
        gemm_args = [ptr] + [i32] * 5 + [ptr, ptr, i32, i32, ptr, i32, i32, ptr,
                                          ptr, i32, i32, ptr, i32, i32, i32, i32]
        self.lib.rocblas_gemm_ex_get_solutions.argtypes = gemm_args + [ct.c_uint32, ct.POINTER(i32), ct.POINTER(i32)]
        self.lib.rocblas_gemm_ex.argtypes = gemm_args + [i32, ct.c_uint32]
        self.check(self.lib.rocblas_create_handle(ct.byref(self.handle)))
        self.check(self.lib.rocblas_set_stream(self.handle, torch.cuda.current_stream().cuda_stream))
        self.check(self.lib.rocblas_set_device_memory_size(self.handle, workspace_mib * 2**20))
        self.one, self.zero = ct.c_float(1), ct.c_float(0)

    @staticmethod
    def check(status):
        if status != 0:
            raise RuntimeError(f"rocBLAS status {status}")

    def args(self, shape):
        m, n, k, ta, tb, lda, ldb, ldc = shape.signature()[2]
        a, b, c = shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr()
        # The public ABI uses 111/112 for N/T, 168 for BF16, and 151 for FP32.
        return (self.handle, 111 + ta, 111 + tb, m, n, k, ct.byref(self.one),
                a, 168, lda, b, 168, ldb, ct.byref(self.zero), c, 168, ldc,
                c, 168, ldc, 151, 1)

    def solutions(self, args):
        count = ct.c_int()
        self.check(self.lib.rocblas_gemm_ex_get_solutions(*args, 0, None, ct.byref(count)))
        ids = (ct.c_int * count.value)()
        self.check(self.lib.rocblas_gemm_ex_get_solutions(*args, 0, ids, ct.byref(count)))
        return [index for index in ids[:count.value] if index < 0]

    def launch(self, args, index):
        return self.lib.rocblas_gemm_ex(*args, index, 0)

    def close(self):
        self.check(self.lib.rocblas_destroy_handle(self.handle))


def benchmark(shape, blas, incumbent):
    args = blas.args(shape)
    indices = blas.solutions(args)
    baseline = lambda: torch.mm(shape.left, shape.right, out=shape.out)
    reference_entry = "pytorch"
    try:
        reference_us = time_operator(baseline)
    except RuntimeError as error:
        prefix = "Gemm_Rocblas_"
        if "iter != ops_.end()" not in str(error) or not incumbent.startswith(prefix):
            raise
        # A tuned rocBLAS entry may be absent from the direct out= dispatcher's
        # operation list. Replay that exact solution through the public API.
        index = int(incumbent.removeprefix(prefix))
        reference_us = time_operator(lambda: blas.check(blas.launch(args, index)))
        reference_entry = "rocblas_explicit_index"
    reference = shape.out.clone()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    trials, failures = [], {}
    for index in indices:
        status = blas.launch(args, index)
        if status:
            failures[status] = failures.get(status, 0) + 1
            continue
        start.record()
        for _ in range(2):
            blas.check(blas.launch(args, index))
        end.record()
        end.synchronize()
        trials.append((start.elapsed_time(end) * 500, index))
    best = []
    for _, index in sorted(trials)[:8]:
        us = time_operator(lambda: blas.check(blas.launch(args, index)))
        error = check_fp32(shape.out, shape.left, shape.right)
        best.append(dict(index=index, us=us, reference_fp32_relative_l2=error,
                         bitwise_equal=torch.equal(reference.view(torch.int16), shape.out.view(torch.int16))))
    best.sort(key=lambda row: row["us"])
    return dict(name=shape.name, signature=shape.signature()[:2], dimensions=shape.signature()[2],
                baseline_us=reference_us, incumbent=incumbent, reference_entry=reference_entry,
                rocblas_image=blas.path, reported=len(indices), successful=len(trials), failures=failures,
                best=best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--workload", choices=("vocabulary", "projections"), required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--only", nargs="+", help="Limit the search to named GEMMs")
    parser.add_argument("--workspace-mib", type=int, default=32)
    parser.add_argument("--blas", choices=("default", "cublas", "cublaslt"), default="cublaslt")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or min(*args.rows, args.workspace_mib) <= 0:
        parser.error("Expose one ROCm GCD and provide positive sizes")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    torch.backends.cuda.preferred_blas_library(args.blas)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename(os.devnull)
    if not tunable.read_file(str(args.base)):
        raise ValueError(f"Cannot load {args.base}")
    with args.base.open() as source:
        table = list(csv.reader(source))
    incumbent = {tuple(row[:2]): row[2] for row in table if row[0].startswith("GemmTunableOp_")}
    blas = Rocblas(args.workspace_mib)
    rows, candidates = [], {}
    workload = matrices if args.workload == "vocabulary" else projection_matrices
    try:
        for size in args.rows:
            for shape in workload(size):
                if args.only and shape.name not in args.only:
                    continue
                row = benchmark(shape, blas, incumbent.get(shape.signature()[:2], "Default"))
                rows.append(row)
                print(json.dumps(row), flush=True)
                args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
                if row["best"] and row["best"][0]["us"] < .985 * row["baseline_us"]:
                    choice = row["best"][0]
                    candidates[shape.signature()[:2]] = [f"Gemm_Rocblas_{choice['index']}", choice["us"] / 1000]
    finally:
        blas.close()
    with args.table.open("w") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        for row in table:
            key = tuple(row[:2])
            writer.writerow([*key, *candidates.pop(key)] if key in candidates else row)
        writer.writerows([*key, *choice] for key, choice in candidates.items())


if __name__ == "__main__":
    main()

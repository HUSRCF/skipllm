"""Measure a single-rounding dX with separate aligned vocabulary and tail GEMMs."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from rocblas_gemm_scan import Rocblas
from vocab_column_algorithms_probe import relative_l2
from vocab_layout_scan import BASE_STRIDE, VOCAB, fixture, twoway_mismatch
from vocab_lt_scan import Gemm
from vocab_transpose_probe import matrix_like
from web_vocab_gemm_probe import check_output


def float_destination(blas, left, right, destination, add):
    args = list(blas.args(Gemm("dh", left, right, destination, False, False)))
    # Change the C and D types, preserving BF16 operands and FP32 arithmetic.
    args[15] = args[18] = 151
    args[13] = ct.byref(blas.one if add else blas.zero)
    args[-1] = 0  # rocblas_gemm_algo_standard
    return tuple(args)


def measure(rows, blas):
    hidden, weight, grad = fixture(rows)
    padded = matrix_like(grad, pitch=BASE_STRIDE)
    padded.copy_(grad)
    del grad
    reference = torch.empty_like(hidden)
    result = torch.empty_like(hidden)
    accumulator = torch.empty_like(hidden, dtype=torch.float32)

    def baseline():
        torch.mm(padded, weight, out=reference)

    before = time_operator(baseline)
    baseline_error = check_output(reference, padded, weight)
    records = []
    for cut in (VOCAB, 49152, 50176, 50240, 50256):
        main = float_destination(blas, padded[:, :cut], weight[:cut], accumulator, False)
        tail = float_destination(blas, padded[:, cut:], weight[cut:], accumulator, True) if cut != VOCAB else None

        def candidate():
            blas.check(blas.launch(main, 0))
            if tail is not None:
                blas.check(blas.launch(tail, 0))
            result.copy_(accumulator)

        try:
            elapsed = time_operator(candidate)
            record = dict(us=elapsed, mismatches=twoway_mismatch(reference, result),
                          relative_l2=relative_l2(reference, result), sampled_fp32_l2=check_output(result, padded, weight))
        except RuntimeError as error:
            record = dict(error=str(error))
        records.append(dict(cut=cut, **record))
        print(json.dumps(records[-1], allow_nan=False), flush=True)
    return dict(rows=rows, control_us=[before, time_operator(baseline)], control_sampled_fp32_l2=baseline_error,
                rocblas=blas.path, candidates=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    blas = Rocblas(32)
    try:
        result = measure(16384, blas)
    finally:
        blas.close()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

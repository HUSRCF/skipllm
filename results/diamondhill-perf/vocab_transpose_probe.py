"""Compare BF16 vocabulary projection and pullback with column-major operands."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_layout_scan import BASE_STRIDE, fixture, twoway_mismatch
from web_vocab_gemm_probe import check_output


def matrix_like(tensor, *, columns=False, pitch=None):
    rows, width = tensor.shape
    strides = (1, pitch or rows) if columns else (pitch or width, 1)
    return torch.empty_strided(tensor.shape, strides, device=tensor.device, dtype=tensor.dtype)


def measure(rows, backend):
    hidden, weight, grad = fixture(rows)
    logits = matrix_like(grad, pitch=BASE_STRIDE)
    dense_grad = matrix_like(grad, pitch=BASE_STRIDE)
    dense_grad.copy_(grad)
    del grad
    col_hidden = matrix_like(hidden, columns=True)
    col_weight = matrix_like(weight, columns=True, pitch=BASE_STRIDE)
    col_grad = matrix_like(dense_grad, columns=True)
    col_logits = matrix_like(logits, columns=True)
    ref_outputs = dict(forward=matrix_like(logits, pitch=BASE_STRIDE), dh=torch.empty_like(hidden),
                       dw=torch.empty_like(weight))
    control = {"forward": (hidden, weight.T), "dh": (dense_grad, weight), "dw": (dense_grad.T, hidden)}
    references = {}
    for direction, operands in control.items():
        reference = ref_outputs[direction]
        torch.backends.cuda.preferred_blas_library("default")
        kernel = lambda: torch.mm(*operands, out=reference)
        references[direction] = time_operator(kernel)

    copies = {}
    for name, dst, src in (("hidden", col_hidden, hidden), ("weight", col_weight, weight),
                           ("gradient", col_grad, dense_grad)):
        copies[name] = time_operator(lambda: dst.copy_(src))

    configs = {
        "forward": (
            ("row-row", hidden, weight.T, logits), ("row-col", hidden, col_weight.T, logits),
            ("col-row", col_hidden, weight.T, logits), ("col-col", col_hidden, col_weight.T, logits),
            ("row-row-colout", hidden, weight.T, col_logits),
            ("col-col-colout", col_hidden, col_weight.T, col_logits),
        ),
        "dh": (
            ("row-row", dense_grad, weight, torch.empty_like(hidden)),
            ("row-col", dense_grad, col_weight, torch.empty_like(hidden)),
            ("col-row", col_grad, weight, torch.empty_like(hidden)),
            ("col-col", col_grad, col_weight, torch.empty_like(hidden)),
            ("row-row-colout", dense_grad, weight, matrix_like(hidden, columns=True)),
        ),
        "dw": (
            ("row-row", dense_grad.T, hidden, torch.empty_like(weight)),
            ("row-col", dense_grad.T, col_hidden, torch.empty_like(weight)),
            ("col-row", col_grad.T, hidden, torch.empty_like(weight)),
            ("col-col", col_grad.T, col_hidden, torch.empty_like(weight)),
            ("row-row-colout", dense_grad.T, hidden, matrix_like(weight, columns=True)),
        ),
    }
    torch.backends.cuda.preferred_blas_library(backend)
    copies["logits_to_row"] = time_operator(lambda: logits.copy_(col_logits))
    records = []
    for direction, candidates in configs.items():
        for layout, left, right, output in candidates:
            elapsed = time_operator(lambda: torch.mm(left, right, out=output))
            result = dict(direction=direction, layout=layout, left_stride=left.stride(),
                          right_stride=right.stride(), output_stride=output.stride(), us=elapsed,
                          mismatches=twoway_mismatch(ref_outputs[direction], output),
                          sampled_fp32_l2=check_output(output, left, right))
            records.append(result)
            print(json.dumps(result), flush=True)
    after = {}
    torch.backends.cuda.preferred_blas_library("default")
    for direction, operands in control.items():
        after[direction] = time_operator(lambda: torch.mm(*operands, out=ref_outputs[direction]))
    return dict(rows=rows, backend=backend, copy_us=copies, control_us=[references, after], candidates=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--rows", type=int, choices=(8192, 16384), default=16384)
    parser.add_argument("--backend", choices=("default", "cublaslt"), default="default")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    result = measure(args.rows, args.backend)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

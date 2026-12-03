"""Vary column-major vocabulary weight pitch while retaining the CE slab layout."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_column_algorithms_probe import relative_l2
from vocab_layout_scan import BASE_STRIDE, VOCAB, WIDTH, twoway_mismatch
from vocab_transpose_probe import matrix_like
from web_vocab_gemm_probe import check_output


def measure():
    rows = 16384
    options = dict(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn((rows, WIDTH), **options)
    weight = torch.randn((VOCAB, WIDTH), **options) * .02
    reference = torch.empty_strided((rows, VOCAB), (BASE_STRIDE, 1), **options)
    output = matrix_like(reference, pitch=BASE_STRIDE)

    def control():
        torch.mm(hidden, weight.T, out=reference)

    before = time_operator(control)
    records = []
    for pitch in (50272, 50304, 50368, 50432, 50560, 50688, 50816, 51200, 51328):
        column = matrix_like(weight, columns=True, pitch=pitch)
        column.copy_(weight)

        def projection():
            torch.mm(hidden, column.T, out=output)

        elapsed = time_operator(projection)
        records.append(dict(pitch=pitch, us=elapsed, mismatches=twoway_mismatch(reference, output),
                            relative_l2=relative_l2(reference, output),
                            sampled_fp32_l2=check_output(output, hidden, weight.T)))
        print(json.dumps(records[-1], allow_nan=False), flush=True)

    splits = []
    column = matrix_like(weight, columns=True, pitch=BASE_STRIDE)
    column.copy_(weight)
    for cut in (16384, 24576, 32768, 49152, 50240):
        left, right = slice(0, cut), slice(cut, VOCAB)

        def split_projection():
            torch.mm(hidden, column[left].T, out=output[:, left])
            torch.mm(hidden, column[right].T, out=output[:, right])

        elapsed = time_operator(split_projection)
        splits.append(dict(cut=cut, us=elapsed, mismatches=twoway_mismatch(reference, output),
                           relative_l2=relative_l2(reference, output),
                           sampled_fp32_l2=check_output(output, hidden, weight.T)))
        print(json.dumps(splits[-1], allow_nan=False), flush=True)
    return dict(rows=rows, control_us=[before, time_operator(control)], pitches=records, splits=splits)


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
    args.out.write_text(json.dumps(measure(), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

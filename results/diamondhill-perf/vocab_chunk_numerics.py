"""Locate rounding changes when changing the vocabulary projection slab size."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from vocab_layout_scan import BASE_STRIDE, fixture, make_gemms, twoway_mismatch


def check(rows):
    hidden, weight, dy = fixture(rows)
    forward, grad_input, grad_weight = make_gemms(hidden, weight, dy, BASE_STRIDE)
    for gemm in (forward, grad_input, grad_weight):
        torch.mm(gemm.left, gemm.right, out=gemm.out)
    narrow = []
    dw = None
    for start in reversed(range(0, rows, 16384)):
        region = slice(start, start + 16384)
        expected = torch.empty_strided(forward.out[region].shape, (BASE_STRIDE, 1),
                                       device=hidden.device, dtype=hidden.dtype)
        torch.mm(hidden[region], weight.T, out=expected)
        dl = grad_input.left[region]
        dx = dl @ weight
        result = (dl.T @ hidden[region]).float()
        if dw is None:
            dw = result
        else:
            dw.add_(result)
        narrow.append(dict(start=start, forward_mismatches=twoway_mismatch(expected, forward.out[region]),
                           dx_mismatches=twoway_mismatch(dx, grad_input.out[region])))
    return dict(rows=rows, original_chunk=16384, slabs=narrow,
                dw_mismatches=int(torch.count_nonzero(grad_weight.out.float() != dw)),
                dw_relative_l2=float((grad_weight.out.float() - dw).norm() / dw.norm()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose a single AMD GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.base)):
        raise ValueError("The supplied tuning table did not match the loaded library")
    result = [check(rows) for rows in (32768, 49152)]
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

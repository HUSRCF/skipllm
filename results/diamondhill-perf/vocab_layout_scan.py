"""Measure tied-vocabulary GEMMs with alternative logits strides and token chunks."""

import argparse
import csv
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_lt_scan import Gemm, Trial
from web_vocab_gemm_probe import check_output


VOCAB = 50257
WIDTH = 768
BASE_STRIDE = 50304


def fixture(rows):
    options = dict(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(rows, WIDTH, **options)
    weight = torch.randn(VOCAB, WIDTH, **options) * .02
    grad = torch.randn(rows, VOCAB, **options) * .01
    return hidden, weight, grad


def make_gemms(hidden, weight, grad, stride):
    options = dict(device=hidden.device, dtype=hidden.dtype)
    logits = torch.empty_strided(grad.shape, (stride, 1), **options)
    dlogits = torch.empty_strided(grad.shape, (stride, 1), **options)
    dlogits.copy_(grad)
    return (
        Gemm("forward", hidden, weight.T, logits, True, False),
        Gemm("dh", dlogits, weight, torch.empty_like(hidden), False, False),
        Gemm("dw", dlogits.T, hidden, torch.empty_like(weight), False, True),
    )


def twoway_mismatch(reference, result):
    disagreements = 0
    # Compare full BF16 outputs without allocating another dense logits slab.
    for start in range(0, result.size(0), 1024):
        interval = slice(start, start + 1024)
        disagreements += int(torch.count_nonzero(reference[interval].view(torch.int16) !=
                                                 result[interval].view(torch.int16)))
    return disagreements


def live_output(shape, compare):
    rows, columns = compare.shape
    return shape.out[:rows, :columns]


def screen(shape, compare, scan, workspace, trials):
    operation, signature, dimensions = shape.signature()
    dispatch = lambda: torch.mm(shape.left, shape.right, out=shape.out)
    default_us = time_operator(dispatch)
    default_error = check_output(shape.out, shape.left, shape.right)
    default_mismatches = twoway_mismatch(compare, live_output(shape, compare))
    candidates = (Trial * trials)()
    count = scan(*dimensions, shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr(),
                 workspace.data_ptr(), workspace.numel(), torch.cuda.current_stream().cuda_stream,
                 candidates, trials)
    if count > 0:
        fastest = min(candidates[:count], key=lambda trial: trial.microseconds)
        selected = dict(index=fastest.algorithm, us=fastest.microseconds, workspace=fastest.workspace,
                        error=check_output(shape.out, shape.left, shape.right),
                        mismatches=twoway_mismatch(compare, live_output(shape, compare)))
    else:
        selected = None
    return dict(direction=shape.name, key=[operation, signature], default_us=default_us,
                default_error=default_error, default_mismatches=default_mismatches,
                solutions=max(0, count), best_lt=selected)


def split_records(shapes, baseline, cut, scan, workspace, trials):
    forward, _, gradient = shapes
    for direction in ("forward", "dw"):
        pieces = []
        for lo, hi in ((0, cut), (cut, VOCAB)):
            region = slice(lo, hi)
            if direction == "forward":
                shape = Gemm(direction, forward.left, forward.right[:, region],
                             forward.out[:, region], True, False)
                expected = baseline[direction][:, region]
            else:
                shape = Gemm(direction, gradient.left[region], gradient.right,
                             gradient.out[region], False, True)
                expected = baseline[direction][region]
            pieces.append(screen(shape, expected, scan, workspace, trials))
        yield dict(direction=direction, split=cut, pieces=pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", required=True)
    parser.add_argument("--strides", type=int, nargs="+", required=True)
    parser.add_argument("--algorithms", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--logical-padding", action="store_true")
    mode.add_argument("--splits", type=int, nargs="+")
    args = parser.parse_args()
    if (not torch.version.hip or torch.cuda.device_count() != 1 or min(args.rows) <= 0
            or min(args.strides) < VOCAB or args.algorithms <= 0):
        parser.error("Select one ROCm GCD and valid fixture dimensions")
    if args.splits and any(cut <= 0 or cut >= VOCAB for cut in args.splits):
        parser.error("Each split must leave two vocabulary ranges")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename(str(args.table))
    if not tunable.read_file(str(args.base)):
        raise ValueError(f"Cannot load {args.base}")
    scan = ct.CDLL(str(args.library.resolve())).scan_vocab_gemm
    scan.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
    scan.restype = ct.c_int
    workspace = torch.empty(32 * 2**20, device="cuda", dtype=torch.uint8)
    records, replacements = [], {}
    for rows in args.rows:
        hidden, weight, grad = fixture(rows)
        reference = make_gemms(hidden, weight, grad, BASE_STRIDE)
        for shape in reference:
            torch.mm(shape.left, shape.right, out=shape.out)
        baseline = {shape.name: shape.out for shape in reference}
        del reference
        for stride in args.strides:
            padding = stride - VOCAB if args.logical_padding else 0
            weights = torch.nn.functional.pad(weight, (0, 0, 0, padding)) if padding else weight
            gradients = torch.nn.functional.pad(grad, (0, padding)) if padding else grad
            shapes = make_gemms(hidden, weights, gradients, stride)
            if args.splits:
                for cut in args.splits:
                    for result in split_records(shapes, baseline, cut, scan, workspace, args.algorithms):
                        row = dict(rows=rows, stride=stride, **result)
                        records.append(row)
                        print(json.dumps(row, allow_nan=False), flush=True)
                args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
                del shapes
                continue
            for shape in shapes:
                row = dict(rows=rows, stride=stride, logical_vocab=weights.size(0),
                           **screen(shape, baseline[shape.name], scan, workspace, args.algorithms))
                records.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
                best = row["best_lt"]
                if best is not None and best["us"] < .99 * row["default_us"]:
                    replacements[tuple(row["key"])] = [f"Gemm_Hipblaslt_{best['index']}", best["us"] / 1000]
            args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
            del shapes, shape, weights, gradients
        del hidden, weight, grad, baseline

    with args.base.open(newline="") as source, args.table.open("w", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        for row in csv.reader(source):
            key = tuple(row[:2])
            writer.writerow([*key, *replacements.pop(key)] if key in replacements else row)
        writer.writerows([*key, *choice] for key, choice in replacements.items())


if __name__ == "__main__":
    main()

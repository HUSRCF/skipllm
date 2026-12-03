"""Tune column-major input weights while retaining the production logits layout."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_layout_scan import BASE_STRIDE, VOCAB, WIDTH, twoway_mismatch
from vocab_lt_scan import Gemm, Trial
from vocab_transpose_probe import matrix_like
from web_vocab_gemm_probe import check_output


def relative_l2(reference, actual):
    norm = torch.zeros((), device=reference.device)
    squared_error = torch.zeros_like(norm)
    for first, second in zip(reference.split(1024), actual.split(1024), strict=True):
        expected = first.float()
        norm += expected.square().sum()
        squared_error += (expected - second.float()).square().sum()
    return float((squared_error / norm).sqrt())


def measure(rows, library, limit, vocab, width, pitch):
    options = dict(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn((rows, width), **options)
    weight = torch.randn((vocab, width), **options) * .02
    column = matrix_like(weight, columns=True, pitch=pitch)
    column.copy_(weight)
    reference = torch.empty_strided((rows, vocab), (pitch, 1), **options)
    logits = matrix_like(reference, pitch=pitch)

    def control():
        torch.mm(hidden, weight.T, out=reference)

    def column_default():
        torch.mm(hidden, column.T, out=logits)

    before = time_operator(control)
    default = dict(us=time_operator(column_default), mismatches=twoway_mismatch(reference, logits),
                   relative_l2=relative_l2(reference, logits))
    workspace = torch.empty(32 * 2**20, device="cuda", dtype=torch.uint8)
    operation, signature, dims = Gemm("forward", hidden, column.T, logits, False, False).signature()
    args = (*dims, column.data_ptr(), hidden.data_ptr(), logits.data_ptr(), workspace.data_ptr(),
            workspace.numel(), torch.cuda.current_stream().cuda_stream)
    candidates = (Trial * limit)()
    count = library.scan_vocab_gemm(*args, candidates, -limit)
    records = []
    for trial in sorted(candidates[:max(count, 0)], key=lambda item: item.microseconds)[:10]:
        replay = Trial()
        if library.replay_vocab_gemm(*args, ct.byref(replay), trial.algorithm) != 1:
            continue
        records.append(dict(index=replay.algorithm, us=replay.microseconds, workspace=replay.workspace,
                            mismatches=twoway_mismatch(reference, logits), relative_l2=relative_l2(reference, logits),
                            sampled_fp32_l2=check_output(logits, hidden, column.T)))
    return dict(control_us=[before, time_operator(control)], column_default=default, candidates=records,
                scanned=max(count, 0), key=[operation, signature], rows=rows, vocab=vocab, width=width, pitch=pitch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--algorithms", type=int, default=128)
    parser.add_argument("--rows", type=int, nargs="+", default=(16384,))
    parser.add_argument("--qwen", action="store_true", help="Use the Qwen3.5-0.8B vocabulary and hidden width")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or min(args.algorithms, *args.rows) < 1:
        parser.error("Select one ROCm GCD and a positive algorithm budget")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    library = ct.CDLL(str(args.library.resolve()))
    for name in ("scan_vocab_gemm", "replay_vocab_gemm"):
        method = getattr(library, name)
        method.argtypes = [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
        method.restype = ct.c_int
    vocab, width, pitch = (248320, 1024, 248320) if args.qwen else (VOCAB, WIDTH, BASE_STRIDE)
    results = []
    for rows in args.rows:
        result = measure(rows, library, args.algorithms, vocab, width, pitch)
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(results if len(args.rows) > 1 else result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

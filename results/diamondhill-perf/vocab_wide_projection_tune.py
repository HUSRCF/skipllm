"""Test wide tied-vocabulary projections against exact 16,384-token GEMMs."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from vocab_layout_scan import BASE_STRIDE, VOCAB, WIDTH, twoway_mismatch
from vocab_lt_scan import Gemm, Trial
from web_vocab_gemm_probe import check_output


CHUNK = 16384


def setup_library(path):
    library = ct.CDLL(str(path.resolve()))
    scan, replay = library.scan_vocab_gemm, library.replay_vocab_gemm
    scan.argtypes = replay.argtypes = (
        [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
    )
    scan.restype = replay.restype = ct.c_int
    return scan, replay


def measure(rows, scan, replay, trials):
    spec = dict(device="cuda", dtype=torch.bfloat16)
    source = torch.empty((rows, WIDTH), **spec).normal_(std=.7)
    weight = torch.empty((VOCAB, WIDTH), **spec).normal_(std=.04)
    output = torch.empty_strided((rows, VOCAB), (BASE_STRIDE, 1), **spec)
    reference = torch.empty_strided(output.shape, output.stride(), **spec)
    pairs = tuple(zip(source.split(CHUNK), reference.split(CHUNK)))

    def baseline():
        for hidden, dest in pairs:
            torch.mm(hidden, weight.T, out=dest)

    def wide():
        torch.mm(source, weight.T, out=output)

    before = time_operator(baseline)
    wide_us = time_operator(wide)
    difference = twoway_mismatch(reference, output)
    workspace = torch.empty(32 * 2**20, dtype=torch.uint8, device="cuda")
    stream = torch.cuda.current_stream().cuda_stream
    dims = Gemm("forward", source, weight.T, output, True, False).signature()[2]
    call = (*dims, weight.data_ptr(), source.data_ptr(), output.data_ptr(),
            workspace.data_ptr(), workspace.numel(), stream)
    results = (Trial * trials)()
    count = scan(*call, results, len(results))
    tested = []
    for record in sorted(results[:max(0, count)], key=lambda s: s.microseconds)[:6]:
        measured = Trial()
        if replay(*call, ct.byref(measured), record.algorithm) != 1:
            continue
        tested.append(dict(index=measured.algorithm, us=measured.microseconds,
                           mismatches=twoway_mismatch(reference, output),
                           fp32_sampled_l2=check_output(output, source, weight.T)))
    return dict(rows=rows, chunk_baseline_us=[before, time_operator(baseline)],
                wide_baseline_us=wide_us, wide_baseline_mismatches=difference,
                supported=count, candidates=tested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    scan, replay = setup_library(args.library)
    order = [args.rows, 2 * args.rows]
    reports = []
    with torch.inference_mode():
        for rows in order[::-1] if args.reverse else order:
            reports.append(measure(rows, scan, replay, 48))
            print(json.dumps(reports[-1], allow_nan=False), flush=True)
            args.out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Measure an exact fused vocabulary loss with bounded per-resident-thread caching."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from native_reader_web_vocab import PackedVocabularyCE


def exact(a, b):
    dtype = torch.int32 if a.dtype == torch.float32 else torch.int16
    return torch.equal(a.view(dtype), b.view(dtype))


def measure(rows, stress, reference, launch, *, retained=(0, 4, 8, 12), short_weight=.25, comparison=None):
    shape = (rows, reference.vocab)
    logits = torch.empty_strided(shape, (reference.stride, 1), device="cuda", dtype=torch.bfloat16)
    logits.normal_(std=2)
    labels = torch.randint(reference.vocab, (rows,), device="cuda")
    labels[::211] = -100
    labels[1] = 0
    labels[2] = reference.vocab - 1
    if stress:
        logits[::127, 0] = 72
        logits[1::127, 0] = 96
        logits[:16] = torch.linspace(-128, 128, reference.vocab, device="cuda").bfloat16()
    loss, normalizer = (logits.new_empty(n, dtype=torch.float32) for n in (rows, 2 * rows))
    expected_loss, expected_stats = torch.empty_like(loss), torch.empty_like(normalizer)
    expected = torch.empty_strided(shape, logits.stride(), device=logits.device, dtype=logits.dtype)
    output = torch.empty_strided(shape, logits.stride(), device=logits.device, dtype=logits.dtype)
    scale = logits.new_tensor(short_weight / 524288, dtype=torch.float32)
    stream = torch.cuda.current_stream().cuda_stream

    def baseline():
        args = (logits.data_ptr(), labels.data_ptr(), expected_loss.data_ptr(), expected_stats.data_ptr())
        err = reference.statistics(*args, rows, 225, stream)
        if err:
            raise RuntimeError(f"Reference statistics HIP error {err}")
        err = reference.gradient(logits.data_ptr(), expected.data_ptr(), labels.data_ptr(), scale.data_ptr(),
                                 expected_stats.data_ptr(), rows, 2048, stream)
        if err:
            raise RuntimeError(f"Reference gradient HIP error {err}")

    before = time_operator(baseline)
    records = []
    plans = [(launch, retain, "candidate") for retain in retained]
    if comparison is not None:
        plans.insert(0, (comparison, 0, "fused-control"))
    for entrypoint, retain, name in plans:
        def fused(source=logits):
            err = entrypoint(source.data_ptr(), labels.data_ptr(), scale.data_ptr(), loss.data_ptr(),
                             output.data_ptr(), normalizer.data_ptr(), rows, retain, stream)
            if err:
                raise RuntimeError(f"Fused vocabulary HIP error {err}")

        elapsed = time_operator(fused)
        matched = [exact(a, b) for a, b in ((expected_loss, loss), (expected_stats, normalizer), (expected, output))]
        if all(matched):
            output.copy_(logits)
            fused(output)
            inplace = exact(expected, output) and exact(expected_loss, loss)
        else:
            inplace = False
        records.append(dict(name=name, retained=retain, us=elapsed, exact_loss_stats_gradient=matched, inplace=inplace))
    return dict(rows=rows, stress=stress, short_weight=short_weight,
                incumbent_us=[before, time_operator(baseline)], candidates=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", choices=(8192, 16384), default=(8192, 16384))
    parser.add_argument("--comparison", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paired-lanes", action="store_true")
    mode.add_argument("--lds", action="store_true")
    mode.add_argument("--lds-tight", action="store_true")
    mode.add_argument("--lds-balanced", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    reference = PackedVocabularyCE(None, args.reference)
    library = ct.CDLL(str(args.library.resolve()))
    if args.paired_lanes:
        launch = library.paired_vocab_ce
        retained = (0, 8, 16, 24)
    elif args.lds or args.lds_tight or args.lds_balanced:
        launch = library.lds_vocab_ce
        if args.lds_balanced:
            retained = (104, 201, 202, 203, 242, 244, 282, 284)
        else:
            retained = (104, 106, 107, 108, 112) if args.lds_tight else (4, 8, 12, 16)
    else:
        launch = library.partially_retained_vocab_ce
        retained = (0, 4, 8, 12)
    launch.argtypes = (ct.c_void_p,) * 6 + (ct.c_int, ct.c_int, ct.c_void_p)
    launch.restype = ct.c_int
    comparison = None
    if args.comparison:
        reference_library = ct.CDLL(str(args.comparison.resolve()))
        comparison = reference_library.partially_retained_vocab_ce
        comparison.argtypes, comparison.restype = launch.argtypes, launch.restype
    results = []
    workloads = [(False, .25), (True, .25)]
    if args.lds or args.lds_tight or args.lds_balanced or args.paired_lanes:
        workloads.extend(((False, 1.), (True, .1)))
    for rows in args.rows:
        for stress, short_weight in workloads:
            result = measure(rows, stress, reference, launch, retained=retained, short_weight=short_weight,
                             comparison=comparison)
            results.append(result)
            print(json.dumps(result), flush=True)
            args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

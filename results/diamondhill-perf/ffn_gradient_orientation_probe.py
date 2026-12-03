"""Measure transposed FFN pullback GEMMs, including the cost to restore their layout."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from rocblas_gemm_scan import Rocblas
from vocab_lt_scan import Gemm, Trial


def kernels(rows, direction):
    spec = dict(device="cuda", dtype=torch.bfloat16)
    for name, width, channels in (("gate-up", 768, 4096), ("down", 2048, 768)):
        gradient = torch.empty((rows, channels), **spec).normal_(std=.01)
        if direction == "dw":
            left = gradient.T
            right = torch.randn((rows, width), **spec)
            shape = Gemm(name, left, right, torch.empty((channels, width), **spec), False, True)
        else:
            weight = torch.empty((channels, width), **spec).normal_(std=.02)
            shape = Gemm(name, gradient, weight, torch.empty((rows, width), **spec), False, False)
        yield shape


def rank_rocblas(blas, arguments, limit):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    ranked = []
    for index in blas.solutions(arguments):
        if blas.launch(arguments, index):
            continue
        start.record()
        for _ in range(3):
            blas.check(blas.launch(arguments, index))
        end.record()
        end.synchronize()
        ranked.append((start.elapsed_time(end) * 1000 / 3, index))
    return len(ranked), sorted(ranked)[:limit]


def transpose(shape):
    m, n = shape.out.shape
    return Gemm(shape.name, shape.right.T, shape.left.T, shape.out.new_empty((n, m)),
                not shape.transpose_b, not shape.transpose_a)


def measure(shape, direction, blas, scan, replay, workspace, limit):
    candidate = transpose(shape)
    destination = shape.out.new_empty(shape.out.shape, dtype=torch.float32 if direction == "dw" else torch.bfloat16)

    def baseline():
        torch.mm(shape.left, shape.right, out=shape.out)

    def baseline_delivered():
        baseline()
        if direction == "dw":
            destination.copy_(shape.out)

    first = time_operator(baseline)
    with_boundary = time_operator(baseline_delivered)
    reference = shape.out.clone()
    result = candidate.out.T
    trials = []

    def record(backend, index, raw_us, delivered_us=None):
        difference = result.float() - reference.float()
        trials.append(dict(backend=backend, index=index, raw_us=raw_us, delivered_us=delivered_us,
                           exact=torch.equal(result.view(torch.int16), reference.view(torch.int16)),
                           relative_l2=float(difference.norm() / reference.float().norm()),
                           sampled_fp32_relative_l2=check_fp32(result, shape.left, shape.right)))

    def default():
        torch.mm(candidate.left, candidate.right, out=candidate.out)

    def delivered(operation):
        operation()
        destination.copy_(result)

    record("torch", None, time_operator(default), time_operator(lambda: delivered(default)))
    arguments = blas.args(candidate)
    count, finalists = rank_rocblas(blas, arguments, limit)
    for _, index in finalists:
        def launch():
            blas.check(blas.launch(arguments, index))

        record("rocblas", index, time_operator(launch), time_operator(lambda: delivered(launch)))

    lt_args = (*candidate.signature()[2], candidate.right.data_ptr(), candidate.left.data_ptr(),
               candidate.out.data_ptr(), workspace.data_ptr(), workspace.numel(),
               torch.cuda.current_stream().cuda_stream)
    choices = (Trial * 4096)()
    supported = scan(*lt_args, choices, -len(choices))
    if supported > 0:
        for trial in sorted(choices[:supported], key=lambda row: row.microseconds)[:limit]:
            result_info = Trial()
            if replay(*lt_args, ct.byref(result_info), trial.algorithm) != 1:
                continue
            # The C replay times GEMM only. Measure its required conversion separately.
            conversion_us = time_operator(lambda: destination.copy_(result))
            record("hipblaslt", trial.algorithm, result_info.microseconds,
                   result_info.microseconds + conversion_us)
    return dict(projection=shape.name, direction=direction, shape=shape.signature()[2],
                transposed_shape=candidate.signature()[2], baseline_us=[first, time_operator(baseline)],
                baseline_delivered_us=[with_boundary, time_operator(baseline_delivered)],
                rocblas_supported=count, hipblaslt_supported=supported, candidates=trials)


def measure_row_output(shape, direction, scan, replay, workspace, limit):
    def control():
        torch.mm(shape.left, shape.right, out=shape.out)

    first = time_operator(control)
    reference = shape.out.clone()
    flipped = transpose(shape)
    leading = shape.out.stride(0)
    m, n, *_ = flipped.signature()[2]
    # Some solutions appear to use column order even with a row-order descriptor.
    # Keep both address ranges inside the allocation and audit the extra region.
    storage = shape.out.new_zeros(max(shape.out.numel(), (n - 1) * leading + m))
    output = storage[:shape.out.numel()].view_as(shape.out)
    guard = storage[shape.out.numel():]
    layout = (*flipped.signature()[2][:-1], leading)
    call = (*layout, flipped.right.data_ptr(), flipped.left.data_ptr(), output.data_ptr(),
            workspace.data_ptr(), workspace.numel(), torch.cuda.current_stream().cuda_stream)
    choices = (Trial * 4096)()
    supported = scan(*call, choices, -len(choices))
    heuristic_supported = scan(*call, choices, 128) if supported == 0 else None
    count = heuristic_supported if heuristic_supported is not None else supported
    results = []
    for row in sorted(choices[:max(0, count)], key=lambda r: r.microseconds)[:limit]:
        trial = Trial()
        storage.zero_()
        if replay(*call, ct.byref(trial), row.algorithm) != 1:
            continue
        error = check_fp32(output, shape.left, shape.right, limit=None)
        guard_written = bool(torch.count_nonzero(guard))
        results.append(dict(index=row.algorithm, raw_us=trial.microseconds,
                            exact=torch.equal(reference.view(torch.int16), output.view(torch.int16)),
                            relative_l2=float((output.float() - reference.float()).norm() / reference.float().norm()),
                            sampled_fp32_relative_l2=error,
                            guard_written=guard_written, valid=error < .005 and not guard_written))
    return dict(projection=shape.name, direction=direction, shape=shape.signature()[2], transposed_shape=layout,
                baseline_us=[first, time_operator(control)], hipblaslt_supported=supported,
                heuristic_supported=heuristic_supported,
                candidates=results, direct_row_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direction", choices=("dx", "dw"), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", choices=(32768, 49152), default=(49152, 32768))
    parser.add_argument("--finalists", type=int, default=12)
    parser.add_argument("--direct-row-output", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or args.finalists < 1:
        parser.error("Select one ROCm GCD and a positive candidate count")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError("Could not load the incumbent tuning table")
    library = ct.CDLL(str(args.library.resolve()))
    if args.direct_row_output:
        scan, replay = library.scan_row_output_gemm, library.replay_row_output_gemm
    else:
        scan, replay = library.scan_vocab_gemm, library.replay_vocab_gemm
    scan.argtypes = replay.argtypes = (
        [ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int])
    scan.restype = replay.restype = ct.c_int
    workspace = torch.empty(32 * 2**20, device="cuda", dtype=torch.uint8)
    blas = None if args.direct_row_output else Rocblas(32)
    results = []
    try:
        for rows in args.rows:
            for shape in kernels(rows, args.direction):
                if args.direct_row_output:
                    row = measure_row_output(shape, args.direction, scan, replay, workspace, args.finalists)
                else:
                    row = measure(shape, args.direction, blas, scan, replay, workspace, args.finalists)
                results.append(dict(rows=rows, **row))
                args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
                print(rows, shape.name, shape.signature()[1], row["baseline_us"], flush=True)
    finally:
        if blas:
            blas.close()


if __name__ == "__main__":
    main()

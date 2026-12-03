"""Check the fused row normalizer, losses and BF16 gradients against installed Inductor."""

import argparse
import ctypes
import itertools
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from joint_vocab_ce_probe import online_statistics
from packed_vocab_ce_probe import STRIDE, VOCAB, reference


def measure(rows, launch, emit, statistics, stress, scale_sweep):
    logits = torch.empty_strided((rows, VOCAB), (STRIDE, 1), device="cuda", dtype=torch.bfloat16)
    logits.normal_(std=2)
    labels = torch.randint(VOCAB, (rows,), device=logits.device)
    if stress:
        logits[::127, 0] = 72
        logits[1::127, 0] = 96
        logits[:16] = torch.linspace(-128, 128, VOCAB, device=logits.device)
        labels[:16] = VOCAB - 1
    else:
        labels[::211] = -100
    labels[1:3] = torch.tensor([0, VOCAB - 1], device=logits.device)
    logits.requires_grad_(True)
    scale = logits.new_tensor(0.25 / rows, dtype=torch.float32)
    compiled = torch.compile(reference, fullgraph=True, dynamic=False)

    def baseline():
        loss = compiled(logits, labels)
        return loss, torch.autograd.grad(loss, logits, scale.expand(rows))[0]

    base_loss, base_grad = baseline()
    baseline_us = time_operator(baseline)
    loss = torch.empty_like(base_loss)
    gradient = torch.empty_strided(logits.shape, logits.stride(), dtype=logits.dtype, device=logits.device)
    stats, reference_stats = (logits.new_empty(2 * rows, dtype=torch.float32) for _ in range(2))
    stream = torch.cuda.current_stream().cuda_stream

    def separated():
        online_statistics[(rows,)](logits.detach(), labels, loss, reference_stats, rows, VOCAB, STRIDE,
                                   2048, num_warps=8)
        error = emit(logits.data_ptr(), gradient.data_ptr(), labels.data_ptr(), scale.data_ptr(),
                     reference_stats.data_ptr(), rows, 2048, stream)
        if error:
            raise RuntimeError(f"Separated gradient launch failed: {error}")

    separated_us = time_operator(separated)

    def fused(source=logits, dest=gradient, diagnostic=stats):
        pointer = diagnostic.data_ptr() if diagnostic is not None else None
        error = launch(source.data_ptr(), labels.data_ptr(), scale.data_ptr(), loss.data_ptr(),
                       dest.data_ptr(), pointer, rows, stream)
        if error:
            raise RuntimeError(f"Fused normalizer launch failed: {error}")

    fused()
    loss_bits = loss.view(torch.int32)
    grad_bits = gradient.view(torch.int16)
    delta = (stats - reference_stats).abs()
    report = {
        "rows": rows,
        "stress": stress,
        "compiled_us": baseline_us,
        "separated_us": separated_us,
        "fused_us": time_operator(lambda: fused(diagnostic=None)),
        "maximum_mismatches": (stats[:rows] != reference_stats[:rows]).count_nonzero().item(),
        "log_sum_mismatches": (stats[rows:] != reference_stats[rows:]).count_nonzero().item(),
        "log_sum_max_abs": delta[rows:].max().item(),
        "loss_bit_mismatches": (loss_bits != base_loss.view(torch.int32)).count_nonzero().item(),
        "gradient_bit_mismatches": (grad_bits != base_grad.view(torch.int16)).count_nonzero().item(),
    }
    inplace = torch.empty_strided(logits.shape, logits.stride(), dtype=logits.dtype, device=logits.device)
    inplace.copy_(logits.detach())
    expected_loss = loss.clone()
    fused(inplace, inplace)
    report["inplace_matches"] = torch.equal(inplace.view(torch.int16), grad_bits) and torch.equal(loss, expected_loss)
    stat_args = [tensor.data_ptr() for tensor in (logits, labels, loss, stats)]
    candidates = []
    for permutation in itertools.permutations(range(4)):
        order = sum(item << (2 * i) for i, item in enumerate(permutation))
        error = statistics(*stat_args, rows, order, stream)
        if error:
            raise RuntimeError(f"Vectorized statistics launch failed: {error}")
        candidates.append(dict(
            order=permutation,
            loss_bit_mismatches=(loss_bits != base_loss.view(torch.int32)).count_nonzero().item(),
            log_sum_bit_mismatches=(
                stats[rows:].view(torch.int32) != reference_stats[rows:].view(torch.int32)
            ).count_nonzero().item(),
        ))
    best = min(candidates, key=lambda item: (item["log_sum_bit_mismatches"], item["loss_bit_mismatches"]))
    order = sum(item << (2 * i) for i, item in enumerate(best["order"]))
    best["microseconds"] = time_operator(lambda: statistics(*stat_args, rows, order, stream))
    report["separated_normalizer"] = best
    report["normalizer_scan"] = candidates

    def native():
        code = statistics(*stat_args, rows, order, stream)
        if code:
            raise RuntimeError(f"Packed normalizer launch failed: {code}")
        code = emit(logits.data_ptr(), gradient.data_ptr(), labels.data_ptr(), scale.data_ptr(),
                    stats.data_ptr(), rows, 2048, stream)
        if code:
            raise RuntimeError(f"Packed gradient launch failed: {code}")

    native()
    report["native_two_stage"] = {
        "microseconds": time_operator(native),
        "loss_bit_mismatches": (loss_bits != base_loss.view(torch.int32)).count_nonzero().item(),
        "gradient_bit_mismatches": (grad_bits != base_grad.view(torch.int16)).count_nonzero().item(),
    }
    if scale_sweep:
        checks = []
        for short_weight in (1.0, 0.25, 0.22803300858899106, 0.175, 0.12196699141100895, 0.1):
            scale.fill_(short_weight / 524288)
            expected, expected_grad = baseline()
            native()
            checks.append(dict(
                short_weight=short_weight,
                loss_bit_mismatches=(loss_bits != expected.view(torch.int32)).count_nonzero().item(),
                gradient_bit_mismatches=(grad_bits != expected_grad.view(torch.int16)).count_nonzero().item(),
            ))
        report["training_scales"] = checks
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(8192, 16384))
    parser.add_argument("--scale-sweep", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    library = ctypes.CDLL(str(args.library.resolve()))
    launch = library.fused_exact_vocab_ce
    launch.argtypes = (ctypes.c_void_p,) * 6 + (ctypes.c_int, ctypes.c_void_p)
    launch.restype = ctypes.c_int
    emit = library.packed_vocab_gradient_exact
    emit.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    emit.restype = ctypes.c_int
    statistics = library.packed_vocab_statistics
    statistics.argtypes = (ctypes.c_void_p,) * 4 + (ctypes.c_int, ctypes.c_uint, ctypes.c_void_p)
    statistics.restype = ctypes.c_int
    torch.manual_seed(379)
    result = []
    for rows in args.rows:
        for stress in (False, True):
            result.append(measure(rows, launch, emit, statistics, stress, args.scale_sweep))
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Benchmark a vectorized gfx90a vocabulary gradient with the original row statistics."""

import argparse
import ctypes
import json
from pathlib import Path

import torch
import triton
from triton import language as tl
from triton.language.extra import libdevice

from gemm_probe import time_operator
from joint_vocab_ce_probe import emit_gradient, online_statistics
from packed_vocab_ce_probe import STRIDE, VOCAB, reference


@triton.jit
def emit_gradient_flat(logits, labels, scale, stats, gradient, rows: tl.constexpr,
                       vocab: tl.constexpr, stride: tl.constexpr, block: tl.constexpr):
    address = tl.program_id(0) * block + tl.arange(0, block)
    row = address // stride
    col = address % stride
    valid = (row < rows) & (col < vocab)
    x = tl.load(logits + address, valid, 0.).to(tl.float32)
    maximum = tl.load(stats + row, row < rows, 0.)
    log_sum = tl.load(stats + row + rows, row < rows, 0.)
    label = tl.load(labels + row, row < rows, -100)
    coefficient = tl.where(label == -100, 0., tl.load(scale))
    probability = libdevice.exp((x - maximum) - log_sum)
    derivative = tl.fma(probability, coefficient, tl.where(col == label, -coefficient, 0.))
    tl.store(gradient + address, derivative, valid)


def measure(rows, launch, sweep, stress):
    logits = torch.empty_strided((rows, VOCAB), (STRIDE, 1), device="cuda", dtype=torch.bfloat16)
    logits.normal_(std=2.0)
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

    def original():
        nll = compiled(logits, labels)
        return nll, torch.autograd.grad(nll, logits, scale.expand(rows))[0]

    reference_loss, reference_gradient = original()
    baseline_us = time_operator(original)
    loss = torch.empty_like(reference_loss)
    gradient = torch.empty_strided(logits.shape, logits.stride(), device=logits.device, dtype=logits.dtype)
    stats = logits.new_empty(2 * rows, dtype=torch.float32)
    pointer_args = [tensor.data_ptr() for tensor in (logits, gradient, labels, scale, stats)]
    stream = torch.cuda.current_stream().cuda_stream

    def get_stats():
        online_statistics[(rows,)](logits.detach(), labels, loss, stats, rows, VOCAB, STRIDE, 2048, num_warps=8)

    def triton_gradient():
        emit_gradient[(triton.cdiv(VOCAB, 1024), rows)](
            logits.detach(), labels, scale, stats, gradient, rows, VOCAB, STRIDE, 1024, num_warps=4)

    get_stats()
    triton_gradient()
    reference_grad_bits = reference_gradient.view(torch.int16)
    triton_reference = gradient.clone()
    triton_grad_bits = triton_reference.view(torch.int16)
    loss_mismatches = (loss.view(torch.int32) != reference_loss.view(torch.int32)).count_nonzero().item()
    triton_grad_mismatches = (triton_grad_bits != reference_grad_bits).count_nonzero().item()
    triton_value_mismatches = (triton_reference != reference_gradient).count_nonzero().item()
    stats_us = time_operator(get_stats)
    triton_grad_us = time_operator(triton_gradient)
    configs = []
    for tile in (2048, 8192, 16384, 65536):
        def vector_gradient():
            error = launch(*pointer_args, rows, tile, stream)
            if error:
                raise RuntimeError(f"HIP gradient launch failed with {error}")

        vector_gradient()
        bits = gradient.view(torch.int16)
        cfg = dict(tile=tile, microseconds=time_operator(vector_gradient),
                   gradient_bit_mismatches=(bits != reference_grad_bits).count_nonzero().item(),
                   gradient_value_mismatches=(gradient != reference_gradient).count_nonzero().item(),
                   gradient_bit_mismatches_vs_triton=(bits != triton_grad_bits).count_nonzero().item())
        configs.append(cfg)
        print(json.dumps(dict(rows=rows, baseline_us=baseline_us, stats_us=stats_us,
                              triton_grad_us=triton_grad_us, **cfg)), flush=True)

    triton_candidates = []
    for layout in (("row", "flat") if sweep else ()):
        for block, waves in ((512, 2), (1024, 2), (1024, 4), (2048, 2), (2048, 4),
                             (4096, 4), (4096, 8), (8192, 8), (16384, 8)):
            def emit():
                args = logits.detach(), labels, scale, stats, gradient, rows, VOCAB, STRIDE, block
                if layout == "flat":
                    emit_gradient_flat[(triton.cdiv(rows * STRIDE, block),)](*args, num_warps=waves)
                else:
                    emit_gradient[(triton.cdiv(VOCAB, block), rows)](*args, num_warps=waves)

            try:
                emit()
                bits = gradient.view(torch.int16)
                cfg = dict(layout=layout, block=block, waves=waves, microseconds=time_operator(emit),
                           equal_triton_gradient=torch.equal(bits, triton_grad_bits),
                           equal_compiled_values=torch.equal(gradient, reference_gradient))
            except triton.OutOfResources as error:
                cfg = dict(layout=layout, block=block, waves=waves, error=str(error))
            triton_candidates.append(cfg)
            print(json.dumps(dict(rows=rows, **cfg)), flush=True)
    return dict(rows=rows, compiled_total_us=baseline_us, online_stats_us=stats_us,
                triton_gradient_us=triton_grad_us, online_loss_bit_mismatches=loss_mismatches,
                triton_gradient_bit_mismatches=triton_grad_mismatches,
                triton_gradient_value_mismatches=triton_value_mismatches, candidates=configs,
                triton_candidates=triton_candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--skip-triton-sweep", action="store_true")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    library = ctypes.CDLL(str(args.library.resolve()))
    launch = library.packed_vocab_gradient_exact
    launch.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    launch.restype = ctypes.c_int
    result = [measure(rows, launch, not args.skip_triton_sweep, args.stress) for rows in (8192, 16384)]
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

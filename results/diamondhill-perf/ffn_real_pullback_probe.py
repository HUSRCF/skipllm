"""Replay Gate/Up and Down input gradients captured in a real FineWeb update."""

import argparse
import json
import sys
from pathlib import Path

import torch

import ddp_probe
import native_reader_wave64_ffn as staged
from gemm_probe import check_fp32, time_operator
from rocblas_gemm_scan import Rocblas
from vocab_column_algorithms_probe import relative_l2
from vocab_input_gradient_split_probe import float_destination


CAPTURES = {}
SEEN = {4096: 0, 768: 0}


@torch.library.custom_op("diamondhill_probe::capture_ffn_gradients", mutates_args=(), device_types="cuda")
def capture_gradients(hidden: torch.Tensor, weight: torch.Tensor,
                      gradient: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    d_hidden, d_weight = staged._linear_gradients(hidden, weight, gradient)
    if hidden.size(0) == 48 and weight.size(0) in SEEN:
        size = weight.size(0)
        SEEN[size] += 1
        if SEEN[size] == 12:
            CAPTURES[size] = tuple(tensor.detach().clone() for tensor in (weight, gradient, d_hidden))
    return d_hidden, d_weight


capture_gradients.register_fake(lambda hidden, weight, gradient: (torch.empty_like(hidden), torch.empty_like(weight)))


def backward(ctx, gradient):
    hidden, weight = ctx.saved_tensors
    d_hidden, d_weight = capture_gradients(hidden, weight, gradient)
    return d_hidden, d_weight.to(ctx.master_dtype), None, None


def compare(reference, output, left, right):
    return dict(bitwise_equal=torch.equal(reference.view(torch.int16), output.view(torch.int16)),
                relative_l2=relative_l2(reference, output), sampled_fp32_l2=check_fp32(output, left, right))


def measure(weight, upstream, training_reference, blas):
    width, channels = weight.size(1), weight.size(0)
    left = upstream.reshape(-1, channels)
    captured = training_reference.reshape(-1, width)
    reference = torch.empty_like(captured)
    output = torch.empty_like(captured)
    accumulator = torch.empty_like(captured, dtype=torch.float32)

    def control():
        torch.mm(left, weight, out=reference)

    before = time_operator(control)
    if not torch.equal(captured.view(torch.int16), reference.view(torch.int16)):
        raise RuntimeError("Replaying the training GEMM changed its BF16 output")

    search = []
    for cut in (channels, channels // 2, channels * 3 // 4, channels - 64):
        main = float_destination(blas, left[:, :cut], weight[:cut], accumulator, False)
        tail = float_destination(blas, left[:, cut:], weight[cut:], accumulator, True) if cut != channels else None

        def split():
            blas.check(blas.launch(main, 0))
            if tail is not None:
                blas.check(blas.launch(tail, 0))
            output.copy_(accumulator)

        search.append(dict(mode="float32-split", cut=cut, us=time_operator(split),
                           **compare(reference, output, left, weight)))

    for padding in (0, 32, 64, 128):
        column_weight = torch.empty_strided(weight.shape, (1, channels + padding), dtype=weight.dtype,
                                             device=weight.device)
        column_weight.copy_(weight)

        def transpose():
            torch.mm(left, column_weight, out=output)

        search.append(dict(mode="column-weight", pitch=channels + padding, us=time_operator(transpose),
                           **compare(reference, output, left, weight)))

    return dict(rows=left.size(0), width=width, channels=channels, input_zero_fraction=float((left == 0).float().mean()),
                incumbent_us=[before, time_operator(control)], candidates=search)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--probe-pullback-output", type=Path, required=True)
    probe, arguments = parser.parse_known_args()
    if (not torch.version.hip or torch.cuda.device_count() != 1
            or "--wave64-stage-ffn-weights" not in arguments):
        parser.error("Use the single-GCD FineWeb benchmark with staged FFN weights")
    sys.argv[1:] = arguments
    staged.staged_ffn_forward.register_autograd(backward, setup_context=staged._save_staged)
    try:
        if "--probe-endpoint" in arguments:
            import packed_gqa_forward_train_probe

            packed_gqa_forward_train_probe.main()
        else:
            ddp_probe.main()
    finally:
        staged.staged_ffn_forward.register_autograd(staged._staged_backward, setup_context=staged._save_staged)
    if set(CAPTURES) != set(SEEN):
        raise RuntimeError("Both FFN projections must execute in the 48-row training microbatch")
    blas = Rocblas(32)
    try:
        results = [measure(*CAPTURES[size], blas) for size in (4096, 768)]
    finally:
        blas.close()
    print(json.dumps(results, allow_nan=False), flush=True)
    probe.probe_pullback_output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

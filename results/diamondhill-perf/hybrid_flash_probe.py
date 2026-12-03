"""Compare CK attention forward with the existing AOTriton split backward."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import native_reader_aotriton as aot
from attention_layout_probe import sequence_major
from gemm_probe import time_operator
from native_reader_aotriton import ck_sequence_forward as ck_forward


def rel_l2(reference, candidate):
    reference = reference.detach().float()
    return float((reference - candidate.detach().float()).norm() / reference.norm())


def probe(batch, library):
    q = torch.randn(batch, 12, 1024, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 3, 1024, 64, device="cuda", dtype=torch.bfloat16)
    packed = torch.randn(batch, 1024, 2, 3, 64, device="cuda", dtype=torch.bfloat16)
    v = packed[:, :, 1].transpose(1, 2)
    grad = sequence_major(torch.randn_like(q))
    inputs = tuple(x.float().requires_grad_() for x in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        expected = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
    gradients = torch.autograd.grad(expected, inputs, grad.float())
    records = []
    baseline_output, baseline_lse = aot.direct_forward(library, q, k, v, .125, sequence_output=True)
    for name, impl in (("aotriton", aot.direct_forward), ("ck", ck_forward)):
        def forward():
            return impl(library, q, k, v, .125, sequence_output=True)

        def update():
            output, lse = forward()
            result = aot.split_backward(library, q, k, v, output, grad, lse, .125)
            return output, lse, result

        output, lse, result = update()
        if output.stride() != baseline_output.stride():
            raise ValueError(f"{name} forward did not preserve sequence-major layout")
        errors = {name: rel_l2(ref, actual) for name, ref, actual in
                  zip(("out", "dq", "dk", "dv"), (expected, *gradients), (output, *result), strict=True)}
        lse_difference = (lse - baseline_lse).abs().max().item()
        if not max(errors.values()) < .01 or not lse_difference < .01:
            raise ValueError(f"{name} forward and backward disagree with reference: {errors}, LSE {lse_difference}")
        records.append(dict(batch=batch, forward_impl=name, backward_impl="aotriton-split",
                            forward_us=time_operator(forward), forward_backward_us=time_operator(update),
                            lse_max_abs_difference=lse_difference, output_stride=output.stride(),
                            aotriton_output_relative_l2=rel_l2(baseline_output, output), fp32_relative_l2=errors))
    return records


def main():
    if sys.argv[1:2] in (["--train"], ["--train-streamed"]):
        if sys.argv[1] == "--train-streamed":
            from streamed_vocab_probe import main as train
        else:
            from ddp_probe import main as train

        del sys.argv[1]
        with patch.object(aot, "direct_forward", ck_forward):
            train()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--batch", type=int, nargs="+", default=(32, 8))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    library = aot.load_library(args.library)
    aot.setup_forward(library)
    rows = []
    for batch in args.batch:
        for row in probe(batch, library):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

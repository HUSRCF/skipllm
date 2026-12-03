"""Compare two AOTriton shims on identical BF16 causal GQA inputs."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention_layout_probe import sequence_major
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward, split_backward


def measure(batch, context, libraries):
    q = torch.randn(batch, 12, context, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 3, context, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, context, 2, 3, 64, device="cuda", dtype=torch.bfloat16)[:, :, 1].transpose(1, 2)
    g = sequence_major(torch.randn_like(q))
    inputs = [x.float().requires_grad_() for x in (q, k, v)]
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(*inputs, enable_gqa=True, is_causal=True)
    reference = (out.detach(), *torch.autograd.grad(out, inputs, g.float()))
    previous = None
    readings = []
    for name, library in libraries.items():
        def forward():
            return direct_forward(library, q, k, v, .125, sequence_output=True)

        output, lse = forward()

        def backward():
            return split_backward(library, q, k, v, output, g, lse, .125)

        def combined():
            result, normalizer = forward()
            return split_backward(library, q, k, v, result, g, normalizer, .125)

        actual = (output, *backward())
        errors = [float(torch.linalg.vector_norm(x.float() - y) / torch.linalg.vector_norm(y))
                  for x, y in zip(actual, reference, strict=True)]
        if not all(0 <= error < .01 for error in errors):
            raise ValueError(f"{name} differs from FP32: {errors}")
        readings.append(dict(library=name, batch=batch, context=context, fp32_relative_l2=errors,
                             bitwise_equal=([torch.equal(a, b) for a, b in zip(previous, actual, strict=True)]
                                            if previous is not None else None),
                             forward_us=time_operator(forward), backward_us=time_operator(backward),
                             combined_us=time_operator(combined)))
        previous = actual
    return readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    libraries = {"installed": load_library(args.baseline), "candidate": load_library(args.candidate)}
    for library in libraries.values():
        setup_forward(library)
    lines = []
    for batch, context in ((2, 137), (32, 1024), (48, 1024)):
        print(f"Checking {batch} sequences of {context} tokens", flush=True)
        lines += measure(batch, context, libraries)
        args.out.write_text(json.dumps(lines, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

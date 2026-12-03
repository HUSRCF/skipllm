"""Audit and time split backward on the installed ROCm attention library."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from gemm_probe import time_operator
from native_reader_aotriton import load_library, split_backward


def probe(library, batch, context, reordered_upstream):
    def input_tensor(heads, contiguous):
        value = torch.randn(batch, context, heads, 64, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        return (value.contiguous() if contiguous else value).requires_grad_()

    q, k, v = input_tensor(12, True), input_tensor(3, True), input_tensor(3, False)
    dout = torch.randn_like(q).transpose(1, 2).contiguous().transpose(1, 2) if reordered_upstream else torch.randn_like(q)
    def split():
        with torch.no_grad():
            out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, is_causal=True)
        return out, *split_backward(library, q, k, v, out, dout, lse, .125)

    def torch_update(backend, dtype):
        inputs = tuple(x.detach().to(dtype).requires_grad_() for x in (q, k, v))
        with sdpa_kernel(backend):
            result = scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
        return result, *torch.autograd.grad(result, inputs, dout.to(dtype))

    def errors(ref, result):
        values = {}
        for name, a, b in zip(("out", "dq", "dk", "dv"), ref, result, strict=True):
            a, b = a.detach().float(), b.detach().float()
            value = float((a - b).norm() / a.norm())
            if not value < .025:
                raise ValueError(f"BF16 {name} differs from FP32 by {value}")
            values[name] = value
        return values

    reference = torch_update(SDPBackend.MATH, torch.float32)
    split_errors = errors(reference, split())
    default_errors = errors(reference, torch_update(SDPBackend.FLASH_ATTENTION, torch.bfloat16))

    def default():
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            result = scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return torch.autograd.grad(result, (q, k, v), dout)

    return dict(batch=batch, context=context, reordered_upstream=reordered_upstream,
                default_us=time_operator(default), split_us=time_operator(split),
                default_relative_l2=default_errors, split_relative_l2=split_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(379)
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one ROCm GCD")
    library = load_library(args.library)
    results = []
    for batch, context, reordered in ((16, 1024, False), (16, 1024, True), (32, 1024, False), (2, 137, False)):
        print(f"Checking B={batch} T={context} reordered_upstream={reordered}", flush=True)
        row = probe(library, batch, context, reordered)
        print(json.dumps(row, allow_nan=False), flush=True)
        results.append(row)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

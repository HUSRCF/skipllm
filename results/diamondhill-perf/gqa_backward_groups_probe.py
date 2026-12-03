"""Measure AOTriton backward with smaller query groups and FP32 KV reduction."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention_layout_probe import sequence_major
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward, split_backward


def probe(batch, library):
    shape = batch, 1024, 64
    query = torch.randn(batch, 12, 1024, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(batch, 3, 1024, 64, device="cuda", dtype=torch.bfloat16)
    packed = torch.randn(batch, 1024, 2, 3, 64, device="cuda", dtype=torch.bfloat16)
    value = packed[:, :, 1].transpose(1, 2)
    upstream = sequence_major(torch.randn_like(query))
    out, lse = direct_forward(library, query, key, value, .125, sequence_output=True)
    inputs = tuple(t.float().requires_grad_() for t in (query, key, value))
    with sdpa_kernel(SDPBackend.MATH):
        reference = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
    grad_fp32 = torch.autograd.grad(reference, inputs, upstream.float())

    def reduce_heads(source, copies):
        batch, length, width = shape
        return source.reshape(batch, 3, copies, length, width).sum(dim=2, dtype=torch.float32).to(source.dtype)

    def gradients(k, v, copies):
        dq, dk, dv = split_backward(library, query, k, v, out, upstream, lse, .125)
        if copies == 1:
            return dq, dk, dv
        return dq, reduce_heads(dk, copies), reduce_heads(dv, copies)

    baseline = gradients(key, value, 1)
    for copies in (1, 2, 4):
        expanded_k = key if copies == 1 else key.repeat_interleave(copies, dim=1)
        expanded_v = value if copies == 1 else value.repeat_interleave(copies, dim=1)
        result = gradients(expanded_k, expanded_v, copies)
        errors = [float((a.float()-b).norm()/b.norm()) for a, b in zip(result, grad_fp32, strict=True)]
        layout_errors = [float((a.float()-b.float()).norm()/b.float().norm())
                         for a,b in zip(result, baseline, strict=True)]
        if max(errors) > .015:
            raise ValueError(f"Split factors {copies} failed the FP32 comparison: {errors}")
        prepacked = time_operator(lambda: gradients(expanded_k, expanded_v, copies))
        with_replication = (time_operator(lambda: gradients(key.repeat_interleave(copies, 1),
                                                            value.repeat_interleave(copies, 1), copies))
                            if copies != 1 else prepacked)
        yield dict(batch=batch, kv_copies=copies, prepacked_us=prepacked, including_repack_us=with_replication,
                   fp32_relative_l2=errors, baseline_relative_l2=layout_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    rows = []
    for batch in (8, 32):
        for row in probe(batch, library):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

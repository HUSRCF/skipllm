"""Time a single attention backward pass with query-band KV accumulation."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention_layout_probe import sequence_major
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward, split_backward
from packed_gqa_backward_probe import compare, faster_split, make_delta, tiled_dq


def measure(batch, library, streams_only):
    length, width = 1024, 64
    q = torch.randn(batch, 12, length, width, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 3, length, width, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, length, 2, 3, width, device="cuda", dtype=torch.bfloat16)
    v = v[:, :, 1].transpose(1, 2)
    upstream = sequence_major(torch.randn_like(q))
    out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
    if streams_only:
        sibling = torch.cuda.Stream()

        def separate(stream):
            return faster_split(library, q, k, v, out, upstream, lse, .125, pipeline=True, side_stream=stream)

        serial = separate(None)
        overlap = separate(sibling)
        if not all(torch.equal(a, b) for a, b in zip(serial, overlap, strict=True)):
            raise RuntimeError("Concurrent dQ and dK/dV differ from serial scheduling")
        result = dict(batch=batch, bitwise_equal=True, serial_us=time_operator(lambda: separate(None)),
                      parallel_us=time_operator(lambda: separate(sibling)))
        print(json.dumps(result, allow_nan=False), flush=True)
        return [result]
    inputs = [x.float().requires_grad_() for x in (q, k, v)]
    with sdpa_kernel(SDPBackend.MATH):
        result = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
    reference = torch.autograd.grad(result, inputs, upstream.float())
    del result, inputs

    def run(qm, warp_count, bands):
        delta = torch.empty_like(lse)
        dq = torch.empty_like(q)
        dk = torch.zeros((batch, 3, bands, length, width), dtype=torch.float32, device=q.device)
        dv = torch.zeros_like(dk)
        make_delta[(length // 32, batch * 12)](
            out, upstream, delta, length, width, out.stride(), upstream.stride(), 32, num_warps=4,
        )
        tiled_dq[(length // (qm // 4), batch * 3)](
            q, k, v, upstream, lse, delta, dq, length, width, math.log2(math.e),
            q.stride(), k.stride(), v.stride(), upstream.stride(), dq.stride(),
            qm, 32, True, True, dk, dv, bands, num_warps=warp_count,
            num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2,
        )
        return dq, (dk.sum(dim=2) * .125).to(q.dtype), dv.sum(dim=2).to(q.dtype)

    aot_us = time_operator(lambda: split_backward(library, q, k, v, out, upstream, lse, .125))
    packed_us = time_operator(lambda: faster_split(library, q, k, v, out, upstream, lse, .125, pipeline=True))
    rows = []
    for qm, warps in ((64, 2), (128, 2), (128, 4)):
        for bands in (1, 2, 4):
            cfg = (qm, warps, bands)
            actual = run(*cfg)
            check = compare(reference, actual)
            if max(check) > .01 or not all(math.isfinite(x) for x in check):
                raise ValueError(f"Fused gradient disagrees with FP32 for {cfg}: {check}")
            row = dict(batch=batch, config=cfg, us=time_operator(lambda: run(*cfg)),
                       fp32_relative_l2=check, repeat_relative_l2=compare(actual, run(*cfg)),
                       original_us=aot_us, split_wave64_us=packed_us)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--streams-only", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    batches = (32, 48) if args.streams_only else (48,)
    data = [row for batch in batches for row in measure(batch, library, args.streams_only)]
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Check shared-query forward and the fused dQ against their established wide layouts."""

import argparse
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_shared_gqa import shared_forward_from_source
from native_reader_wave64_attention import packed_backward
from shared_scores_attention_probe import build_tensors


def measure(library, forward, batch):
    q, k, v, dy, _, _ = build_tensors(library, batch)
    frequencies = 10000 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
    phase = torch.arange(1024, device="cuda", dtype=torch.float32)[:, None] * frequencies
    rope = phase.cos().bfloat16(), phase.sin().bfloat16()

    def original():
        return direct_forward(library, q, k, v, .125, sequence_output=True)

    def shared():
        return forward(library, q, k, v, .125, sequence_output=True)

    def gradient(result, split):
        out, lse = result
        return packed_backward(q, k, v, out, dy, lse, serial_kv=True, query_rope=rope, split_query_mask=split)

    cases = (("random", q, k), ("peaked", q * 8, k * 8), ("tied_queries", torch.zeros_like(q), k))
    parity = []
    for label, q, k in cases:
        standard, candidate = original(), shared()
        expected = gradient(standard, False)
        actual = gradient(candidate, True)
        parity.append({"case": label,
                       "out": torch.equal(standard[0].view(torch.int16), candidate[0].view(torch.int16)),
                       "lse": torch.equal(standard[1].view(torch.int32), candidate[1].view(torch.int32)),
                       "gradient": [torch.equal(a.view(torch.int16), b.view(torch.int16))
                                    for a, b in zip(expected, actual, strict=True)]})

    q, k = cases[0][1:]
    standard, candidate = original(), shared()
    fwd = time_operator(original), time_operator(shared), time_operator(original)
    bwd = (time_operator(lambda: gradient(standard, False)), time_operator(lambda: gradient(candidate, True)),
           time_operator(lambda: gradient(standard, False)))
    return {"batch": batch, "forward_us": fwd, "backward_us": bwd, "parity": parity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    forward = shared_forward_from_source(args.source, wide_query=True)
    report = []
    for batch in (56, 64):
        row = measure(library, forward, batch)
        report.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

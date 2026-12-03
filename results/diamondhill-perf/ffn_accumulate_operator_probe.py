"""Measure preserving BF16 FFN partials while accumulating directly in FP32."""

import argparse
import json
from pathlib import Path

import torch

from ffn_accumulate_train_probe import accumulate
from gemm_probe import time_operator


def measure(width, output_width):
    shape = output_width, width
    initial = torch.randn(shape, device="cuda", dtype=torch.float32)
    partial = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    partial.view(-1)[0] = -0.0
    expected = torch.empty_like(initial)
    candidate = torch.empty_like(initial)
    expected.copy_(partial.float())
    accumulate(candidate, partial, first=True)
    first_matches = torch.equal(expected.view(torch.int32), candidate.view(torch.int32))
    expected.copy_(initial)
    candidate.copy_(initial)

    def control():
        expected.add_(partial.float())

    def direct():
        accumulate(candidate, partial, first=False)

    before = time_operator(control)
    elapsed = time_operator(direct)
    matches = torch.equal(expected.view(torch.int32), candidate.view(torch.int32))
    if not (first_matches and matches):
        raise RuntimeError(f"Direct accumulation changed gradients for {shape}")
    return dict(shape=shape, control_us=[before, time_operator(control)], direct_us=elapsed,
                accumulation_bitwise=matches, first_copy_bitwise=first_matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    result = [measure(width, output) for width, output in ((768, 4096), (2048, 768))]
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

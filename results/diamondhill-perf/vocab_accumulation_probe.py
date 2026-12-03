"""Compare exact BF16-to-FP32 accumulation for one full vocabulary weight gradient."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl

from gemm_probe import time_operator


@triton.jit
def accumulate(accumulator, gradient, count: tl.constexpr, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    current = tl.load(accumulator + offsets, valid, other=0)
    incoming = tl.load(gradient + offsets, valid, other=0).to(tl.float32)
    tl.store(accumulator + offsets, current + incoming, valid)


def probe(count):
    start = torch.randn(count, dtype=torch.float32, device="cuda") * 0.001
    inputs = [torch.randn(count, dtype=torch.bfloat16, device="cuda") * (2.0 ** -power)
              for power in (4, 8, 12)]
    output = torch.empty_like(start)

    def separate(gradient):
        return output.add_(gradient.float())

    def mixed(gradient):
        return output.add_(gradient)

    def exact_sequence(implementation):
        output.copy_(start)
        for gradient in inputs:
            implementation(gradient)
        return output.clone()

    reference = exact_sequence(separate)
    baseline = time_operator(lambda: separate(inputs[0]))
    candidates = [{"method": "mixed_atten",
                   "mismatches": int(torch.count_nonzero(exact_sequence(mixed).view(torch.int32) !=
                                                         reference.view(torch.int32))),
                   "us": time_operator(lambda: mixed(inputs[0]))}]
    for block, warps in ((512, 2), (1024, 2), (2048, 2), (2048, 4), (4096, 4), (4096, 8), (8192, 4)):
        def trial(gradient):
            return accumulate[(triton.cdiv(count, block),)](output, gradient, count, block, num_warps=warps)

        mismatches = int(torch.count_nonzero(exact_sequence(trial).view(torch.int32) != reference.view(torch.int32)))
        candidates.append(dict(method="triton", block=block, warps=warps, mismatches=mismatches,
                               us=time_operator(lambda: trial(inputs[0]))))
    return dict(elements=count, baseline_us=baseline, candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one AMD GCD")
    torch.manual_seed(379)
    result = probe(50257 * 768)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.out.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()

"""Measure fusing the FFN down-projection input gradient with SwiGLU backward."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton import language as tl
from triton.language.extra import libdevice
from torch.cuda import tunable

from gemm_probe import time_operator
from native_reader_wave64_swiglu import backward as swiglu_backward
from swiglu_probe import relative_error


@triton.jit
def derivative_gemm(upstream, weight, packed, output, tokens: tl.constexpr, width: tl.constexpr,
                    channels: tl.constexpr, block_m: tl.constexpr, block_n: tl.constexpr,
                    block_k: tl.constexpr, group: tl.constexpr):
    index = tl.program_id(0)
    tiles_n: tl.constexpr = width // block_n
    tiles_per_group: tl.constexpr = group * tiles_n
    pair = index % tiles_per_group
    row = (index // tiles_per_group * group + pair % group) * block_m + tl.arange(0, block_m)
    column = (pair // group) * block_n + tl.arange(0, block_n)
    k = tl.arange(0, block_k)
    total = tl.full((block_m, block_n), 0, tl.float32)
    for start in range(0, channels, block_k):
        d = tl.load(upstream + row[:, None] * channels + (start + k[None, :]))
        w = tl.load(weight + (start + k[:, None]) * width + column[None, :])
        total = tl.dot(d, w, total)
    address = row[:, None] * (2 * width) + column[None, :]
    gate = tl.load(packed + address).to(tl.float32)
    up = tl.load(packed + address + width).to(tl.float32)
    d = total.to(tl.bfloat16).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    sigmoid = 1.0 / denominator
    grad_silu = (d * up) * sigmoid
    tl.store(output + address, grad_silu * (1.0 + gate * (1.0 - sigmoid)))
    tl.store(output + address + width, d * (gate / denominator))


CONFIGS = (
    (64, 64, 32, 4, 1, 16, 4), (64, 64, 64, 4, 2, 16, 8),
    (64, 128, 32, 4, 1, 16, 4), (64, 128, 64, 4, 2, 16, 4),
    (64, 256, 32, 4, 1, 32, 8), (128, 32, 64, 4, 2, 16, 4),
    (128, 64, 32, 4, 1, 16, 8), (128, 64, 64, 4, 2, 16, 4),
    (128, 64, 64, 4, 2, 32, 4), (128, 128, 32, 4, 1, 32, 4),
    (128, 128, 64, 4, 1, 32, 4), (128, 128, 64, 4, 2, 32, 8),
    (128, 256, 32, 8, 2, 32, 4), (256, 64, 32, 4, 1, 32, 8),
)


def probe(tokens):
    packed = torch.randn(tokens, 4096, dtype=torch.bfloat16, device="cuda") * .55
    upstream = torch.randn(tokens, 768, dtype=torch.bfloat16, device="cuda") * .01
    weight = torch.randn(768, 2048, dtype=torch.bfloat16, device="cuda") * .004

    def baseline():
        return swiglu_backward(packed, upstream @ weight)

    expected = baseline()
    baseline_us = time_operator(baseline)
    measurements = []
    for config in CONFIGS:
        m, n, k, waves, stages, mfma, group = config
        assert tokens % (m * group) == 0 and 2048 % n == 0 and 768 % k == 0

        def fused():
            gradient = torch.empty_like(packed)
            derivative_gemm[(tokens // m * (2048 // n),)](
                upstream, weight, packed, gradient, tokens, 2048, 768, m, n, k, group,
                num_warps=waves, num_stages=stages, matrix_instr_nonkdim=mfma,
            )
            return gradient

        try:
            elapsed = time_operator(fused)
        except triton.OutOfResources as error:
            measurements.append(dict(config=config, error=str(error)))
        else:
            measurements.append(dict(config=config, us=elapsed))
    best = min((row for row in measurements if "us" in row), key=lambda row: row["us"])
    m, n, k, waves, stages, mfma, group = best["config"]
    actual = fused()
    # Arithmetic can differ inside the matrix product. Check full BF16 gradients.
    best["relative_l2"] = relative_error(expected, actual)
    if not best["relative_l2"] < .003:
        raise ValueError(f"Unexpected fused derivative error: {best}")
    return dict(tokens=tokens, baseline_us=baseline_us, best=best, candidates=measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    result = []
    for tokens in (32768, 49152):
        value = probe(tokens)
        result.append(value)
        print(json.dumps(value), flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

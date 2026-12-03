"""Replay SwiGLU and Gate/Up pullback with a padded gradient or separate streams."""

import argparse
import csv
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.cuda import tunable
from triton.language.extra import libdevice

from gemm_probe import time_operator
from native_reader_wave64_swiglu import swiglu_backward


PAD = 96


@triton.jit
def padded_swiglu_backward(packed, upstream, output, width: tl.constexpr, block: tl.constexpr,
                           pad: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    row, col = index // width, index % width
    source = row * (2 * width) + col
    destination = row * (2 * width + pad) + col
    gate = tl.load(packed + source).to(tl.float32)
    up = tl.load(packed + source + width).to(tl.float32)
    grad = tl.load(upstream + index).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    sigmoid = 1.0 / denominator
    grad_silu = (grad * up) * sigmoid
    tl.store(output + destination, grad_silu * (1.0 + gate * (1.0 - sigmoid)))
    tl.store(output + destination + width, grad * (gate / denominator))


def padded_table(base, destination):
    with base.open(newline="") as stream:
        records = list(csv.reader(stream))
    solutions = {tuple(row[:2]): row[2:] for row in records}
    for rows in (32768, 49152):
        for layout, dims in (("NN", f"768_{rows}_4096"), ("NT", f"768_4096_{rows}")):
            operation = f"GemmTunableOp_BFloat16_{layout}"
            key = f"{layout.lower()}_{dims}_ld_768_4096_768"
            padded = f"{layout.lower()}_{dims}_ld_768_{4096 + PAD}_768"
            records.append([operation, padded, *solutions[operation, key]])
    with destination.open("x", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(records)


def run(rows):
    options = {"device": "cuda", "dtype": torch.bfloat16}
    hidden = torch.randn((rows, 768), **options)
    weight = torch.randn((4096, 768), **options)
    packed = torch.randn((rows, 4096), **options)
    upstream = torch.randn((rows, 2048), **options)
    dense = torch.empty_like(packed)
    padded = torch.empty_strided(packed.shape, (4096 + PAD, 1), **options)
    dx, dw = torch.empty_like(hidden), torch.empty_like(weight)
    compute = torch.cuda.current_stream()
    second = torch.cuda.Stream()

    def activation(pad):
        count = upstream.numel()
        if pad:
            padded_swiglu_backward[(count // 2048,)](packed, upstream, padded, 2048, 2048, PAD, num_warps=8)
            return padded
        swiglu_backward[(count // 2048,)](packed, upstream, dense, count, 2048, 2048, num_warps=8)
        return dense

    def backward(pad=False, overlap=False, high_priority=False):
        gradient = activation(pad)
        if overlap:
            weight_stream = priority if high_priority else second
            weight_stream.wait_stream(compute)
            with torch.cuda.stream(weight_stream):
                torch.mm(gradient.T, hidden, out=dw)
            torch.mm(gradient, weight, out=dx)
            compute.wait_stream(weight_stream)
        else:
            torch.mm(gradient, weight, out=dx)
            torch.mm(gradient.T, hidden, out=dw)
        return gradient, dx, dw

    priority = torch.cuda.Stream(priority=-1)
    first = time_operator(backward)
    reference = [tensor.clone() for tensor in backward()]
    variants = []
    for pad, overlap, high_priority in ((True, False, False), (False, True, False), (True, True, False),
                                        (False, True, True), (True, True, True)):
        def call():
            return backward(pad, overlap, high_priority)

        elapsed = time_operator(call)
        exact = [torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(reference, call())]
        variants.append({"pad": PAD if pad else 0, "overlap": overlap, "priority": high_priority,
                         "us": elapsed, "exact_gradient_dx_dw": exact})
    last = time_operator(backward)
    activation_base = time_operator(lambda: activation(False))
    activation_pad = time_operator(lambda: activation(True))
    return {"rows": rows, "baseline_us": [first, last], "variants": variants,
            "swiglu_only_us": [activation_base, activation_pad]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select exactly one ROCm GCD")
    table = args.out.with_suffix(".csv")
    padded_table(args.base_table, table)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(table)):
        raise RuntimeError(f"Cannot load {table}")
    torch.manual_seed(379)
    args.out.write_text(json.dumps([run(rows) for rows in (32768, 49152)], indent=2) + "\n")


if __name__ == "__main__":
    main()

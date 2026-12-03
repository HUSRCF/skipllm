"""Benchmark writing the attention output-projection gradient in head-major order."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import packed_backward
from shared_scores_attention_probe import build_tensors


def probe(library, batch):
    q, k, v, _, out, lse = build_tensors(library, batch)
    tokens = batch * q.size(2)
    grad = torch.randn(tokens, 768, device="cuda", dtype=q.dtype)
    weight = torch.randn(768, 768, device="cuda", dtype=q.dtype) * .004
    heads = weight.reshape(768, 12, 64).transpose(0, 1)
    expanded = grad.unsqueeze(0).expand(12, -1, -1)

    def ordinary_projection():
        return (grad @ weight).view(batch, 1024, 12, 64).transpose(1, 2)

    def batched_projection():
        return torch.bmm(expanded, heads).view(12, batch, 1024, 64).transpose(0, 1)

    usual = ordinary_projection()
    head_major = usual.contiguous()
    batched = batched_projection()
    correct = torch.equal(usual.view(torch.int16), batched.view(torch.int16))
    diff = float((usual.float() - batched.float()).norm() / usual.float().norm())
    if diff > .003:
        raise ValueError(f"Gradient projection relative L2 is {diff}")

    def attention(gradient):
        return packed_backward(q, k, v, out, gradient, lse, serial_kv=True)

    expected = attention(usual)
    proposed = attention(head_major)
    attention_exact = all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(expected, proposed))
    if not attention_exact:
        raise ValueError("Changing the layout of an identical input altered attention gradients")
    return dict(
        batch=batch, reference_projection_us=time_operator(ordinary_projection),
        head_batched_projection_us=time_operator(batched_projection), projection_bitwise=correct,
        projection_relative_l2=diff, reference_backward_us=time_operator(lambda: attention(usual)),
        head_major_backward_us=time_operator(lambda: attention(head_major)),
        explicit_copy_and_backward_us=time_operator(lambda: attention(usual.contiguous())),
        head_batched_backward_us=time_operator(lambda: attention(batched)),
        fused_reference_us=time_operator(lambda: attention(ordinary_projection())),
        fused_head_batched_us=time_operator(lambda: attention(batched_projection())),
        reference_strides=list(usual.stride()), head_batched_strides=list(batched.stride()),
        copy_preserved_gradients=attention_exact,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=(32, 48))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot read the tuning table {args.table}")
    library = load_library(args.library)
    setup_forward(library)
    result = []
    for batch in args.batches:
        row = probe(library, batch)
        result.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

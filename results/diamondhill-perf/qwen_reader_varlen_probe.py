"""Check bottom-right causal attention on the Qwen Reader's packed BF16 queries."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from native_reader_qwen35 import packed_reader_attention


def relative_l2(expected, actual):
    expected, actual = expected.detach().float(), actual.detach().float()
    return float((expected - actual).norm() / expected.norm())


def check(*, native_rectangular):
    key_lengths = (119, 205, 251)
    query_lengths = (31, 77, 89)

    def offsets(lengths):
        return F.pad(torch.tensor(lengths, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32), (1, 0))

    def random(lengths, heads):
        return tuple(torch.randn(n, heads, 256, dtype=torch.bfloat16, device="cuda", requires_grad=True)
                     for n in lengths)

    query, key, value = random(query_lengths, 8), random(key_lengths, 2), random(key_lengths, 2)

    def reference(q, k, v):
        positions = torch.arange(len(k) - len(q), len(k), device="cuda")
        mask = torch.arange(len(k), device="cuda") <= positions[:, None]
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
                                                  attn_mask=mask, enable_gqa=True).transpose(0, 1)

    expected = torch.cat([reference(*row) for row in zip(query, key, value, strict=True)])
    key_offsets = offsets(key_lengths)
    bank_indices = None
    if torch.version.hip and not native_rectangular:
        bank_indices = torch.cat([torch.arange(int(end) - n, int(end), device="cuda")
                                  for end, n in zip(key_offsets.tolist()[1:], query_lengths, strict=True)])
    actual = packed_reader_attention(torch.cat(query), torch.cat(key), torch.cat(value), offsets(query_lengths),
                                     key_offsets, max(query_lengths), max(key_lengths), query_bank_indices=bank_indices)
    upstream = torch.randn_like(expected)
    expected_grad = torch.autograd.grad(expected, (*query, *key, *value), upstream)
    actual_grad = torch.autograd.grad(actual, (*query, *key, *value), upstream)
    return {"query_lengths": query_lengths, "key_lengths": key_lengths,
            "output_relative_l2": relative_l2(expected, actual),
            "gradient_relative_l2": [relative_l2(a, b) for a, b in zip(expected_grad, actual_grad, strict=True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native-rectangular", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(379)
    report = {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "hip": torch.version.hip, "native_rectangular": args.native_rectangular or not torch.version.hip,
              **check(native_rectangular=args.native_rectangular)}
    text = json.dumps(report, indent=2, allow_nan=False)
    args.out.write_text(text + "\n")
    print(text, flush=True)
    if max(report["output_relative_l2"], *report["gradient_relative_l2"]) > .01:
        raise RuntimeError("Packed causal attention differs from the explicit causal reference")


if __name__ == "__main__":
    main()

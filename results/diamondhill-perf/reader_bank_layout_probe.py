"""Measure reusable BF16 KV layouts with the FineWeb attention kernels."""

import argparse
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from native_reader_shared_gqa import shared_forward_from_source
from native_reader_wave64_attention import packed_backward


def bank_layout(k, v, name):
    batch, heads, sequence, width = k.shape
    if name == "head-major":
        return k.contiguous(), v.contiguous()
    if name == "paired-head-major":
        key_value = k.new_empty((batch, heads, sequence, 2 * width))
        key, value = key_value.split(width, dim=-1)
    else:
        if name.startswith("head-pitch-"):
            pitch = int(name.rsplit("-", 1)[-1])
            strides = (heads * sequence * pitch, sequence * pitch, pitch, 1)
        elif name.startswith("sequence-pitch-"):
            pitch = int(name.rsplit("-", 1)[-1])
            strides = (sequence * pitch, width, pitch, 1)
        else:
            raise ValueError(f"Unrecognized bank layout: {name}")
        key, value = (torch.empty_strided(t.shape, strides, device=t.device, dtype=t.dtype) for t in (k, v))
    key.copy_(k)
    value.copy_(v)
    return key, value


def bits_equal(actual, expected):
    integer = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
    return torch.equal(actual.view(integer), expected.view(integer))


def evaluate(forward, batch, reverse):
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    query = torch.randn(batch, 12, 1024, 64, **bf16)
    key = torch.randn(batch, 3, 1024, 64, **bf16)
    value = torch.randn(batch, 1024, 2, 3, 64, **bf16)[:, :, 1].transpose(1, 2)
    dy = torch.randn(batch, 1024, 12, 64, **bf16).transpose(1, 2)
    frequency = 10000 ** (-torch.arange(32, device=query.device).float() / 32)
    phase = torch.arange(1024, device=query.device).float()[:, None] * frequency
    rope = (phase.cos().bfloat16(), phase.sin().bfloat16())

    def attend(k, v):
        return forward(None, query, k, v, .125, sequence_output=True)

    out, lse = attend(key, value)

    def backward(k, v):
        return packed_backward(query, k, v, out, dy, lse, serial_kv=True, query_rope=rope, split_query_mask=True)

    def times(k, v):
        return dict(forward_us=time_operator(lambda: attend(k, v)),
                    backward_us=time_operator(lambda: backward(k, v)))

    baseline = (out, lse, *backward(key, value))
    first = times(key, value)
    variants = []
    names = ["head-major", "head-pitch-96", "head-pitch-128", "head-pitch-160",
             "sequence-pitch-192", "sequence-pitch-256", "paired-head-major"]
    for name in reversed(names) if reverse else names:
        k, v = bank_layout(key, value, name)
        actual = (*attend(k, v), *backward(k, v))
        exact = {name: bits_equal(a, b) for name, a, b in zip(("out", "lse", "dq", "dk", "dv"),
                                                               actual, baseline, strict=True)}
        variants.append(dict(layout=name, k_stride=k.stride(), v_stride=v.stride(), exact=exact,
                             copy_us=time_operator(lambda: bank_layout(key, value, name)), **times(k, v)))
        print(json.dumps(variants[-1]), flush=True)
    last = times(key, value)
    return dict(batch=batch, baseline_stride=[key.stride(), value.stride()], baseline=[first, last], variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    with torch.inference_mode():
        report = evaluate(shared_forward_from_source(args.source), args.rows // 1024, args.reverse)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Measure the actual FineWeb attention layouts with the same AOTriton split backward."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward, split_backward


def sequence_major(tensor):
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def probe(batch, library, direct):
    query = torch.randn(batch, 12, 1024, 64, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(batch, 3, 1024, 64, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(batch, 1024, 2, 3, 64, device="cuda", dtype=torch.bfloat16)
    value = projection[:, :, 1].transpose(1, 2)
    upstream = sequence_major(torch.randn_like(query))
    inputs = tuple(x.float().requires_grad_() for x in (query, key, value))
    with sdpa_kernel(SDPBackend.MATH):
        result = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
        reference = (result.detach(), *torch.autograd.grad(result, inputs, upstream.float()))

    layouts = {
        "existing": (query, key, value),
        "query-sequence-major": (sequence_major(query), key, value),
        "query-key-sequence-major": (sequence_major(query), sequence_major(key), value),
        "all-sequence-major": (sequence_major(query), sequence_major(key), sequence_major(value)),
        "all-head-major": (query, key, value.contiguous()),
    }
    if direct:
        layouts.update({"direct-head-output": (query, key, value),
                        "direct-sequence-output": (query, key, value)})
    baseline = None
    for name, tensors in layouts.items():
        def run():
            if name.startswith("direct-"):
                out, lse = direct_forward(library, *tensors, .125, sequence_output=name == "direct-sequence-output")
            else:
                out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(*tensors, is_causal=True)
            flat = out.transpose(1, 2).reshape(batch, 1024, -1)
            grads = split_backward(library, *tensors, out, upstream, lse, .125)
            return out, flat, *grads

        output, flat, dq, dk, dv = run()
        actual = (output, dq, dk, dv)
        error = [float((a.float() - b).norm() / b.norm()) for a, b in zip(actual, reference, strict=True)]
        if max(error) > .01:
            raise ValueError(f"{name}: gradients disagree with FP32 by {error}")
        if baseline is None:
            baseline = actual
        yield dict(
            batch=batch,
            layout=name,
            input_strides=[x.stride() for x in tensors],
            output_stride=output.stride(),
            flatten_is_view=flat.data_ptr() == output.data_ptr(),
            bitwise_equal=[torch.equal(a, b) for a, b in zip(actual, baseline, strict=True)],
            fp32_relative_l2=error,
            forward_backward_us=time_operator(run),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--direct-forward", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    library = load_library(args.library)
    if args.direct_forward:
        setup_forward(library)
    report = []
    for batch in (8, 32):
        for row in probe(batch, library, args.direct_forward):
            report.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

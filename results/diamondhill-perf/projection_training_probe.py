"""Measure projection candidates through the real FineWeb training step."""

import argparse
import sys

import torch
from torch.nn import functional as F

import ddp_probe
from gate_epilogue_probe import run as gate_epilogue
from native_reader_model import Block, rotate
from native_reader_wave64_swiglu import backward as swiglu_backward


@torch.library.custom_op("diamondhill::gate_swiglu_probe", mutates_args=(), device_types="cuda")
def packed_gate(hidden: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return gate_epilogue(hidden, weight, (128, 64, 32, 4, 2, 16))


@packed_gate.register_fake
def fake_gate(hidden, weight):
    return hidden.new_empty((hidden.size(0), weight.size(0))), hidden.new_empty(
        (hidden.size(0), weight.size(0) // 2),
    )


def save_gate(ctx, inputs, output):
    projected, _ = output
    ctx.mark_non_differentiable(projected)
    ctx.save_for_backward(*inputs, projected)


def backward(ctx, grad_unused, grad):
    hidden, weight, projected = ctx.saved_tensors
    gradient = swiglu_backward(projected, grad)
    return gradient @ weight, gradient.T @ hidden


packed_gate.register_autograd(backward, setup_context=save_gate)


def forward(block, x, norm, key, value, cos, sin, heads, dim, causal, mask, variant):
    batch, context, width = x.shape
    query = block.q(norm).reshape(batch, context, heads, dim)
    if variant == "sequence-major-query":
        query = rotate(query, cos[:, None].to(query.dtype), sin[:, None].to(query.dtype)).transpose(1, 2)
    else:
        query = rotate(query.transpose(1, 2), cos.to(query.dtype), sin.to(query.dtype))
    attn = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, is_causal=causal,
                                         enable_gqa=heads != key.size(1))
    x = x + block.out(attn.transpose(1, 2).reshape(batch, context, width))
    normalized = block.ffn_norm(x)
    if variant == "fused-gate" and batch * context == 8192 and width == 768:
        hidden = normalized.reshape(-1, width).to(torch.bfloat16)
        _, activated = packed_gate(hidden, block.gate_up.weight.to(torch.bfloat16))
        activated = activated.reshape(batch, context, -1)
    else:
        activated = block.ffn_activation(block.gate_up(normalized))
    return x + block.down(activated)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-projection", choices=("sequence-major-query", "sequence-major-output", "fused-gate"),
                        required=True)
    args, tail = parser.parse_known_args()
    if not torch.version.hip or "--benchmark" not in tail or "--compile-projections" not in tail:
        parser.error("This probe requires compiled ROCm benchmark mode")

    def patched(self, x, norm, k, v, cos, sin, heads, dim, causal, mask=None):
        return forward(self, x, norm, k, v, cos, sin, heads, dim, causal, mask, args.probe_projection)

    if args.probe_projection == "sequence-major-output":
        tail.append("--aotriton-sequence-output")
    else:
        Block.forward = patched
    sys.argv = [sys.argv[0], *tail]
    ddp_probe.main()


if __name__ == "__main__":
    main()

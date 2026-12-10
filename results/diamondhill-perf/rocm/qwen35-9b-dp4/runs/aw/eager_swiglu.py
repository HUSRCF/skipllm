"""Fuse Qwen's eager SwiGLU while retaining the intermediate BF16 roundings."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def eager_swiglu(gate, up, incoming, lookup, derivatives, first, second,
                 elements: tl.constexpr, block: tl.constexpr,
                 backward: tl.constexpr, use_table: tl.constexpr, exact_divide: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    saved_gate = tl.load(gate + offset, valid, other=0)
    g = saved_gate.to(tl.float32)
    u = tl.load(up + offset, valid, other=0).to(tl.float32)
    if use_table:
        index = saved_gate.to(tl.uint16, bitcast=True).to(tl.int32)
        rounded_silu = tl.load(lookup + index).to(tl.float32)
    else:
        denom = 1.0 + libdevice.exp(-g)
        activation = tl.div_rn(g, denom) if exact_divide else g / denom
        rounded_silu = activation.to(tl.bfloat16).to(tl.float32)
    if backward:
        if use_table:
            sigmoid = tl.load(derivatives + index)
            factor = tl.load(derivatives + 65536 + index)
        else:
            sigmoid = tl.div_rn(1.0, denom) if exact_divide else 1.0 / denom
            factor = tl.fma(g, 1.0 - sigmoid, 1.0)
        dy = tl.load(incoming + offset, valid, other=0).to(tl.float32)
        # ATen multiplies and rounds the incoming SiLU cotangent before SiLU backward.
        d_silu = (dy * u).to(tl.bfloat16).to(tl.float32)
        tl.store(first + offset, (d_silu * sigmoid) * factor, valid)
        tl.store(second + offset, dy * rounded_silu, valid)
    else:
        tl.store(first + offset, rounded_silu * u, valid)


def build_tables(device):
    codes = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(torch.bfloat16)
    values = codes.float()
    sigmoid = 1.0 / (1.0 + torch.exp(-values))
    factor = torch.addcmul(torch.ones_like(values), values, 1.0 - sigmoid)
    return torch.nn.functional.silu(codes), torch.stack((sigmoid, factor))


def launch(gate, up, first, *, config, grad=None, second=None, tables=None):
    method, block, waves = config
    lookup, derivatives = tables if tables is not None else (None, None)
    return eager_swiglu[(triton.cdiv(gate.numel(), block),)](
        gate, up, grad, lookup, derivatives, first, second, gate.numel(), block,
        grad is not None, method == "table", method == "div-rn",
        num_warps=waves, enable_fp_fusion=False,
    )


class FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, config, tables):
        output = torch.empty_like(gate)
        launch(gate, up, output, config=config, tables=tables)
        ctx.save_for_backward(gate, up)
        ctx.config = config
        ctx.tables = tables
        return output

    @staticmethod
    def backward(ctx, incoming):
        gate, up = ctx.saved_tensors
        d_gate, d_up = torch.empty_like(gate), torch.empty_like(up)
        launch(gate, up, d_gate, config=ctx.config, grad=incoming.contiguous(), second=d_up, tables=ctx.tables)
        return d_gate, d_up, None, None

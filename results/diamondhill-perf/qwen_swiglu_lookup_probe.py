"""Fuse the eager BF16 SwiGLU multiplications while preserving native SiLU rounding."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from torch.nn import functional as F
import triton
from triton import language as tl


@triton.jit
def _lookup_swiglu(gate, up, lookup, derivative, incoming, first, second, count: tl.constexpr,
                   block: tl.constexpr, backward: tl.constexpr, full_backward: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    valid = offsets < count
    index = tl.load(gate + offsets, valid, 0).to(tl.uint16, bitcast=True).to(tl.int32)
    silu = tl.load(lookup + index).to(tl.float32)
    value = tl.load(up + offsets, valid, 0).to(tl.float32)
    if backward:
        gradient = tl.load(incoming + offsets, valid, 0).to(tl.float32)
        gate_gradient = gradient * value
        if full_backward:
            sigmoid = tl.load(derivative + index)
            factor = tl.load(derivative + 65536 + index)
            # Multiplication backward rounded this cotangent before ATen's SiLU pullback.
            gate_gradient = gate_gradient.to(tl.bfloat16).to(tl.float32) * sigmoid * factor
        tl.store(first + offsets, gate_gradient, valid)
        tl.store(second + offsets, gradient * silu, valid)
    else:
        tl.store(first + offsets, silu * value, valid)


def build_lookup(device):
    encoded = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    return F.silu(encoded.view(torch.bfloat16))


def build_derivative_lookup(device):
    encoded = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
    value = encoded.view(torch.bfloat16).float()
    sigmoid = 1.0 / (1.0 + torch.exp(-value))
    factor = torch.addcmul(torch.ones_like(value), value, 1.0 - sigmoid)
    return torch.stack((sigmoid, factor))


class LookupSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, lookup, derivative):
        if (gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16 or gate.shape != up.shape
                or not gate.is_contiguous() or not up.is_contiguous()):
            raise ValueError("Expected contiguous matched BF16 SwiGLU projections")
        output = torch.empty_like(gate)
        block = 1024
        _lookup_swiglu[(triton.cdiv(gate.numel(), block),)](
            gate, up, lookup, None, None, output, None, gate.numel(), block, False, False, num_warps=4
        )
        ctx.save_for_backward(gate, up, lookup, derivative)
        return output

    @staticmethod
    def backward(ctx, incoming):
        gate, up, lookup, derivative = ctx.saved_tensors
        incoming = incoming.contiguous()
        d_silu, d_up = torch.empty_like(gate), torch.empty_like(up)
        block = 1024
        _lookup_swiglu[(triton.cdiv(gate.numel(), block),)](
            gate, up, lookup, derivative, incoming, d_silu, d_up, gate.numel(), block, True,
            derivative is not None, num_warps=4,
        )
        d_gate = torch.ops.aten.silu_backward(d_silu, gate) if derivative is None else d_silu
        return d_gate, d_up, None, None


@contextmanager
def lookup_swiglu_scope(model, *, full_backward, enabled=True):
    if model.config.hidden_act != "silu":
        raise ValueError("The lookup requires SiLU projections")
    modules = [module for module in model.modules()
               if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn"))]
    if not modules:
        raise ValueError("The lookup scope did not find any SwiGLU modules")
    calls = Counter()
    tables = {}

    def fused(module, original):
        def forward(hidden):
            if not live or not hidden.is_cuda:
                return original(hidden)
            gate, up = module.gate_proj(hidden), module.up_proj(hidden)
            if gate.device not in tables:
                # Validation can initialize the tables before autograd first saves them.
                with torch.inference_mode(False), torch.no_grad(), torch.autocast("cuda", enabled=False):
                    lookup = build_lookup(gate.device)
                    derivative = build_derivative_lookup(gate.device) if full_backward else None
                tables[gate.device] = lookup, derivative
            calls[tuple(hidden.shape)] += 1
            return module.down_proj(LookupSwiGLU.apply(gate, up, *tables[gate.device]))
        return forward

    live = enabled

    def select(active):
        nonlocal live
        live = active

    with ExitStack() as stack:
        for module in modules:
            stack.enter_context(patch.object(module, "forward", fused(module, module.forward)))
        yield select, calls

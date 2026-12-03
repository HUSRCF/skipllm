"""Packed SwiGLU for the 2,048-wide FineWeb FFN on gfx90a."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from native_reader_model import packed_swiglu


@triton.jit
def swiglu_forward(packed, output, count: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    offset = index + (index // width) * width
    gate = tl.load(packed + offset, index < count, 0).to(tl.float32)
    up = tl.load(packed + offset + width, index < count, 0).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    tl.store(output + index, (gate / denominator) * up, index < count)


@triton.jit
def swiglu_backward(packed, upstream, output, count: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    offset = index + (index // width) * width
    gate = tl.load(packed + offset, index < count, 0).to(tl.float32)
    up = tl.load(packed + offset + width, index < count, 0).to(tl.float32)
    grad = tl.load(upstream + index, index < count, 0).to(tl.float32)
    denominator = 1.0 + libdevice.exp(-gate)
    sigmoid = 1.0 / denominator
    grad_silu = (grad * up) * sigmoid
    tl.store(output + offset, grad_silu * (1.0 + gate * (1.0 - sigmoid)), index < count)
    tl.store(output + offset + width, grad * (gate / denominator), index < count)


def output_tensor(packed):
    return packed.new_empty((*packed.shape[:-1], packed.size(-1) // 2))


@torch.library.custom_op("diamondhill::wave64_swiglu", mutates_args=(), device_types="cuda")
def wave64_swiglu(packed: torch.Tensor) -> torch.Tensor:
    output = output_tensor(packed)
    width = output.size(-1)
    count = output.numel()
    swiglu_forward[(triton.cdiv(count, 2048),)](packed, output, count, width, 2048, num_warps=8)
    return output


wave64_swiglu.register_fake(output_tensor)


@torch.library.custom_op("diamondhill::wave64_swiglu_backward", mutates_args=(), device_types="cuda")
def backward(packed: torch.Tensor, upstream: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(packed)
    width = upstream.size(-1)
    count = upstream.numel()
    swiglu_backward[(triton.cdiv(count, 2048),)](
        packed, upstream.contiguous(), output, count, width, 2048, num_warps=8,
    )
    return output


backward.register_fake(lambda packed, upstream: torch.empty_like(packed))


def setup_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def gradient(ctx, grad):
    return backward(ctx.saved_tensors[0], grad)


wave64_swiglu.register_autograd(gradient, setup_context=setup_context)


def activate(packed):
    if (packed.is_cuda and packed.dtype == torch.bfloat16 and packed.size(-1) == 4096
            and packed.numel() > 0 and packed.is_contiguous()):
        return wave64_swiglu(packed)
    return packed_swiglu(packed)

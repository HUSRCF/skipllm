"""Qwen RMSNorm pointwise fusion with the original PyTorch reductions."""

import torch
import triton
import triton.language as tl


@triton.jit
def _products(x, scale, inverse, upstream, output, var_terms, weight_terms,
              count: tl.constexpr, width: tl.constexpr, block: tl.constexpr, backward: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    col = offset % width
    row = offset // width
    value = tl.load(x + offset, valid, other=0).to(tl.float32)
    factor = tl.load(scale + col)
    inv = tl.load(inverse + row, valid, other=0)
    normalized = value * inv
    if backward:
        dy = tl.load(upstream + offset, valid, other=0).to(tl.float32)
        d_norm = dy * factor
        tl.store(output + offset, d_norm * inv, valid)
        tl.store(var_terms + offset, d_norm * value, valid)
        tl.store(weight_terms + offset, dy * normalized, valid)
    else:
        tl.store(output + offset, normalized * factor, valid)


@triton.jit
def _add_stat_grad(x, coefficient, out, destination, count: tl.constexpr, width: tl.constexpr,
                  block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    value = tl.load(x + offset, valid, other=0).to(tl.float32)
    delta = tl.load(coefficient + offset // width, valid, other=0)
    direct = tl.load(out + offset, valid, other=0)
    tl.store(destination + offset, direct + delta * value, valid)


def launch_products(x, scale, inv, block, waves, *, dtype, grad=None):
    count, width = x.numel(), x.size(-1)
    output = torch.empty_like(x, dtype=dtype)
    var_terms = torch.empty_like(x, dtype=torch.float32) if grad is not None else None
    weight_terms = torch.empty_like(x, dtype=torch.float32) if grad is not None else None
    _products[(triton.cdiv(count, block),)](
        x, scale, inv, grad, output, var_terms, weight_terms,
        count, width, block, grad is not None, num_warps=waves, enable_fp_fusion=False,
    )
    return output, var_terms, weight_terms


def reductions(var_terms, weight_terms):
    return var_terms.sum(-1, keepdim=True), weight_terms.sum(tuple(range(weight_terms.ndim - 1)))


class ProductsRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, inverse, scale, dtype, block, waves):
        output, _, _ = launch_products(x, scale, inverse, block, waves, dtype=dtype)
        ctx.save_for_backward(x, inverse, scale)
        ctx.block, ctx.waves = block, waves
        return output

    @staticmethod
    def backward(ctx, upstream):
        x, inverse, scale = ctx.saved_tensors
        direct, var, weight = launch_products(x, scale, inverse,
                                              ctx.block, ctx.waves, dtype=x.dtype, grad=upstream.contiguous())
        inv_grad, scale_grad = reductions(var, weight)
        return direct, inv_grad, scale_grad, None, None, None


class FullRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, block, waves):
        inverse = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        scale = 1.0 + weight.float()
        output, _, _ = launch_products(x, scale, inverse, block, waves, dtype=x.dtype)
        ctx.save_for_backward(x, inverse, scale)
        ctx.block, ctx.waves = block, waves
        ctx.weight_dtype = weight.dtype
        return output

    @staticmethod
    def backward(ctx, upstream):
        x, inverse, scale = ctx.saved_tensors
        direct, var, weight_terms = launch_products(x, scale, inverse, ctx.block, ctx.waves,
                                                   dtype=torch.float32, grad=upstream.contiguous())
        inv_grad, weight_gradient = reductions(var, weight_terms)
        # Match autograd's rsqrt, mean and square pullbacks in FP32.
        coefficient = (-0.5 * inv_grad * inverse.pow(3) / x.size(-1)) * 2.0
        output = torch.empty_like(x)
        _add_stat_grad[(triton.cdiv(x.numel(), ctx.block),)](
            x, coefficient, direct, output, x.numel(), x.size(-1), ctx.block,
            num_warps=ctx.waves, enable_fp_fusion=False,
        )
        return output, weight_gradient.to(ctx.weight_dtype), None, None, None


def stock_rms(x, weight, eps):
    normalized = x.float()
    normalized = normalized * torch.rsqrt(normalized.pow(2).mean(-1, keepdim=True) + eps)
    return (normalized * (1.0 + weight.float())).type_as(x)


def fused_rms(x, weight, eps, config):
    mode, block, waves = config
    if mode == "full":
        return FullRMS.apply(x, weight, eps, block, waves)
    x_fp = x.float()
    inverse = torch.rsqrt(x_fp.pow(2).mean(-1, keepdim=True) + eps)
    scale = 1.0 + weight.float()
    return ProductsRMS.apply(x_fp, inverse, scale, x.dtype, block, waves)

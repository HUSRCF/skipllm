"""Fused FP32 residual and BF16 RMSNorm for the narrow gfx90a benchmark."""

import torch
import triton
from triton import language as tl


DEFAULT_TILE = (8, 2, 16, True)


@triton.jit(do_not_specialize=["m"])
def residual_rms_forward(xs, ds, ws, zs, ys, rs, m, n: tl.constexpr,
                         rows: tl.constexpr, cols: tl.constexpr, add_residual: tl.constexpr):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    col = tl.arange(0, cols)
    addr = row[:, None] * n + col[None, :]
    mask = (row[:, None] < m) & (col[None, :] < n)
    x = tl.load(xs + addr, mask, 0).to(tl.float32)
    if add_residual:
        x += tl.load(ds + addr, mask, 0).to(tl.float32)
        tl.store(zs + addr, x, mask)
    weight = tl.load(ws + col, col < n, 0)
    inverse = tl.rsqrt(tl.sum(x * x, 1) / n + 1e-5)
    tl.store(rs + row, inverse, row < m)
    tl.store(ys + addr, x * inverse[:, None] * weight[None, :], mask)


@triton.jit(do_not_specialize=["m"])
def residual_rms_backward(zs, ws, rs, gys, gzs, gxs, gds, parts, m, n: tl.constexpr,
                          rows: tl.constexpr, cols: tl.constexpr, add_residual: tl.constexpr,
                          has_residual_grad: tl.constexpr):
    tile = tl.program_id(0)
    row = tile * rows + tl.arange(0, rows)
    col = tl.arange(0, cols)
    addr = row[:, None] * n + col[None, :]
    mask = (row[:, None] < m) & (col[None, :] < n)
    z = tl.load(zs + addr, mask, 0)
    weight = tl.load(ws + col, col < n, 0)
    inverse = tl.load(rs + row, row < m, 0)
    grad_y = tl.load(gys + addr, mask, 0).to(tl.float32)
    normalized = z * inverse[:, None]
    weighted = grad_y * weight[None, :]
    inner = tl.sum(normalized * weighted, 1) / n
    grad = (weighted - normalized * inner[:, None]) * inverse[:, None]
    if has_residual_grad:
        grad += tl.load(gzs + addr, mask, 0)
    tl.store(gxs + addr, grad, mask)
    if add_residual:
        tl.store(gds + addr, grad, mask)
    tl.store(parts + tile * n + col, tl.sum(grad_y * normalized, 0), col < n)


@triton.jit(do_not_specialize=["m"])
def reduce_weight(parts, ws, m, n: tl.constexpr, rows: tl.constexpr, cols: tl.constexpr):
    row = tl.arange(0, rows)
    col = tl.program_id(0) * cols + tl.arange(0, cols)
    partial = tl.full((rows, cols), 0, tl.float32)
    for start in range(0, m, rows):
        index = start + row
        partial += tl.load(parts + index[:, None] * n + col[None, :],
                           (index[:, None] < m) & (col[None, :] < n), 0)
    tl.store(ws + col, tl.sum(partial, 0), col < n)


class ResidualRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, weight, tile):
        n = x.size(-1)
        m = x.numel() // n
        rows, warps, reduce_cols, use_fma = tile
        tiles = triton.cdiv(m, rows)
        updated = x if delta is None else torch.empty_like(x)
        normalized = torch.empty_like(x, dtype=torch.bfloat16)
        inverse = torch.empty(m, device=x.device, dtype=torch.float32)
        residual_rms_forward[(tiles,)](x, x if delta is None else delta, weight, updated, normalized,
                                       inverse, m, n, rows, triton.next_power_of_2(n), delta is not None,
                                       num_warps=warps, enable_fp_fusion=use_fma)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(updated, weight, inverse)
        ctx.delta_dtype = delta.dtype if delta is not None else None
        ctx.geometry = m, n, rows, tiles, warps, reduce_cols, use_fma
        return updated, normalized

    @staticmethod
    def backward(ctx, grad_z, grad_y):
        z, weight, inverse = ctx.saved_tensors
        m, n, rows, tiles, warps, reduce_cols, use_fma = ctx.geometry
        if grad_y is None:
            return grad_z, grad_z.to(ctx.delta_dtype) if ctx.delta_dtype else None, None, None
        grad_y = grad_y.contiguous()
        grad_x = torch.empty_like(z)
        grad_delta = torch.empty_like(z, dtype=ctx.delta_dtype) if ctx.delta_dtype else None
        partials = torch.empty((tiles, n), device=z.device, dtype=torch.float32)
        residual_rms_backward[(tiles,)](z, weight, inverse, grad_y, z if grad_z is None else grad_z.contiguous(),
                                        grad_x, grad_x if grad_delta is None else grad_delta, partials,
                                        m, n, rows, triton.next_power_of_2(n), grad_delta is not None, grad_z is not None,
                                        num_warps=warps, enable_fp_fusion=use_fma)
        grad_weight = torch.empty_like(weight)
        reduce_weight[(triton.cdiv(n, reduce_cols),)](partials, grad_weight, tiles, n,
                                                      256, reduce_cols, num_warps=4)
        return grad_x, grad_delta, grad_weight, None


def attach(model, tile=DEFAULT_TILE):
    """Use the specialized path on the contiguous FP32 residual stream."""
    fallback_rms, fallback_residual = model.rms, model.residual_rms

    def can_use_rms(x, weight):
        return x.dtype == torch.float32 and bool(x.numel()) and x.is_contiguous() and weight.is_contiguous()

    def rms(x, weight):
        if can_use_rms(x, weight):
            return ResidualRMS.apply(x, None, weight, tile)[1]
        return fallback_rms(x, weight)

    def residual(x, delta, weight):
        if can_use_rms(x, weight) and delta.is_contiguous():
            return ResidualRMS.apply(x, delta, weight, tile)
        return fallback_residual(x, delta, weight)

    model.rms = rms
    model.residual_rms = residual

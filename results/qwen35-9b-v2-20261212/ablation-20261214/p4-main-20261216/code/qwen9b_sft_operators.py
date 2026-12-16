"""BF16 decoder and vocabulary kernels for Qwen3.5-9B SFT on gfx90a."""

import torch
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra import libdevice

from native_reader_qwen35_pilot import grouped_log_probs
from qwen_replay_vocab import VOCABULARY, WIDTH


@triton.jit
def _rms_products(x, scale, inverse, upstream, output, var_terms, weight_terms,
                  count, width: tl.constexpr, block: tl.constexpr, backward: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    value = tl.load(x + offset, valid, other=0).to(tl.float32)
    factor = tl.load(scale + offset % width)
    inv = tl.load(inverse + offset // width, valid, other=0)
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
def _rms_add_stat_gradient(x, coefficient, direct, destination, count,
                           width: tl.constexpr, block: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < count
    value = tl.load(x + offset, valid, other=0).to(tl.float32)
    delta = tl.load(coefficient + offset // width, valid, other=0)
    direct_gradient = tl.load(direct + offset, valid, other=0)
    tl.store(destination + offset, direct_gradient + delta * value, valid)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        block, waves = (512, 4) if x.size(1) >= 2048 else (2048, 8)
        inverse = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
        scale = 1.0 + weight.float()
        output = torch.empty_like(x)
        _rms_products[(triton.cdiv(x.numel(), block),)](
            x, scale, inverse, None, output, None, None, x.numel(), WIDTH, block, False,
            num_warps=waves, enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, inverse, scale)
        ctx.block, ctx.waves = block, waves
        ctx.weight_dtype = weight.dtype
        return output

    @staticmethod
    def backward(ctx, upstream):
        x, inverse, scale = ctx.saved_tensors
        direct = torch.empty_like(x, dtype=torch.float32)
        var_terms, weight_terms = torch.empty_like(direct), torch.empty_like(direct)
        grid = (triton.cdiv(x.numel(), ctx.block),)
        _rms_products[grid](
            x, scale, inverse, upstream.contiguous(), direct, var_terms, weight_terms,
            x.numel(), WIDTH, ctx.block, True, num_warps=ctx.waves, enable_fp_fusion=False,
        )
        inv_grad = var_terms.sum(-1, keepdim=True)
        weight_gradient = weight_terms.sum((0, 1))
        # Preserve the FP32 rounding order of the rsqrt, mean and square pullbacks.
        coefficient = (-0.5 * inv_grad * inverse.pow(3) / WIDTH) * 2.0
        output = torch.empty_like(x)
        _rms_add_stat_gradient[grid](
            x, coefficient, direct, output, x.numel(), WIDTH, ctx.block,
            num_warps=ctx.waves, enable_fp_fusion=False,
        )
        return output, weight_gradient.to(ctx.weight_dtype), None


@triton.jit
def _swiglu(gate, up, incoming, first, second, elements, block: tl.constexpr,
            backward: tl.constexpr):
    offset = tl.program_id(0) * block + tl.arange(0, block)
    valid = offset < elements
    g = tl.load(gate + offset, valid, other=0).to(tl.float32)
    u = tl.load(up + offset, valid, other=0).to(tl.float32)
    denom = 1.0 + libdevice.exp(-g)
    rounded_silu = (g / denom).to(tl.bfloat16).to(tl.float32)
    if backward:
        sigmoid = 1.0 / denom
        factor = tl.fma(g, 1.0 - sigmoid, 1.0)
        dy = tl.load(incoming + offset, valid, other=0).to(tl.float32)
        d_silu = (dy * u).to(tl.bfloat16).to(tl.float32)
        tl.store(first + offset, (d_silu * sigmoid) * factor, valid)
        tl.store(second + offset, dy * rounded_silu, valid)
    else:
        tl.store(first + offset, rounded_silu * u, valid)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        output = torch.empty_like(gate)
        _swiglu[(triton.cdiv(gate.numel(), 4096),)](
            gate, up, None, output, None, gate.numel(), 4096, False, num_warps=8, enable_fp_fusion=False,
        )
        ctx.save_for_backward(gate, up)
        return output

    @staticmethod
    def backward(ctx, incoming):
        gate, up = ctx.saved_tensors
        d_gate, d_up = torch.empty_like(gate), torch.empty_like(up)
        _swiglu[(triton.cdiv(gate.numel(), 4096),)](
            gate, up, incoming.contiguous(), d_gate, d_up, gate.numel(), 4096, True,
            num_warps=8, enable_fp_fusion=False,
        )
        return d_gate, d_up


def _use_fused_rms(module):
    original = module.forward

    def forward(hidden):
        if (module.training and hidden.ndim == 3 and ((hidden.size(0) == 1 and hidden.size(1) >= 128) or (hidden.size(0) == 4 and hidden.size(1) >= 256))
                and hidden.dtype == torch.bfloat16 and hidden.is_contiguous()):
            return _RMSNorm.apply(hidden, module.weight, module.eps)
        return original(hidden)

    module.forward = forward


def _use_fused_swiglu(module):
    original = module.forward

    def forward(hidden):
        if not module.training or hidden.size(-2) < 128:
            return original(hidden)
        gate, up = module.gate_proj(hidden), module.up_proj(hidden)
        if gate.dtype == up.dtype == torch.bfloat16 and gate.is_contiguous() and up.is_contiguous():
            return module.down_proj(_SwiGLU.apply(gate, up))
        return module.down_proj(module.act_fn(gate) * up)

    module.forward = forward


def install_decoder_kernels(model):
    norms, mlps = [], []
    for module in model.modules():
        if type(module).__name__ == "Qwen3_5RMSNorm" and module.weight.shape == (WIDTH,):
            norms.append(module)
        if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn")):
            mlps.append(module)
    if len(norms) != 2 * model.full_depth + 1:
        raise ValueError("Expected Qwen3.5-9B input, post-attention and final RMSNorm modules")
    if (model.config.hidden_act != "silu" or len(mlps) != model.full_depth
            or any(module.gate_proj.out_features != 12_288 for module in mlps)):
        raise ValueError("Expected Qwen3.5-9B SwiGLU modules")
    for module in norms:
        _use_fused_rms(module)
    for module in mlps:
        _use_fused_swiglu(module)


@triton.jit
def _hard_ce_gradient(logits, gold, maximum, log_sum, upstream, result, voc: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    ix = row * voc + col
    score = tl.load(logits + ix, col < voc, other=0).to(tl.float32)
    target = tl.load(gold + row).to(tl.int32)
    grad = tl.load(upstream + row)
    negative_upstream = tl.where(target == -100, 0.0, -grad)
    logp = (score - tl.load(maximum + row)) - tl.load(log_sum + row)
    incoming = tl.where(col == target, negative_upstream, 0.0)
    probability = libdevice.exp(logp)
    output = incoming - probability * negative_upstream
    output = tl.where(output == 0, 0.0, output)
    # ATen rounds the two opposing gold terms once.
    gold_output = tl.fma(-probability, negative_upstream, negative_upstream)
    tl.store(result + ix, tl.where(col == target, gold_output, output), col < voc)


class CompactHardCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, gold, targets):
        scores = logits.float()
        logp = F.log_softmax(scores, dim=-1)
        result = F.nll_loss(logp, gold, reduction="none")
        if targets:
            top_values, top_ids = scores.topk(64, sorted=False)
            maximum, top_index = top_values.max(dim=-1, keepdim=True)
            indices = top_ids.gather(-1, top_index)
            teacher_logp, _ = grouped_log_probs(scores, top_ids)
            ctx.mark_non_differentiable(top_ids, teacher_logp)
        else:
            maximum, indices = logits.max(dim=-1, keepdim=True)
        log_sum = -logp.gather(-1, indices).flatten()
        ctx.save_for_backward(logits, gold, maximum.float().flatten(), log_sum)
        return (result, top_ids, teacher_logp) if targets else result

    @staticmethod
    def backward(ctx, upstream, *_):
        logits, gold, maximum, log_sum = ctx.saved_tensors
        output = torch.empty_like(logits)
        _hard_ce_gradient[(logits.size(0), triton.cdiv(VOCABULARY, 2048))](
            logits, gold.contiguous(), maximum, log_sum, upstream.contiguous(), output,
            VOCABULARY, 2048, num_warps=4, enable_fp_fusion=False,
        )
        return output, None, None


@triton.jit
def _grouped_dense_gradient(logits, norm, coeff, output, vocab: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    index = row * vocab + col
    raw = tl.load(logits + index, col < vocab, other=0).to(tl.float32)
    total, scale = tl.load(norm + row), tl.load(coeff + row)
    tl.store(output + index, libdevice.exp(raw - total) * scale, col < vocab)


@triton.jit
def _grouped_sparse_correction(logits, norm, coeff, positions, corrections, gold, ce, output,
                               vocab: tl.constexpr):
    row = tl.program_id(0)
    index = row * 64 + tl.arange(0, 64)
    position = tl.load(positions + index).to(tl.int32)
    gold_position = tl.load(gold + row).to(tl.int32)
    correction = tl.load(corrections + index)
    grad_ce = tl.load(ce + row)
    total, scale = tl.load(norm + row), tl.load(coeff + row)
    row_offset = row * vocab
    offset = row_offset + position
    raw = tl.load(logits + offset).to(tl.float32)
    grad = libdevice.exp(raw - total) * scale
    gold_grad = tl.where(position == gold_position, -grad_ce, 0)
    tl.store(output + offset, grad + (correction + gold_grad))
    if tl.sum((position == gold_position).to(tl.int32)) == 0:
        target = row_offset + gold_position
        target_value = tl.load(logits + target).to(tl.float32)
        tl.store(output + target, libdevice.exp(target_value - total) * scale - grad_ce)


class CompactGroupedKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, indices, target, gold):
        scores = logits.float()
        logp, norm = grouped_log_probs(scores, indices)
        ce = norm - scores.gather(1, gold[:, None]).squeeze(1)
        kl = (target.exp() * (target - logp)).sum(-1)
        ctx.save_for_backward(logits, indices, gold, norm, logp, target, kl >= 0)
        return ce, kl.clamp_min(0)

    @staticmethod
    def backward(ctx, grad_ce, grad_kl):
        logits, indices, gold, norm, logp, target, unclamped = ctx.saved_tensors
        active_kl = torch.where(unclamped, grad_kl, 0)
        groups = -(active_kl[:, None] * target.exp())
        top = logp[:, :-1].exp()
        mass = top.sum(-1)
        tail_grad = -groups[:, -1] / (1 - mass.clamp(max=1 - 1e-7))
        tail_grad = torch.where(mass <= 1 - 1e-7, tail_grad, 0)
        corrections = (groups[:, :-1] + tail_grad[:, None] * top).contiguous()
        coefficient = grad_ce - corrections.sum(-1)
        output = torch.empty_like(logits)
        rows = logits.size(0)
        _grouped_dense_gradient[(rows, triton.cdiv(VOCABULARY, 2048))](
            logits, norm, coefficient, output, VOCABULARY, 2048, num_warps=4, enable_fp_fusion=False,
        )
        _grouped_sparse_correction[(rows,)](
            logits, norm, coefficient, indices, corrections, gold, grad_ce.contiguous(), output,
            VOCABULARY, num_warps=1, enable_fp_fusion=False,
        )
        return output, None, None, None

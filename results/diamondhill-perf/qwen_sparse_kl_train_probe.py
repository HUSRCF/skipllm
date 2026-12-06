"""Run the real Qwen pilot benchmark with direct grouped-KL gradient writes."""

import torch
from torch.nn import functional as F

import native_reader_qwen35_pilot as pilot
from qwen_sparse_kl_backward_probe import (
    packed_backward, prepare_gradient, prepare_reverse_from_forward, reverse_terms_with_stats, terms, write_gradient,
)


prepare = torch.compile(prepare_gradient, fullgraph=True, dynamic=False)


def prepare_in_torch_order(logp, target, grad_kl, grad_ce, reverse):
    return prepare_gradient(logp, target, grad_kl, grad_ce, reverse, torch_order=True)


@torch.library.custom_op("diamondhill_probe::grouped_kl_backward", mutates_args=(), device_types="cuda")
def grouped_backward(
    logits: torch.Tensor, indices: torch.Tensor, gold: torch.Tensor, norm: torch.Tensor,
    logp: torch.Tensor, target: torch.Tensor, ce: torch.Tensor, kl: torch.Tensor, reverse: bool,
    torch_order: bool = False,
) -> torch.Tensor:
    output = torch.empty_like(logits, memory_format=torch.contiguous_format)
    if torch_order:
        coefficient, corrections = prepare_in_torch_order(logp, target, kl, ce, reverse)
        return write_gradient(logits, indices, gold, norm, coefficient, corrections, ce.contiguous(), 2048, output,
                              dense_last=True)
    return packed_backward(logits, indices, gold, norm, logp, target, ce.contiguous(), kl.contiguous(),
                           reverse, prepare, 2048, output)


@grouped_backward.register_fake
def _fake_backward(logits, indices, gold, norm, logp, target, ce, kl, reverse, torch_order=False):
    return torch.empty_like(logits, memory_format=torch.contiguous_format)


class GroupedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, indices, target, gold, reverse):
        ce, kl, norm, logp = terms(logits, indices, target, gold, reverse)
        ctx.save_for_backward(logits, indices, gold, norm, logp, target)
        ctx.reverse = reverse
        ctx.mark_non_differentiable(logp)
        return ce, kl, logp

    @staticmethod
    def backward(ctx, grad_ce, grad_kl, _):
        gradient = grouped_backward(*ctx.saved_tensors, grad_ce, grad_kl, ctx.reverse)
        return gradient, None, None, None, None


class OrderedGroupedLoss(GroupedLoss):
    @staticmethod
    def backward(ctx, grad_ce, grad_kl, _):
        gradient = grouped_backward(*ctx.saved_tensors, grad_ce, grad_kl, ctx.reverse, True)
        return gradient, None, None, None, None


@torch.library.custom_op("diamondhill_probe::saved_reverse_kl_backward", mutates_args=(), device_types="cuda")
def saved_reverse_backward(logits: torch.Tensor, ids: torch.Tensor, gold: torch.Tensor, norm: torch.Tensor,
                           logp: torch.Tensor, probability: torch.Tensor, mass: torch.Tensor, target: torch.Tensor,
                           grad_ce: torch.Tensor, grad_kl: torch.Tensor) -> torch.Tensor:
    grad_ce = grad_ce.contiguous()
    coeff, corrections = prepare_reverse_from_forward(logp, probability, mass, target, grad_ce, grad_kl.contiguous())
    output = torch.empty_like(logits, memory_format=torch.contiguous_format)
    return write_gradient(logits, ids, gold, norm, coeff, corrections, grad_ce, 2048, output,
                          dense_last=True, fp_fusion=True)


@saved_reverse_backward.register_fake
def _fake_saved_backward(logits, ids, gold, norm, logp, probability, mass, target, grad_ce, grad_kl):
    return torch.empty_like(logits, memory_format=torch.contiguous_format)


class SavedReverseGroupedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, indices, target, gold):
        ce, kl, norm, logp, probability, mass = reverse_terms_with_stats(logits, indices, target, gold)
        ctx.save_for_backward(logits, indices, gold, norm, logp, probability, mass, target)
        ctx.mark_non_differentiable(logp)
        return ce, kl, logp

    @staticmethod
    def backward(ctx, grad_ce, grad_kl, _):
        grad = saved_reverse_backward(*ctx.saved_tensors, grad_ce, grad_kl)
        return grad, None, None, None


def sparse_student_terms(hidden, weight, ids, teacher_logp, gold, reverse_kl, teacher_forward=False):
    if hidden.shape[0] not in (4096, 8192, 12288, 16384) or weight.shape[0] != 248320 or ids.shape[1] != 64:
        return pilot.student_terms(hidden, weight, ids, teacher_logp, gold, reverse_kl, teacher_forward)
    logits = F.linear(hidden, weight)
    ce, kl, logp = GroupedLoss.apply(logits, ids.contiguous(), teacher_logp.contiguous(), gold.contiguous(), reverse_kl)
    if teacher_forward:
        expected = (teacher_logp.exp() * (teacher_logp - logp)).sum(-1)
        return ce, kl, expected
    return ce, kl


class ClampedGroupedLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, indices, target, gold):
        ce, kl, norm, logp = terms(logits, indices, target, gold, False)
        ctx.save_for_backward(logits, indices, gold, norm, logp, target, kl >= 0)
        return ce, kl.clamp_min(0)

    @staticmethod
    def backward(ctx, grad_ce, grad_kl):
        logits, indices, gold, norm, logp, target, unclamped = ctx.saved_tensors
        active_kl = torch.where(unclamped, grad_kl, 0)
        coefficient, corrections = prepare_gradient(logp, target, active_kl, grad_ce, False)
        gradient = torch.empty_like(logits, memory_format=torch.contiguous_format)
        write_gradient(logits, indices, gold, norm, coefficient, corrections, grad_ce.contiguous(), 2048, gradient,
                       dense_last=True)
        return gradient, None, None, None


def sparse_short_terms(hidden, weight, indices, target, gold):
    logits = F.linear(hidden, weight)
    if not logits.is_cuda or logits.dtype != torch.bfloat16 or logits.size(1) != 248320 or indices.size(1) != 64:
        from qwen_math_cot_sft import short_kl_from_logits

        return short_kl_from_logits(logits.float(), indices, target, gold)
    return ClampedGroupedLoss.apply(logits, indices.contiguous(), target, gold.contiguous())


if __name__ == "__main__":
    import native_reader_qwen35_pilot_speed as speed

    speed.main(student_loss=sparse_student_terms)

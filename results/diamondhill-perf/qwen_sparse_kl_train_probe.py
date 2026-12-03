"""Run the real Qwen pilot benchmark with direct grouped-KL gradient writes."""

import torch
from torch.nn import functional as F

import native_reader_qwen35_pilot as pilot
from qwen_sparse_kl_backward_probe import packed_backward, prepare_gradient, terms


prepare = torch.compile(prepare_gradient, fullgraph=True, dynamic=False)


@torch.library.custom_op("diamondhill_probe::grouped_kl_backward", mutates_args=(), device_types="cuda")
def grouped_backward(
    logits: torch.Tensor, indices: torch.Tensor, gold: torch.Tensor, norm: torch.Tensor,
    logp: torch.Tensor, target: torch.Tensor, ce: torch.Tensor, kl: torch.Tensor, reverse: bool
) -> torch.Tensor:
    output = torch.empty_like(logits, memory_format=torch.contiguous_format)
    return packed_backward(logits, indices, gold, norm, logp, target, ce.contiguous(), kl.contiguous(),
                           reverse, prepare, 2048, output)


@grouped_backward.register_fake
def _fake_backward(logits, indices, gold, norm, logp, target, ce, kl, reverse):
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


def sparse_student_terms(hidden, weight, ids, teacher_logp, gold, reverse_kl, teacher_forward=False):
    if hidden.shape[0] not in (4096, 8192, 12288, 16384) or weight.shape[0] != 248320 or ids.shape[1] != 64:
        return pilot.student_terms(hidden, weight, ids, teacher_logp, gold, reverse_kl, teacher_forward)
    logits = F.linear(hidden, weight)
    ce, kl, logp = GroupedLoss.apply(logits, ids, teacher_logp, gold, reverse_kl)
    if teacher_forward:
        expected = (teacher_logp.exp() * (teacher_logp - logp)).sum(-1)
        return ce, kl, expected
    return ce, kl


if __name__ == "__main__":
    import native_reader_qwen35_pilot_speed as speed

    speed.main(student_loss=sparse_student_terms)

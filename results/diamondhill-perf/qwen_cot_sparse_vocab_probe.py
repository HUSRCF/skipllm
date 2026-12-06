"""Replay the grouped KL gradient writer on ragged cached CoT vocabulary chunks."""

import torch
from torch.nn import functional as F

import native_reader_qwen35_pilot as pilot
import qwen_sparse_kl_train_probe as sparse


class MaskedGoldScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels):
        ctx.save_for_backward(labels)
        ctx.vocab = logits.size(-1)
        return logits.gather(1, labels[:, None]).squeeze(1)

    @staticmethod
    def backward(ctx, gradient):
        labels, = ctx.saved_tensors
        positions = torch.arange(ctx.vocab, device=labels.device)
        return torch.where(positions[None, :] == labels[:, None], gradient[:, None], 0.0), None


def cached_masked_gold_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward=False):
    logits = F.linear(hidden, weight).float()
    grouped, total = pilot.grouped_log_probs(logits, ids)
    ce = total - MaskedGoldScore.apply(logits, gold)
    source, target = (grouped, logp) if reverse_kl else (logp, grouped)
    kl = (source.exp() * (source - target)).sum(-1)
    if teacher_forward:
        expected = (logp.exp() * (logp - grouped.detach())).sum(-1)
        return ce, kl, expected
    return ce, kl


def cached_sparse_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward=False, *,
                        loss=sparse.GroupedLoss):
    logits = F.linear(hidden, weight)
    ce, kl, student_logp = loss.apply(logits, ids.contiguous(), logp.contiguous(), gold.contiguous(), reverse_kl)
    if teacher_forward:
        expected = (logp.exp() * (logp - student_logp)).sum(-1)
        return ce, kl, expected
    return ce, kl


def cached_ordered_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward=False):
    return cached_sparse_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward,
                               loss=sparse.OrderedGroupedLoss)


def cached_saved_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward=False):
    if not reverse_kl or not hidden.is_cuda or ids.size(1) != 64:
        return pilot.student_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward)
    logits = F.linear(hidden, weight)
    ce, kl, student_logp = sparse.SavedReverseGroupedLoss.apply(
        logits, ids.contiguous(), logp.contiguous(), gold.contiguous())
    if teacher_forward:
        expected = (logp.exp() * (logp - student_logp)).sum(-1)
        return ce, kl, expected
    return ce, kl


def main():
    sparse.prepare = torch.compile(sparse.prepare_gradient, fullgraph=True, dynamic=True)
    pilot.main(cached_vocab_terms=cached_sparse_terms)


if __name__ == "__main__":
    main()

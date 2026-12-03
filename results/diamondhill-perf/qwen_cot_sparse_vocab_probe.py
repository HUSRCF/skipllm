"""Replay the grouped KL gradient writer on ragged cached CoT vocabulary chunks."""

import torch
from torch.nn import functional as F

import native_reader_qwen35_pilot as pilot
import qwen_sparse_kl_train_probe as sparse


def cached_sparse_terms(hidden, weight, ids, logp, gold, reverse_kl, teacher_forward=False):
    logits = F.linear(hidden, weight)
    ce, kl, student_logp = sparse.GroupedLoss.apply(logits, ids, logp, gold, reverse_kl)
    if teacher_forward:
        expected = (logp.exp() * (logp - student_logp)).sum(-1)
        return ce, kl, expected
    return ce, kl


def main():
    sparse.prepare = torch.compile(sparse.prepare_gradient, fullgraph=True, dynamic=True)
    pilot.main(cached_vocab_terms=cached_sparse_terms)


if __name__ == "__main__":
    main()

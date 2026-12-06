"""Replay the exact packed vocabulary head with fewer full-tensor passes."""

from contextlib import contextmanager
import json
from unittest.mock import patch

import torch

import native_reader_web_train as trainer
from native_reader_web_vocab import PackedVocabularyCE, StreamedDualCE


class StagedVocabulary(PackedVocabularyCE):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = None
        self.owner = None
        self.slab = None
        self.refresh_requested = True
        self.refreshes = 0
        self.casts = 0
        self.slabs = 0

    def cast_weight(self, weight):
        if self.owner is not weight:
            self.owner = weight
            self.weight = torch.empty_like(weight, dtype=torch.bfloat16)
            self.refresh_requested = True
        if self.refresh_requested:
            self.weight.copy_(weight.detach())
            self.refresh_requested = False
            self.refreshes += 1
        self.casts += 1
        return self.weight

    def allocate_logits(self, hidden, rows):
        if self.slab is None or self.slab.device != hidden.device or self.slab.size(0) < rows:
            self.slab = super().allocate_logits(hidden, rows)
            self.slabs += 1
        return self.slab[:rows]


@contextmanager
def staged_head():
    heads = []

    class AuditedHead(StagedVocabulary):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            heads.append(self)

    class StagingAdamW(torch.optim.AdamW):
        def zero_grad(self, *args, **kwargs):
            for head in heads:
                head.refresh_requested = True
            return super().zero_grad(*args, **kwargs)

        def step(self, closure=None):
            if len(heads) != 1 or heads[0].refresh_requested:
                raise RuntimeError("The vocabulary cache was not refreshed before the optimizer step")
            return super().step(closure)

    with (patch.object(trainer, "PackedVocabularyCE", AuditedHead),
          patch.object(torch.optim, "AdamW", StagingAdamW)):
        yield
    if len(heads) != 1 or not heads[0].casts:
        raise RuntimeError("The vocabulary staging probe was not exercised")
    head = heads[0]
    print(json.dumps(dict(vocab_stage_refreshes=head.refreshes, vocab_stage_uses=head.casts,
                          vocab_logits_allocations=head.slabs)), flush=True)


@contextmanager
def unit_scale_head():
    calls = 0

    class CheckedUnitScaleCE(StreamedDualCE):
        @staticmethod
        def backward(ctx, upstream, _deep_nll, _short_nll):
            nonlocal calls
            if upstream is None:
                return (None,) * 8
            deep, short, weight, scale = ctx.saved_tensors
            # The benchmark multiplies loss by the same microbatch fraction
            # used while precomputing these gradients. Check it on device.
            torch._assert_async(upstream.eq(scale), "Vocabulary loss-gradient scale changed")
            calls += 1
            return deep, short, weight, None, None, None, None, None

    with patch.object(trainer, "StreamedDualCE", CheckedUnitScaleCE):
        yield
    if not calls:
        raise RuntimeError("The unit-scale vocabulary probe was not exercised")
    print(json.dumps(dict(vocab_unit_scale_checks=calls)), flush=True)

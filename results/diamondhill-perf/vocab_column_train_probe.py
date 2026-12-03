"""Benchmark one BF16 column-major vocabulary projection per existing token chunk."""

import json
import os
import sys
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_web_train as trainer
from native_reader_web_vocab import PackedVocabularyCE


class ColumnVocabularyCE(PackedVocabularyCE):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owner = None
        self.column = None
        self.active_column = None
        self.refresh_requested = True
        self.refreshes = 0
        self.dispatched = 0

    def advance(self, hidden, weight, labels, chunk, scale, weight_gradient):
        if (not hidden.is_cuda or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16 or weight.shape != (self.vocab, 768)
                or chunk != 16384 or hidden.size(0) % 16384 or self.forward_chunk not in (None, 16384)
                or not labels.is_contiguous() or labels.dtype != torch.int64):
            return super().advance(hidden, weight, labels, chunk, scale, weight_gradient)

        if self.owner is not weight:
            self.owner = weight
            self.refresh_requested = True
            self.column = torch.empty_strided(weight.shape, (1, self.stride),
                                              dtype=torch.bfloat16, device=weight.device)
        if self.refresh_requested:
            self.column.copy_(weight)
            self.refresh_requested = False
            self.refreshes += 1
        self.active_column = self.column
        try:
            return super().advance(hidden, weight, labels, chunk, scale, weight_gradient)
        finally:
            self.active_column = None

    def project(self, hidden, weight, logits):
        if self.active_column is not None:
            self.dispatched += 1
            weight = self.active_column
        super().project(hidden, weight, logits)


def main():
    if not torch.version.hip or os.environ.get("WORLD_SIZE") != "1" or "--benchmark" not in sys.argv:
        raise ValueError("The column-major vocabulary benchmark requires one ROCm rank")
    instances = []

    class AuditedVocabulary(ColumnVocabularyCE):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            instances.append(self)

    class RefreshingAdamW(torch.optim.AdamW):
        def zero_grad(self, *args, **kwargs):
            for ce in instances:
                ce.refresh_requested = True
            return super().zero_grad(*args, **kwargs)

        def step(self, closure=None):
            if len(instances) != 1 or instances[0].refresh_requested:
                raise RuntimeError("The vocabulary weights were not refreshed for this update")
            return super().step(closure)

    with (patch.object(trainer, "PackedVocabularyCE", AuditedVocabulary),
          patch.object(torch.optim, "AdamW", RefreshingAdamW)):
        if "--probe-endpoint" in sys.argv:
            import packed_gqa_forward_train_probe

            packed_gqa_forward_train_probe.main()
        else:
            ddp_probe.main()
    if len(instances) != 1 or not instances[0].dispatched:
        raise RuntimeError("The column-major vocabulary path was not exercised")
    ce = instances[0]
    print(json.dumps({"column_vocab_projections": ce.dispatched, "column_vocab_refreshes": ce.refreshes}), flush=True)


if __name__ == "__main__":
    main()

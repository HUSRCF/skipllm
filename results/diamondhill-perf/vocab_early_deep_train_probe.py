"""Overlap one deep vocabulary slab with the short Reader forward."""

from contextlib import contextmanager
import json
from unittest.mock import patch

import torch

import native_reader_web_train as trainer
from native_reader_web_vocab import PackedVocabularyCE


class EarlyDeepVocabulary(PackedVocabularyCE):
    stream = None
    ready = None
    launched = joined = 0

    def slab_terms(self, source, cast_weight, labels, coefficient, logits):
        loss = torch.empty_like(labels, dtype=torch.float32)
        stats = logits.new_empty(2 * labels.numel(), dtype=torch.float32)
        self.project(source, cast_weight, logits)
        self.row_gradient(logits, labels, coefficient, loss, stats)
        return loss, logits @ cast_weight, logits.T @ source

    @torch.no_grad()
    def start(self, state, final_norm, weight, labels, chunk, fraction):
        if self.ready is not None:
            raise RuntimeError("The previous deep vocabulary slab was not joined")
        if (self.forward_chunk not in (None, chunk) or chunk != 16384 or labels.numel() % chunk
                or not labels.is_contiguous() or labels.dtype != torch.int64
                or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            raise ValueError("Use the packed BF16 vocabulary head with exact 16,384-row slabs")
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=state.device)
        main = torch.cuda.current_stream(state.device)
        self.stream.wait_stream(main)
        state.record_stream(self.stream)
        labels.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            # Run the original norm geometry. The differentiable norm still
            # runs at its usual position after both Readers.
            hidden = final_norm(state).flatten(0, 1)
            source = hidden[-chunk:].bfloat16()
            cast_weight = self.cast_weight(weight)
            coefficient = torch.as_tensor(fraction, device=state.device, dtype=torch.float32) / labels.numel()
            logits = self.allocate_logits(hidden, chunk)
            self.ready = self.slab_terms(source, cast_weight, labels[-chunk:], coefficient, logits)
        self.launched += 1

    def advance(self, hidden, weight, labels, chunk, scale, weight_gradient):
        if self.ready is None:
            raise RuntimeError("No deep slab was queued before the vocabulary head")
        main = torch.cuda.current_stream(hidden.device)
        if weight_gradient is None:
            # The unchanged short head begins after the short Reader. Wait
            # before starting its GEMMs to measure only the intended overlap.
            main.wait_stream(self.stream)
            return super().advance(hidden, weight, labels, chunk, scale, weight_gradient)

        loss, dx, dw = self.ready
        for tensor in self.ready:
            tensor.record_stream(main)
        self.ready = None
        nll = torch.empty_like(labels, dtype=torch.float32)
        hidden_gradient = torch.empty_like(hidden)
        nll[-chunk:].copy_(loss)
        hidden_gradient[-chunk:].copy_(dx)
        self.add_weight_gradient(weight_gradient, dw)

        source, cast_weight = hidden.bfloat16(), self.cast_weight(weight)
        logits = self.allocate_logits(hidden, chunk)
        coefficient = scale / labels.numel()
        for start in reversed(range(0, labels.numel() - chunk, chunk)):
            region = slice(start, start + chunk)
            loss, dx, dw = self.slab_terms(source[region], cast_weight, labels[region], coefficient, logits)
            nll[region].copy_(loss)
            hidden_gradient[region].copy_(dx)
            self.add_weight_gradient(weight_gradient, dw)
        self.joined += 1
        return nll, hidden_gradient, weight_gradient


@contextmanager
def early_deep_vocab_scope():
    forward = trainer.WebReader.streamed_forward
    apply_reader = trainer.WebReader.apply_reader
    active = None
    heads = []

    class AuditedHead(EarlyDeepVocabulary):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            heads.append(self)

    def streamed_forward(model, ids, labels, short_weight, deep_rate, gradient_scale):
        nonlocal active
        if active is not None or short_weight <= 0 or not isinstance(model.streamed_ce, EarlyDeepVocabulary):
            raise ValueError("The early vocabulary probe requires one streamed dual-path training call")
        active = model, labels.flatten(), gradient_scale
        try:
            return forward(model, ids, labels, short_weight, deep_rate, gradient_scale)
        finally:
            active = None

    def reader(model, x, bank, cos, sin, start, end, first_norm=None):
        result = apply_reader(model, x, bank, cos, sin, start, end, first_norm)
        if active is not None and model is active[0] and start == model.s.split and end == model.s.layers:
            _, labels, scale = active
            model.streamed_ce.start(result, model.final, model.embed.weight, labels, model.head_chunk, scale)
        return result

    with (patch.object(trainer, "PackedVocabularyCE", AuditedHead),
          patch.object(trainer.WebReader, "streamed_forward", streamed_forward),
          patch.object(trainer.WebReader, "apply_reader", reader)):
        yield
    if len(heads) != 1 or not heads[0].launched or heads[0].launched != heads[0].joined or heads[0].ready is not None:
        raise RuntimeError("The early deep vocabulary probe did not match one slab to every microbatch")
    print(json.dumps(dict(vocab_early_deep_slabs=heads[0].joined)), flush=True)

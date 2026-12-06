"""Run the last vocabulary weight GEMMs alongside the backbone pullback."""

from contextlib import contextmanager
import json
from unittest.mock import patch

import torch

import native_reader_web_train as trainer
from native_reader_web_vocab import PackedVocabularyCE


class DeferredVocabulary(PackedVocabularyCE):
    def __init__(self, *args, deferred_chunks, **kwargs):
        super().__init__(*args, **kwargs)
        self.deferred_chunks = deferred_chunks
        self.stream = None
        self.embedding = None
        self.hook = None
        self.pending = []
        self.destination = None
        self.factor = None
        self.calls = self.joins = 0

    def bind(self, weight):
        if self.pending or self.destination is not None:
            raise RuntimeError("The previous vocabulary weight gradient was not joined")
        if self.embedding is None:
            if not weight.is_leaf or not weight.requires_grad or weight.dtype != torch.float32:
                raise ValueError("The deferred head requires a tied FP32 embedding")
            self.embedding = weight
            self.stream = torch.cuda.Stream(device=weight.device)
            self.hook = weight.register_hook(self.join)
        elif self.embedding is not weight:
            raise ValueError("The tied weight changed during the vocabulary replay")

    def deep_loss(self, hidden, weight, labels, chunk, scale, accumulator):
        if (self.forward_chunk not in (None, chunk) or chunk != 16384 or labels.numel() % chunk
                or not labels.is_contiguous() or labels.dtype != torch.int64
                or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            raise ValueError("Use exact 16,384-row BF16 vocabulary slabs")
        source, cast_weight = hidden.bfloat16(), self.cast_weight(weight)
        nll = torch.empty_like(labels, dtype=torch.float32)
        hidden_gradient = torch.empty_like(hidden)
        coefficient = scale / labels.numel()
        slab = self.allocate_logits(hidden, chunk)
        for start in reversed(range(0, labels.numel(), chunk)):
            defer = start < self.deferred_chunks * chunk
            logits = self.allocate_logits(hidden, chunk) if defer and start else slab
            region = slice(start, start + chunk)
            source_chunk = source[region]
            stats = logits.new_empty(2 * chunk, dtype=torch.float32)
            self.project(source_chunk, cast_weight, logits)
            self.row_gradient(logits, labels[region], coefficient, nll[region], stats)
            hidden_gradient[region].copy_(logits @ cast_weight)
            if defer:
                self.pending.append((logits, source_chunk))
            else:
                self.add_weight_gradient(accumulator, logits.T @ source_chunk)
        self.destination = accumulator
        return nll, hidden_gradient

    def launch(self, factor):
        if not self.pending or self.destination is None or self.factor is not None:
            raise RuntimeError("Expected one pending vocabulary weight gradient")
        main = torch.cuda.current_stream(self.embedding.device)
        self.stream.wait_stream(main)
        self.destination.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            for logits, source in self.pending:
                logits.record_stream(self.stream)
                source.record_stream(self.stream)
                self.add_weight_gradient(self.destination, logits.T @ source)
        self.factor = factor
        self.calls += len(self.pending)
        self.pending.clear()

    def join(self, embedding_gradient):
        if self.destination is None or self.factor is None or self.pending:
            raise RuntimeError("The embedding gradient arrived before the head submitted its pullback")
        torch.cuda.current_stream(embedding_gradient.device).wait_stream(self.stream)
        gradient = self.destination * self.factor + embedding_gradient
        self.destination = self.factor = None
        self.joins += 1
        return gradient


class DeferredDualCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, deep, short, weight, labels, ce, chunk, fraction, short_weight):
        ce.bind(weight)
        scale = torch.as_tensor(fraction, device=deep.device, dtype=torch.float32)
        short_nll, short_gradient, accumulator = ce.advance(short, weight, labels, chunk, scale * short_weight, None)
        deep_nll, deep_gradient = ce.deep_loss(deep, weight, labels, chunk, scale, accumulator)
        ctx.save_for_backward(deep_gradient, short_gradient, scale)
        ctx.head = ce
        ctx.mark_non_differentiable(deep_nll, short_nll)
        ctx.set_materialize_grads(False)
        return deep_nll.mean() + short_weight * short_nll.mean(), deep_nll, short_nll

    @staticmethod
    def backward(ctx, upstream, _deep_nll, _short_nll):
        if upstream is None:
            raise RuntimeError("The deferred vocabulary probe requires a loss pullback")
        deep, short, scale = ctx.saved_tensors
        factor = upstream / scale
        ctx.head.launch(factor)
        return deep * factor, short * factor, None, None, None, None, None, None


@contextmanager
def deferred_vocab_scope(chunks):
    heads = []
    regular_dual_ce = trainer.StreamedDualCE

    class AuditedHead(DeferredVocabulary):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, deferred_chunks=chunks, **kwargs)
            heads.append(self)

    class DispatchDualCE:
        @staticmethod
        def apply(deep, short, weight, *rest):
            if torch.is_grad_enabled() and weight.requires_grad and (deep.requires_grad or short.requires_grad):
                return DeferredDualCE.apply(deep, short, weight, *rest)
            return regular_dual_ce.apply(deep, short, weight, *rest)

    try:
        with (patch.object(trainer, "PackedVocabularyCE", AuditedHead),
              patch.object(trainer, "StreamedDualCE", DispatchDualCE)):
            yield
    finally:
        for instance in heads:
            if instance.hook is not None:
                instance.hook.remove()
    if (len(heads) != 1 or heads[0].pending or heads[0].destination is not None
            or (heads[0].calls and not heads[0].joins)):
        raise RuntimeError("The vocabulary deferral did not complete")
    print(json.dumps(dict(vocab_deferred_weight_gemms=heads[0].calls,
                          vocab_deferred_weight_joins=heads[0].joins)), flush=True)

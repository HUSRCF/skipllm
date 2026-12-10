"""Ordered BF16 projection gradients for isolated SFT replay."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from torch.nn import functional as F

from ffn_deferred_weight_probe import WeightGradientQueue


@contextmanager
def deferred_projection_scope(model, selection, *, keep_final_down=False, copy_down_gradient=False):
    class SFTWeightQueue(WeightGradientQueue):
        def launch(self, slot, hidden, incoming, destination, first):
            with torch.cuda.stream(self.stream):
                destination.record_stream(self.stream)
                if first:
                    torch.mm(incoming.T, hidden, out=destination)
                else:
                    destination.add_(incoming.T @ hidden)
                self.completed[slot].record()

    linear = F.linear
    vocab = getattr(model, "output_weight", model.embed_weight) if selection in ("vocab", "all-and-vocab") else None
    if vocab is not None and not vocab.requires_grad:
        vocab = None
    tied_vocab = vocab is not None and vocab is model.embed_weight
    partials = {}
    previous_vocab_gradient = None

    class DeferredLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, hidden, weight):
            ctx.save_for_backward(hidden, weight)
            return linear(hidden, weight)

        @staticmethod
        def backward(ctx, incoming):
            hidden, weight = ctx.saved_tensors
            if not ctx.needs_input_grad[1]:
                return incoming.matmul(weight) if ctx.needs_input_grad[0] else None, None
            source = hidden.reshape(-1, hidden.shape[-1])
            gradient = incoming.reshape(-1, incoming.shape[-1])
            if copy_down_gradient and weight in down_weights:
                # The residual edge can reuse the same cotangent in place. A
                # stream reference alone protects lifetime, not the values read.
                gradient = gradient.clone()
            first = weight not in partials
            if first:
                partials[weight] = torch.empty_like(weight)
            result = queue.backward(source, weight, gradient, partials[weight], first)
            return result.view_as(hidden) if ctx.needs_input_grad[0] else None, None

    def prepare():
        nonlocal previous_vocab_gradient
        if vocab is not None:
            previous_vocab_gradient, vocab.grad = vocab.grad, None

    def finish(*, commit=True):
        nonlocal previous_vocab_gradient
        try:
            try:
                queue.finish()
                if commit and vocab is not None:
                    if vocab not in partials:
                        raise RuntimeError("The paired replay did not compute a deferred output-head gradient")
                    if tied_vocab and vocab.grad is None:
                        raise RuntimeError("The paired replay did not compute the tied input-embedding gradient")
                    if vocab.grad is not None:
                        partials[vocab].add_(vocab.grad)
            finally:
                if vocab is not None:
                    vocab.grad = previous_vocab_gradient
                    previous_vocab_gradient = None
            if commit:
                for weight, gradient in partials.items():
                    if weight.grad is None:
                        weight.grad = gradient
                    else:
                        weight.grad.add_(gradient)
        finally:
            partials.clear()

    queue = SFTWeightQueue(next(model.parameters()).device, 4, input_before_wait=True)
    proj_names = ("gate_proj", "up_proj", "down_proj")
    selected = {"gate-up": proj_names[:2], "down": proj_names[2:], "all": proj_names,
                "all-and-vocab": proj_names, "vocab": ()}[selection]
    projections = [getattr(layer.mlp, name) for group in (model.writer, model.middle, model.tail)
                   for layer in group for name in selected]
    down_weights = {layer.mlp.down_proj.weight for group in (model.writer, model.middle, model.tail) for layer in group}
    if keep_final_down:
        projections.remove(model.tail[-1].mlp.down_proj)
    if len({id(module.weight) for module in projections}) != len(projections):
        raise ValueError("Each FFN projection weight must belong to a single module")
    if any(module.bias is not None or module.weight.dtype != torch.bfloat16 for module in projections):
        raise ValueError("Use bias-free BF16 projection weights for the deferred-gradient probe")

    def wrap(module):
        def forward(hidden):
            return DeferredLinear.apply(hidden, module.weight)
        return forward

    def defer_vocab(hidden, weight, bias=None):
        if weight is vocab and torch.is_grad_enabled():
            if bias is not None or weight.dtype != torch.bfloat16:
                raise ValueError("Use the original bias-free BF16 vocabulary projection")
            return DeferredLinear.apply(hidden, weight)
        return linear(hidden, weight, bias)

    with ExitStack() as stack:
        if vocab is not None:
            stack.enter_context(patch.object(F, "linear", linear))
        forwards = [(module, stack.enter_context(patch.object(module, "forward", module.forward)), wrap(module))
                    for module in projections]

        def select(enabled):
            if vocab is not None:
                F.linear = defer_vocab if enabled else linear
            for module, original, alternative in forwards:
                module.forward = alternative if enabled else original

        yield select, prepare, finish, queue

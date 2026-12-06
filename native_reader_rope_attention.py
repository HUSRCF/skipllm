"""Fused query RoPE backward and dQ store for the gfx90a Reader kernels."""

from threading import Lock
from unittest.mock import patch

import torch

from native_reader_aotriton import direct_forward, sequence_attention_output
from native_reader_model import Block, rotate
from native_reader_wave64_attention import packed_backward


FUSED_QUERY_BATCHES = (32, 48)
_query_backend_lock = Lock()
_query_backend_ids = {}
_query_backends = []


def rotated_query(query, cos, sin):
    return rotate(query, cos.to(query.dtype), sin.to(query.dtype))


def active_query_rope_backend():
    backend = getattr(Block.forward, "query_rope_backend", None)
    if backend is None:
        raise RuntimeError("Query RoPE attention requires an active Reader scope")
    return backend


@torch.library.custom_op("diamondhill::query_rope_attention", mutates_args=(), device_types="cuda")
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              backend: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    library, forward, _, _, _ = _query_backends[active_query_rope_backend() if backend == -1 else backend]
    return forward(library, q, k, v, .125, sequence_output=True)


@attention.register_fake
def fake_attention(q, k, v, backend=-1):
    batch, heads, length, _ = q.shape
    return sequence_attention_output(q), q.new_empty((batch * heads, length), dtype=torch.float32)


@torch.library.custom_op("diamondhill::query_rope_attention_backward", mutates_args=(), device_types="cuda")
def backward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
             grad: torch.Tensor, lse: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
             backend: int = -1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, _, gradient, first_fma, split_query_mask = _query_backends[active_query_rope_backend() if backend == -1 else backend]
    kwargs = {"split_query_mask": True} if split_query_mask else {}
    return gradient(q, k, v, out, grad, lse, serial_kv=True, query_rope=(cos, sin), rope_first_fma=first_fma, **kwargs)


@backward.register_fake
def fake_backward(q, k, v, out, grad, lse, cos, sin, backend=-1):
    return sequence_attention_output(q), torch.empty_like(k), torch.empty_like(v)


def query_rope_scope(library, forward=direct_forward, gradient=packed_backward, *, round_phase=True,
                     first_fma=False, use_during_evaluation=True, split_query_mask=False, wide_query=False):
    """Use the fused pullback in the supported Reader blocks within this scope."""
    key = (id(library), id(forward), id(gradient), first_fma, split_query_mask)
    with _query_backend_lock:
        if key not in _query_backend_ids:
            _query_backend_ids[key] = len(_query_backends)
            _query_backends.append((library, forward, gradient, first_fma, split_query_mask))
        backend = _query_backend_ids[key]
    batches = (*FUSED_QUERY_BATCHES, 56, 64) if wide_query else FUSED_QUERY_BATCHES

    class FusedRoPEAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, q, k, v, cos, sin):
            out, lse = attention(q, k, v, backend)
            ctx.save_for_backward(q, k, v, out, lse, cos, sin)
            return out

        @staticmethod
        def backward(ctx, grad):
            q, k, v, out, lse, cos, sin = ctx.saved_tensors
            dq, dk, dv = backward(q, k, v, out, grad, lse, cos, sin, backend)
            return dq, None, dk, dv, None, None

    original = Block.forward

    def block_forward(block, x, norm, k, v, cos, sin, heads, dim, causal, mask=None):
        batch, length, width = x.shape
        if (batch not in batches or (heads, dim, length) != (12, 64, 1024)
                or not causal or mask is not None or k.dtype != torch.bfloat16 or not cos.is_contiguous()
                or not sin.is_contiguous() or cos.requires_grad or sin.requires_grad
                or not (use_during_evaluation or torch.is_grad_enabled())):
            return original(block, x, norm, k, v, cos, sin, heads, dim, causal, mask)
        query = block.q(norm).reshape(batch, length, heads, dim).transpose(1, 2)
        q = rotated_query(query, cos, sin)
        phase = (cos.to(query.dtype), sin.to(query.dtype)) if round_phase else (cos, sin)
        y = FusedRoPEAttention.apply(query, q.detach(), k, v, *phase)
        x = x + block.out(y.transpose(1, 2).reshape(batch, length, width))
        return block.finish_feed_forward(x)

    block_forward.query_rope_backend = backend
    return patch.object(Block, "forward", block_forward)

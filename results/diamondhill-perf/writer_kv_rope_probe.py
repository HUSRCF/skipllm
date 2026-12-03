"""Compare packed Writer KV gradients with the compiled rotation pullback."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, sequence_attention_output, setup_forward
from native_reader_rope_attention import FUSED_QUERY_BATCHES, rotated_query
from native_reader_wave64_attention import packed_backward


def key_value(projected, cosine, sine):
    batch, length, _ = projected.shape
    key, value = (part.reshape(batch, length, 3, 64).transpose(1, 2) for part in projected.chunk(2, -1))
    return rotated_query(key, cosine, sine), value


def writer_kv_scope():
    from native_reader_web_train import WebReader

    @torch.library.custom_op("diamondhill::writer_kv_gradients", mutates_args=(), device_types="cuda")
    def writer_gradients(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor,
                         grad: torch.Tensor, lse: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor,
                         ) -> tuple[torch.Tensor, torch.Tensor]:
        dq, packed, _ = packed_backward(q, k, v, out, grad, lse, serial_kv=True,
                                        query_rope=(cosine, sine), key_rope=(cosine, sine))
        return dq, packed

    @writer_gradients.register_fake
    def fake_gradients(q, k, v, out, grad, lse, cosine, sine):
        return sequence_attention_output(q), k.new_empty((k.size(0), k.size(2), 2 * k.size(1) * k.size(3)))

    class WriterAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, packed, q, k, v, cosine, sine):
            out, lse = torch.ops.diamondhill.query_rope_attention(q, k, v)
            ctx.save_for_backward(q, k, v, out, lse, cosine, sine)
            return out

        @staticmethod
        def backward(ctx, grad):
            q, k, v, out, lse, cosine, sine = ctx.saved_tensors
            dq, packed = writer_gradients(q, k, v, out, grad, lse, cosine, sine)
            return dq, packed, None, None, None, None, None

    original = WebReader.writer_block

    def writer_block(model, block, x, cosine, sine):
        batch, length, width = x.shape
        if (batch not in FUSED_QUERY_BATCHES or (length, width) != (1024, 768)
                or model.s.heads != 12 or model.s.kv_heads != 3 or cosine.dtype != torch.bfloat16):
            return original(model, block, x, cosine, sine)
        norm = block.attn_norm(x)
        projected = block.kv(norm)
        k, v = key_value(projected, cosine, sine)
        query = block.q(norm).reshape(batch, length, 12, 64).transpose(1, 2)
        q = rotated_query(query, cosine, sine)
        y = WriterAttention.apply(query, projected, q.detach(), k.detach(), v.detach(), cosine, sine)
        x = x + block.out(y.transpose(1, 2).reshape(batch, length, width))
        return x + block.down(block.ffn_activation(block.gate_up(block.ffn_norm(x))))

    return patch.object(WebReader, "writer_block", writer_block)


def measure(library, batch):
    def random(*dims):
        return torch.randn(batch, 1024, *dims, device="cuda", dtype=torch.bfloat16)

    phase = torch.arange(1024, device="cuda", dtype=torch.float32)[:, None] * (
        10000 ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float32) / 64))
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    q = rotated_query(random(12, 64).transpose(1, 2), cos, sin).contiguous()
    packed = random(384).requires_grad_()
    k, v = torch.compile(key_value, fullgraph=True, dynamic=False)(packed, cos, sin)
    out, lse = direct_forward(library, q, k.detach(), v.detach(), .125, sequence_output=True)
    dy = random(12, 64).transpose(1, 2) * .01
    inputs = q, k.detach(), v.detach(), out, dy, lse

    def baseline():
        dq, dk, dv = packed_backward(*inputs, serial_kv=True, query_rope=(cos, sin))
        grad, = torch.autograd.grad((k, v), packed, (dk, dv), retain_graph=True)
        return dq, grad

    def fused():
        dq, grad, _ = packed_backward(*inputs, serial_kv=True, query_rope=(cos, sin), key_rope=(cos, sin))
        return dq, grad

    old = baseline()
    new = fused()
    values = dict(batch=batch, baseline_us=time_operator(baseline), fused_us=time_operator(fused),
                  mismatches=[int((a.view(torch.int16) != b.view(torch.int16)).sum()) for a, b in zip(old, new)],
                  max_abs=[float((a.float() - b.float()).abs().max()) for a, b in zip(old, new)],
                  key_stride=k.stride(), value_stride=v.stride())
    print(json.dumps(values), flush=True)
    return values


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--writer-kv-library", type=Path)
    parser.add_argument("--writer-kv-operators", type=Path)
    args, other = parser.parse_known_args()
    if args.writer_kv_operators:
        if args.writer_kv_library is None:
            parser.error("Operator timing requires --writer-kv-library")
        library = load_library(args.writer_kv_library)
        setup_forward(library)
        torch.manual_seed(379)
        report = [measure(library, batch) for batch in (32, 48)]
        args.writer_kv_operators.write_text(json.dumps(report, indent=2) + "\n")
        return
    import sys

    from ddp_probe import main as run_training

    sys.argv = [sys.argv[0], *other]
    with writer_kv_scope():
        run_training()


if __name__ == "__main__":
    main()

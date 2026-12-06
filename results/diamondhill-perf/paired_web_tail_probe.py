"""Benchmark a batch-concatenated tail for the FineWeb dynamic Reader."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import ddp_probe
from native_reader_rope_attention import active_query_rope_backend, rotated_query
import native_reader_web_train as trainer
from native_reader_wave64_ffn import staged_ffn_forward


class TailAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, q, k, v, cos, sin):
        ctx.backend = active_query_rope_backend()
        output, lse = torch.ops.diamondhill.query_rope_attention(q, k, v, ctx.backend)
        ctx.save_for_backward(q, k, v, output, lse, cos, sin)
        return output

    @staticmethod
    def backward(ctx, gradient):
        q, k, v, output, lse, cos, sin = ctx.saved_tensors
        dq, dk, dv = torch.ops.diamondhill.query_rope_attention_backward(q, k, v, output, gradient, lse, cos, sin,
                                                                        ctx.backend)
        return dq, None, dk, dv, None, None


def attention_residual(block, hidden, bank, cos, sin):
    batch, length, width = hidden.shape
    query = block.q(block.attn_norm(hidden)).reshape(batch, length, 12, 64).transpose(1, 2)
    q = rotated_query(query, cos, sin)
    attention = TailAttention.apply(query, q.detach(), *bank, cos, sin)
    return hidden + block.out(attention.transpose(1, 2).reshape(batch, length, width))


def ffn_residual(block, hidden):
    return hidden + block.down(block.ffn_activation(block.gate_up(block.ffn_norm(hidden))))


def joined_paths(original, counts, parts, model, ids, dual):
    if not dual or ids.shape not in ((32, 1024), (48, 1024)) or not torch.is_grad_enabled():
        return original(model, ids, dual)
    if not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16:
        raise RuntimeError("The joined tail benchmark expects BF16 autocast")
    shape = model.s
    cos, sin = model.rope_cos_bf16[:ids.size(1)], model.rope_sin_bf16[:ids.size(1)]
    hidden = model.embed(ids).bfloat16()
    forward = model.compiled_writer or model.writer_block
    for block in model.blocks[:shape.split]:
        hidden = forward(block, hidden, cos, sin)
    writer = hidden
    norm = model.blocks[shape.split].attn_norm(writer)
    bank = model.memory(model.bank_proj, norm, cos, sin, None, shape.split, 0)
    split = shape.layers - shape.keep_tail
    deep = model.apply_reader(writer, bank, cos, sin, shape.split, split, norm)
    if parts is None:
        joined_bank = tuple(torch.cat((piece, piece), dim=0) for piece in bank)
        joined = model.apply_reader(torch.cat((deep, writer), dim=0), joined_bank, cos, sin, split, shape.layers)
        deep, short = joined.chunk(2, dim=0)
    else:
        attention, ffn = parts
        short = writer
        for block in model.blocks[split:]:
            combined = torch.cat((attention(block, deep, bank, cos, sin), attention(block, short, bank, cos, sin)), dim=0)
            deep, short = ffn(block, combined).chunk(2, dim=0)
    counts[ids.size(0)] += 1
    return deep, short, writer


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--joined-tail-audit", type=Path)
    parser.add_argument("--joined-ffn-only", action="store_true")
    args, rest = parser.parse_known_args()
    if args.joined_tail_audit is None or not {"--wave64-query-rope", "--benchmark", "--wave64-stage-ffn-weights"} <= set(rest):
        parser.error("Select the benchmark with the Wave64 query path and staged FFN weights")
    counts = {32: 0, 48: 0}
    from native_reader_wave64_ffn import _linear
    parts = None
    if args.joined_ffn_only:
        parts = tuple(torch.compile(operation, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
                      for operation in (attention_residual, ffn_residual))

    def linear(layer, inputs):
        if (inputs.ndim == 3 and inputs.size(0) in (64, 96) and inputs.size(1) == 1024
                and hasattr(layer, "_ffn_staged_dense")):
            return staged_ffn_forward(inputs.bfloat16(), layer.weight, layer._ffn_staged_dense,
                                      layer._ffn_staged_packed)
        return _linear(layer, inputs)

    sys.argv = [sys.argv[0], *rest]
    with (torch._dynamo.config.patch(recompile_limit=16),
          patch.object(trainer.WebReader, "hidden_paths", partial_method(trainer.WebReader.hidden_paths, counts, parts)),
          patch("native_reader_wave64_ffn._linear", linear)):
        ddp_probe.main()
    if not all(counts.values()):
        raise RuntimeError("Both training microbatch sizes must exercise the joined tail")
    args.joined_tail_audit.write_text(json.dumps(counts, indent=2) + "\n")


def partial_method(original, counts, parts):
    # A plain partial used as a class attribute does not bind the model.
    def hidden_paths(model, ids, dual):
        return joined_paths(original, counts, parts, model, ids, dual)
    return hidden_paths


if __name__ == "__main__":
    main()

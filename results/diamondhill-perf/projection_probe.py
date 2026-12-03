"""Benchmark alternate compilation boundaries for Native Reader training."""

import argparse
import sys

import torch
from torch.nn import functional as F

import native_reader_training_bench as bench
from native_reader_model import rotate


def kv_heads(projected, cos, sin, heads, dim):
    batch, context, _ = projected.shape
    key, value = (part.reshape(batch, context, heads, dim).transpose(1, 2)
                  for part in projected.chunk(2, dim=-1))
    return rotate(key, cos.to(key.dtype), sin.to(key.dtype)), value


def writer_block(block, x, cos, sin, shape, pack):
    norm = block.attn_norm(x)
    if not pack:
        keys = kv_heads(block.kv(norm), cos, sin, shape.kv_heads, shape.dim)
        return block.forward(x, norm, *keys, cos, sin, shape.heads, shape.dim, True)

    weight = torch.cat((block.q.weight, block.kv.weight), dim=0)
    projected = F.linear(norm, weight)
    query, kv = projected.split((shape.width, 2 * shape.kv_heads * shape.dim), dim=-1)
    key, value = kv_heads(kv, cos, sin, shape.kv_heads, shape.dim)
    batch, context, width = x.shape
    query = query.reshape(batch, context, shape.heads, shape.dim).transpose(1, 2)
    query = rotate(query, cos.to(query.dtype), sin.to(query.dtype))
    attention = F.scaled_dot_product_attention(
        query, key, value, is_causal=True, enable_gqa=shape.heads != shape.kv_heads,
    )
    x = x + block.out(attention.transpose(1, 2).reshape(batch, context, width))
    gate, up = block.gate_up(block.ffn_norm(x)).chunk(2, dim=-1)
    return x + block.down(F.silu(gate) * up)


def reader_block(block, x, norm, key, value, cos, sin, shape):
    norm = block.attn_norm(x) if norm is None else norm
    return block.forward(x, norm, key, value, cos, sin, shape.heads, shape.dim, True)


def compile_regions(model, pack, batch_tail):
    writer = bench.compile_region(writer_block)
    reader = bench.compile_region(reader_block)

    def hidden_paths(ids, dual):
        shape = model.s
        cos, sin = model.cos[:ids.size(1)], model.sin[:ids.size(1)]
        x = model.embed(ids)
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        for block in model.blocks[:shape.split]:
            x = writer(block, x, cos, sin, shape, pack)
        writer_state = x
        norm = model.blocks[shape.split].attn_norm(x)
        bank = model.memory(model.bank_proj, norm, cos, sin, None, shape.split, 0)

        def read(x, start, end, keys, first_norm=None):
            for index in range(start, end):
                norm = first_norm if index == start else None
                x = reader(model.blocks[index], x, norm, *keys, cos, sin, shape)
            return x

        tail = shape.layers - shape.keep_tail
        if dual and batch_tail:
            middle = read(x, shape.split, tail, bank, norm)
            shared_keys = tuple(torch.cat((part, part), dim=0) for part in bank)
            outputs = read(torch.cat((middle, x), dim=0), tail, shape.layers, shared_keys)
            deep, short = outputs.chunk(2, dim=0)
        else:
            deep = read(x, shape.split, shape.layers, bank, norm)
            short = read(x, tail, shape.layers, bank) if dual else None
        return deep, short, writer_state

    model.hidden_paths = hidden_paths


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe", choices=("norm", "wave64-norm", "region", "packed", "paired"), required=True)
    config, arguments = parser.parse_known_args()
    original = bench.make_loss

    def make_loss(args):
        model, loss = original(args)
        if config.probe == "norm":
            for norm in [*(block.attn_norm for block in model.blocks), model.final]:
                norm.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        elif config.probe == "wave64-norm":
            from native_reader_wave64_rmsnorm import ResidualRMS

            for norm in [*(block.attn_norm for block in model.blocks), model.final]:
                norm.forward = lambda x, weight=norm.weight: ResidualRMS.apply(
                    x, None, weight, (16, 4, 4, True),
                )[1]
        else:
            compile_regions(model, pack=config.probe in ("packed", "paired"),
                            batch_tail=config.probe == "paired")
        return model, loss

    bench.make_loss = make_loss
    sys.argv = [sys.argv[0], *arguments]
    bench.main()


if __name__ == "__main__":
    main()

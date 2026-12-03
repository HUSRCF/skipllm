"""Measure compilation across adjacent Writer and Reader blocks."""

import argparse
import sys

import torch

import ddp_probe
import native_reader_web_train as trainer


class GroupedReader(trainer.WebReader):
    def __init__(self, *args, group_size, **kwargs):
        kwargs["compile_projections"] = False
        super().__init__(*args, **kwargs)
        self.group_size = group_size
        options = {"triton.cudagraphs": False}
        self.compiled_writer = torch.compile(self.writer_group, fullgraph=True, dynamic=False, options=options)
        self.compiled_reader = torch.compile(self.reader_group, fullgraph=True, dynamic=False, options=options)

    def writer_group(self, blocks, x, cos, sin):
        for block in blocks:
            x = self.writer_block(block, x, cos, sin)
        return x

    def reader_group(self, blocks, x, norm, bank, cos, sin):
        for block in blocks:
            x = self.reader_block(block, x, norm, bank, cos, sin)
            norm = None
        return x

    def apply_reader(self, x, bank, cos, sin, start, end, first_norm=None):
        for offset in range(start, end, self.group_size):
            blocks = tuple(self.blocks[i] for i in range(offset, min(offset + self.group_size, end)))
            norm = first_norm if offset == start else None
            x = self.compiled_reader(blocks, x, norm, bank, cos, sin)
        return x

    def hidden_paths(self, ids, dual):
        shape = self.s
        cos, sin = self.cos[:ids.size(1)], self.sin[:ids.size(1)]
        x = self.embed(ids)
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        for offset in range(0, shape.split, self.group_size):
            blocks = tuple(self.blocks[i] for i in range(offset, min(offset + self.group_size, shape.split)))
            x = self.compiled_writer(blocks, x, cos, sin)
        writer = x
        norm = self.blocks[shape.split].attn_norm(writer)
        bank = self.memory(self.bank_proj, norm, cos, sin, None, shape.split, 0)
        deep = self.apply_reader(writer, bank, cos, sin, shape.split, shape.layers, norm)
        short = None
        if dual:
            short = self.apply_reader(writer, bank, cos, sin, shape.layers - shape.keep_tail, shape.layers)
        return deep, short, writer


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-group-size", type=int, choices=(2, 3), required=True)
    args, tail = parser.parse_known_args()
    if "--benchmark" not in tail or "--compile-projections" not in tail:
        parser.error("This probe requires --benchmark and --compile-projections")

    def grouped(*args_, **kwargs):
        return GroupedReader(*args_, group_size=args.probe_group_size, **kwargs)

    trainer.WebReader = grouped
    sys.argv = [sys.argv[0], *tail]
    ddp_probe.main()


if __name__ == "__main__":
    main()

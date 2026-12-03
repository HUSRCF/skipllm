"""Replay a validated AOTriton forward launch schedule in FineWeb training."""

import argparse
import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import torch

import native_reader_aotriton as aot
from aotriton_forward_dispatch_probe import launch
from streamed_vocab_probe import main as train_benchmark


SCHEDULES = {32: (128, 4, 2, False, 2), 48: (128, 4, 2, True, 4)}


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--forward-jit-source", type=Path, required=True)
    args, tail = parser.parse_known_args()
    if ("--benchmark" not in tail or "--aotriton-sequence-output" not in tail
            or not torch.version.hip or torch.cuda.device_count() != 1
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a"):
        parser.error("Select one gfx90a GCD and use the sequence-output benchmark")
    sys.path.insert(0, str(args.forward_jit_source.resolve()))
    kernel = importlib.import_module("fwd_kernel").attn_fwd
    original = aot.direct_forward

    def revised(library, q, k, v, scale, *, sequence_output=False):
        batch = q.size(0)
        if (not sequence_output or batch not in SCHEDULES or scale != .125 or q.dtype != torch.bfloat16
                or q.shape != (batch, 12, 1024, 64) or k.shape != (batch, 3, 1024, 64)):
            return original(library, q, k, v, scale, sequence_output=sequence_output)
        y = aot.sequence_attention_output(q)
        lse = q.new_empty((batch * 12, 1024), dtype=torch.float32)
        indices = q.new_empty((1,), dtype=torch.int32)
        counter = q.new_empty((), dtype=torch.int32)
        launch(kernel, q, k, v, y, lse, indices, counter, SCHEDULES[batch])
        return y, lse

    sys.argv = [sys.argv[0], *tail]
    with patch.object(aot, "direct_forward", revised):
        train_benchmark()


if __name__ == "__main__":
    main()

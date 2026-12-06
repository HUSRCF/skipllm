"""Move a Down residual add into the next block's compiled RMSNorm."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import os
import sys
from unittest.mock import patch

import torch

import ddp_probe
from native_reader_gpu_availability import check_timing_gpu
from native_reader_model import Block
from native_reader_web_train import WebReader
from streamed_vocab_probe import main as run_streamed_vocab


def materialize(x):
    if isinstance(x, tuple):
        residual, update = x
        return residual + update
    return x


@contextmanager
def residual_boundary_scope(mode):
    original_init = WebReader.__init__
    original_writer = WebReader.writer_block
    original_reader = WebReader.reader_block
    original_finish = Block.finish_feed_forward
    deferred_blocks = None

    def init(model, *positional, compile_projections, **keywords):
        nonlocal deferred_blocks
        original_init(model, *positional, compile_projections=False, **keywords)
        for layer, block in enumerate(model.blocks):
            # The loop consumes a dense tensor at the Writer bank and final heads.
            block._defer_residual_add = (mode == "merged"
                                         and layer not in (model.s.split - 1, model.s.layers - 1))
        deferred_blocks = sum(block._defer_residual_add for block in model.blocks)
        if compile_projections:
            options = {"triton.cudagraphs": False, "emulate_precision_casts": True}
            model.compiled_writer = torch.compile(model.writer_block, fullgraph=True, dynamic=False, options=options)
            model.compiled_reader = torch.compile(model.reader_block, fullgraph=True, dynamic=False, options=options)

    def finish(block, x):
        if getattr(block, "_defer_residual_add", False) and torch.is_grad_enabled():
            return x, block.feed_forward(x)
        return original_finish(block, x)

    def writer(model, block, x, cos, sin):
        return original_writer(model, block, materialize(x), cos, sin)

    def reader(model, block, x, norm, bank, cos, sin):
        return original_reader(model, block, materialize(x), norm, bank, cos, sin)

    with ExitStack() as scope:
        scope.enter_context(patch.object(WebReader, "__init__", init))
        scope.enter_context(patch.object(WebReader, "writer_block", writer))
        scope.enter_context(patch.object(WebReader, "reader_block", reader))
        scope.enter_context(patch.object(Block, "finish_feed_forward", finish))
        yield
    if deferred_blocks is None:
        raise RuntimeError("The residual boundary probe did not configure the model")
    print(json.dumps(dict(residual_boundary_mode=mode, residual_deferred_blocks=deferred_blocks)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-residual-boundary", required=True, choices=("separate", "merged"))
    args, rest = parser.parse_known_args()
    if ("--benchmark" not in rest or "--compile-projections" not in rest or "--compile-blocks" in rest
            or int(os.environ.get("WORLD_SIZE", "0")) != 1):
        parser.error("Use the single-GCD benchmark with compiled projections")
    if not torch.version.hip:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
            parser.error("Set CUBLAS_WORKSPACE_CONFIG for the deterministic CUDA probe")
        torch.use_deterministic_algorithms(True)

    sys.argv = [sys.argv[0], *rest]
    check_timing_gpu()
    with residual_boundary_scope(args.probe_residual_boundary):
        if "--stream-vocab-joint" in rest:
            run_streamed_vocab()
        elif "--probe-endpoint" in rest:
            from packed_gqa_forward_train_probe import main as run_endpoint

            run_endpoint()
        else:
            ddp_probe.main()
    check_timing_gpu()


if __name__ == "__main__":
    main()

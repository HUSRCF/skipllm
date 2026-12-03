"""Test Liger's exact mean CE in the fixed-depth training benchmarks."""

import argparse
import sys

import torch

import native_reader_training_bench as training_bench


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--liger-chunk-memory", type=int, required=True)
    flags, args = parser.parse_known_args()
    if flags.liger_chunk_memory < 1 or "--dual" in args:
        parser.error("Use positive chunk memory and a single supervised path")
    from liger_kernel.ops import LigerFusedLinearCrossEntropyFunction

    original = training_bench.make_loss

    def make_loss(config):
        model, _ = original(config)

        def loss(tokens, labels):
            if config.model == "titan":
                features = model.core(tokens)
                weight = model.core.tok_embeddings.weight
            else:
                deep, _, _ = model.hidden_paths(tokens, False)
                features = model.final(deep)
                weight = model.embed.weight
            result = LigerFusedLinearCrossEntropyFunction.apply(
                features.flatten(0, 1), weight, labels.flatten(),
                None, None, -100, 0.0, 0.0, "mean", None, False,
                torch.float32, False, False, False, None, None, flags.liger_chunk_memory,
            )
            return result[0]

        return model, loss

    training_bench.make_loss = make_loss
    sys.argv = [sys.argv[0], *args]
    training_bench.main()


if __name__ == "__main__":
    main()

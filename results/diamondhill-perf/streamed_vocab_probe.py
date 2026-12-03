"""Release each exact vocabulary slab as soon as its loss and gradients are computed."""

import argparse
import os
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

import native_reader_web_train as trainer
from ddp_probe import main as train_benchmark
from native_reader_web_vocab import StreamedDualCE, StreamedPathCE


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--micro", required=True, type=int)
    parser.add_argument("--batch-rows", required=True, type=int)
    parser.add_argument("--stream-vocab-joint", action="store_true")
    args, rest = parser.parse_known_args()
    if (int(os.environ["WORLD_SIZE"]) != 1 or "--benchmark" not in rest or "--dynamic" not in rest
            or "--compile-head" not in rest or args.micro < 1 or args.batch_rows < 1):
        parser.error("Use a single-GCD compiled dynamic benchmark with positive batch sizes")

    def forward(model, ids, labels, short_weight, deep_rate):
        fraction = ids.size(0) / args.batch_rows
        deep, short, writer = model.hidden_paths(ids, dual=short_weight > 0)
        labels = labels.flatten()
        deep_hidden = model.final(deep).flatten(0, 1)
        common = model.embed.weight, labels, model.ce, model.head_chunk
        if short is None:
            deep_mean, _ = StreamedPathCE.apply(deep_hidden, *common, fraction)
            zero = deep_mean.detach().new_zeros(())
            return deep_mean, torch.stack((deep_mean.detach(), zero, zero))

        short_hidden = model.final(short).flatten(0, 1)
        if args.stream_vocab_joint:
            main_loss, deep_nll, short_nll = StreamedDualCE.apply(deep_hidden, short_hidden, *common,
                                                                 fraction, short_weight)
            deep_mean, short_mean = deep_nll.mean(), short_nll.mean()
        else:
            short_scale = torch.as_tensor(fraction, device=short.device, dtype=torch.float32) * short_weight
            deep_mean, deep_nll = StreamedPathCE.apply(deep_hidden, *common, fraction)
            short_mean, short_nll = StreamedPathCE.apply(short_hidden, *common, short_scale)
            main_loss = deep_mean + short_weight * short_mean
        gain = (short_nll - deep_nll).clamp_min_(0)
        group_tokens = None if model.router_group_rows is None else model.router_group_rows * ids.size(1)
        target = trainer.route_targets(gain, deep_rate, group_tokens)
        scores = model.router(writer).flatten().float()
        route = F.binary_cross_entropy_with_logits(scores, target)
        loss = main_loss + .05 * route
        return loss, torch.stack((deep_mean.detach(), short_mean.detach(), route.detach()))

    sys.argv = [sys.argv[0], *rest, "--micro", str(args.micro), "--batch-rows", str(args.batch_rows)]
    with patch.object(trainer.WebReader, "forward", forward):
        train_benchmark()


if __name__ == "__main__":
    main()

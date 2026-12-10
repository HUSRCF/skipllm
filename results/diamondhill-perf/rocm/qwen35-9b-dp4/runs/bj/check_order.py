"""Exercise interleaved losses, odd tails and earlier shared features on CPU."""

import json
from pathlib import Path

import torch

import qwen_replay_vocab as vocab
from qwen_replay_vocab import paired_input_replay_vocabulary_projector


def main():
    torch.set_num_threads(1)
    torch.manual_seed(6106)
    options = dict(dtype=torch.bfloat16)
    head = torch.randn((64, 32), **options)
    prior = torch.randn_like(head)
    shared = torch.randn((30, 32), **options)

    def single(dy, hidden, dest):
        dest.add_(dy.T @ hidden)

    def two(dy0, h0, dy1, h1, dest):
        dest.add_(dy0.T @ h0)
        dest.add_(dy1.T @ h1)

    vocab._accumulate_weight_gradient = single
    vocab._accumulate_weight_pair = two
    pair_input = vocab._paired_input_gradient

    def trial(chunks, grouped):
        root = shared.clone().requires_grad_()
        weight = torch.nn.Parameter(head.clone())
        weight.grad = prior.clone()
        features = [root[:count * 3] * (index + 2) for index, count in enumerate(chunks)]
        counters = dict(pairs=0, tails=0)
        if grouped:
            def count_pair(*args):
                counters["pairs"] += 1
                return pair_input(*args)

            vocab._paired_input_gradient = count_pair
            project = paired_input_replay_vocabulary_projector(weight, features)
        else:
            linear = vocab.replay_vocabulary_projector(weight, paired=True)

            def project(path, offset, rows):
                return linear(features[path].narrow(0, offset, rows))

        objectives = []
        for index in range(max(chunks)):
            for path, count in enumerate(chunks):
                if index < count:
                    out = project(path, 3 * index, 3)
                    objectives.append(out.float().square().mean())
        torch.stack(objectives).sum().backward()
        vocab._paired_input_gradient = pair_input
        if grouped:
            counters["tails"] = sum(chunks) - 2 * counters["pairs"]
        return (root.grad, weight.grad), counters

    report = []
    for chunks in [(1, 1, 1), (3, 2, 4), (6, 6, 6), (4, 5, 4), (1, 8, 3)]:
        expected, _ = trial(chunks, False)
        actual, counters = trial(chunks, True)
        assert counters["pairs"] * 2 + counters["tails"] == sum(chunks)
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                   for a, b in zip(expected, actual, strict=True))
        report.append(dict(chunks=chunks, counters=counters, exact=True))
    Path("cpu-grouped-dx.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

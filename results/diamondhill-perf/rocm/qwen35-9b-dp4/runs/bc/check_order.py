"""Test the training wrapper's order and odd-tail flush using CPU BF16 matmul."""

from pathlib import Path
import json

import torch

import qwen_replay_vocab as vocab


def main():
    torch.set_num_threads(1)
    torch.manual_seed(631)
    bf16 = dict(dtype=torch.bfloat16)
    matrix = torch.randn((64, 32), **bf16)
    initial_gradient = torch.randn_like(matrix)
    inputs = [torch.randn((5, 32), **bf16) for _ in range(9)]
    cotangents = [torch.randn((5, 64), **bf16) for _ in inputs]

    def run(chunks, pair):
        counts = {"single": 0, "pair": 0}

        def single(dy, hidden, destination):
            counts["single"] += 1
            destination.add_(dy.T @ hidden)

        def paired(dy0, hidden0, dy1, hidden1, destination):
            counts["pair"] += 1
            destination.add_(dy0.T @ hidden0)
            destination.add_(dy1.T @ hidden1)

        vocab._accumulate_weight_gradient = single
        vocab._accumulate_weight_pair = paired
        vocab.PAIR_REPLAY_VOCAB = pair
        head = torch.nn.Parameter(matrix.clone())
        head.grad = initial_gradient.clone()
        features = [panel.detach().requires_grad_() for panel in inputs[:chunks]]
        project = vocab.replay_vocabulary_projector(head)
        y = [project(feature) for feature in features]
        (sum((out.float() * up.float()).sum() for out, up in zip(y, cotangents[:chunks], strict=True))).backward()
        return (head.grad, *(x.grad for x in features)), counts

    report = []
    for chunks in range(1, len(inputs) + 1):
        reference, stock = run(chunks, False)
        actual, fused = run(chunks, True)
        assert stock == dict(single=chunks-1, pair=0)
        assert fused == dict(single=(chunks-1) % 2, pair=(chunks-1)//2)
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                   for a, b in zip(reference, actual, strict=True))
        report.append(dict(chunks=chunks, exact=True, paired_counts=fused))
    Path("cpu-order.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

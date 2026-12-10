"""Validate the forward lookahead for the three replay paths on CPU."""

import json
from pathlib import Path

import torch

import qwen_replay_vocab as vocab


def main():
    torch.set_num_threads(1)
    torch.manual_seed(5803)
    weight_initial = torch.randint(-8, 9, (64, 32)).to(torch.bfloat16) / 32
    hidden = torch.randint(-8, 9, (21, 32)).to(torch.bfloat16) / 16
    weight_gradient = torch.randn_like(weight_initial)

    def add(dy, feature, destination):
        destination.add_(dy.T @ feature)

    def add_pair(dy0, h0, dy1, h1, destination):
        add(dy0, h0, destination)
        add(dy1, h1, destination)

    vocab._accumulate_weight_gradient = add
    vocab._accumulate_weight_pair = add_pair
    project_pair = vocab._paired_forward_logits

    def example(chunks, paired_forward):
        weight = torch.nn.Parameter(weight_initial.clone())
        weight.grad = weight_gradient.clone()
        shared = hidden[:3 * chunks].clone().requires_grad_()
        features = [shared * ratio for ratio in (1, 2, 3)]
        calls = []

        def tally(first, second, weight):
            results = project_pair(first, second, weight)
            assert all(torch.equal(a.view(torch.int16), torch.nn.functional.linear(b, weight).view(torch.int16))
                       for a, b in zip(results, (first, second), strict=True))
            calls.append(1)
            return results

        vocab._paired_forward_logits = tally
        project = vocab.paired_input_replay_vocabulary_projector(weight, features, paired_forward=paired_forward)
        terms = [project(path, start, 3).float().square().mean()
                 for start in range(0, 3 * chunks, 3) for path in range(3)]
        torch.stack(terms).sum().backward()
        return shared.grad, weight.grad, len(calls)

    rows = []
    for chunks in range(1, 8):
        expected = example(chunks, False)
        actual = example(chunks, True)
        assert expected[-1] == 0 and actual[-1] == (3 * chunks) // 2
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16))
                   for a, b in zip(expected[:2], actual[:2], strict=True))
        rows.append(dict(chunks_per_path=chunks, paired_calls=actual[-1], exact=True))
    Path("cpu-forward-order.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

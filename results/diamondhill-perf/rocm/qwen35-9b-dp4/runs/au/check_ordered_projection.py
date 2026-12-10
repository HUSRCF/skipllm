"""Verify the proxy gradient at a leaf with an already populated .grad."""

import json
from pathlib import Path
import sys

import torch
from torch.nn.functional import linear

from ordered_projection import OrderedProjection


def main():
    torch.set_num_threads(1)
    torch.manual_seed(270)
    weight = torch.randn((128, 64), dtype=torch.bfloat16)
    inputs = [torch.randn((7, 64), dtype=torch.bfloat16) for _ in range(9)]
    cotangents = [torch.randn((7, 128), dtype=torch.bfloat16) for _ in inputs]
    initial = torch.randn_like(weight)
    parts_seen = []

    def update(accelerated):
        leaf = weight.clone().requires_grad_()
        leaf.grad = initial.clone()
        xs = [arr.clone().requires_grad_() for arr in inputs]
        batch = OrderedProjection(lambda dy, h, dest: dest.add_(dy.T @ h))
        with torch.autograd.set_detect_anomaly(True):
            if accelerated:
                proxy = batch.attach(leaf)
                logits = [batch.project(x, proxy) for x in xs]
            else:
                logits = [linear(x, leaf) for x in xs]
            sum((out.float() * grad.float()).sum() for out, grad in zip(logits, cotangents, strict=True)).backward()
        parts_seen.append(batch.parts)
        return (leaf.grad, *[x.grad for x in xs])

    plain, fused = update(False), update(True)
    assert all(torch.equal(a, b) for a, b in zip(plain, fused, strict=True))
    assert parts_seen == [0, len(inputs)]
    Path(sys.argv[1]).write_text(json.dumps(dict(chunks=parts_seen[-1], bitwise_equal=True), indent=2) + "\n")


if __name__ == "__main__":
    main()

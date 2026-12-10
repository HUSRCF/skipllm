"""Compare the SFT reference and sparse KL on actual vocabulary chunk shapes."""

import json
import os
from pathlib import Path
from statistics import median

import torch

from native_reader_qwen35_pilot import grouped_log_probs
from qwen_math_cot_sft import short_kl_from_logits
from qwen_sparse_kl_train_probe import ClampedGroupedLoss


def loss_at(logits, ids, target, gold, upstream, sparse, record=None):
    logits = logits.detach().requires_grad_(True)
    start, forward, end = record if record is not None else (None, None, None)
    if start is not None:
        start.record()
    if sparse:
        ce, kl = ClampedGroupedLoss.apply(logits, ids, target, gold)
    else:
        ce, kl = short_kl_from_logits(logits.float(), ids, target, gold)
    if forward is not None:
        forward.record()
    grad, = torch.autograd.grad((ce, kl), logits, grad_outputs=upstream)
    if end is not None:
        end.record()
    return ce.detach(), kl.detach(), grad


def measure(logits, ids, target, gold, upstream):
    args = logits, ids, target, gold, upstream
    reference = loss_at(*args, False)
    candidate = loss_at(*args, True)
    assert torch.equal(reference[0], candidate[0]) and torch.equal(reference[1], candidate[1])
    expected, actual = reference[2].float(), candidate[2].float()
    assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
    ratio = (actual - expected).norm() / expected.norm().clamp_min(1e-30)
    timings = {False: [], True: []}
    for _ in range(4):
        for sparse in (False, True):
            loss_at(*args, sparse)
    for iteration in range(12):
        for sparse in (False, True)[::1 - 2 * (iteration % 2)]:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            loss_at(*args, sparse, events)
            events[-1].synchronize()
            timings[sparse].append([a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)])
    return {
        "rows": logits.size(0),
        "vocab": logits.size(1),
        "ce_kl_bitwise_equal": True,
        "gradient_elements": expected.numel(),
        "gradient_elements_different": int((expected != actual).sum()),
        "gradient_max_abs": float((actual - expected).abs().max()),
        "gradient_relative_l2": float(ratio),
        "reference_forward_backward_ms": list(map(median, zip(*timings[False], strict=True))),
        "sparse_forward_backward_ms": list(map(median, zip(*timings[True], strict=True))),
    }


def main():
    os.environ["ROCR_VISIBLE_DEVICES"] = "0"
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.manual_seed(424)
    results = []
    for rows in (1, 17, 71, 128):
        logits = (torch.randn(rows, 248320, device="cuda") * 2.8).bfloat16()
        teacher = (torch.randn_like(logits) * 2.8).float()
        ids = teacher.topk(64, sorted=False).indices
        target, _ = grouped_log_probs(teacher, ids)
        logits[::4, :].scatter_(1, ids[::4], 24)
        if rows > 1:
            logits[1].copy_(teacher[1])
        gold = torch.where(torch.arange(rows, device="cuda") % 2 == 0, ids[:, 3], (ids[:, 5] + 101) % 248320)
        upstream = tuple(torch.randn(rows, device="cuda") for _ in range(2))
        results.append(measure(logits, ids, target, gold, upstream))
    Path("loss-preflight.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if any(row["gradient_relative_l2"] > 5e-4 for row in results):
        raise RuntimeError("Sparse KL exceeds the operator gradient tolerance")


if __name__ == "__main__":
    import importlib

    with importlib.import_module("run-diamondhill").lease_group((0,)):
        main()

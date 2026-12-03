"""Probe whether report routes are linearly readable before the optional Readers.

A layer number counts completed blocks. Each feature is the next block's
attention RMSNorm, which at layer 18 is the existing selector input. Fit a
logistic probe for closed-book versus other output positions on teacher-forced
reports. Fix the threshold at the template's deep budget on separate pool
entities and score the same held-out dev reports for every layer and checkpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_pointer import write_json


@torch.inference_mode()
def collect(net, ids, layers):
    batches = {layer: [] for layer in layers}

    def record(layer):
        def hook(_module, _inputs, state):
            batches[layer].append(state[:, cap.PREFIX - 1:].flatten(0, 1).cpu())
        return hook

    hooks = [net.blocks[layer].attn_norm.register_forward_hook(record(layer)) for layer in layers]
    try:
        last = torch.tensor([ids.shape[1] - 2], device="cuda")
        for batch in torch.from_numpy(ids[:, :-1]).split(128):
            net(batch.cuda(), output_positions=last)
    finally:
        for hook in hooks:
            hook.remove()
    return {layer: torch.cat(chunks) for layer, chunks in batches.items()}


def fit(features, kinds):
    x = features.to(device="cuda", dtype=torch.float32)
    y = torch.from_numpy((kinds == 6).ravel()).to(device="cuda", dtype=torch.float32)
    probe = nn.Linear(x.shape[-1], 1, device="cuda")
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    opt = torch.optim.LBFGS(probe.parameters(), max_iter=120, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(probe(x).squeeze(-1), y)
        loss = loss + 1e-4 * probe.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return probe.eval()


def auc(positive, negative):
    negative = np.sort(negative)
    less = np.searchsorted(negative, positive, side="left")
    at_most = np.searchsorted(negative, positive, side="right")
    return float((less + at_most).mean() / (2 * len(negative)))


@torch.inference_mode()
def measure(probe, calibration, features, calibration_kinds, kinds):
    cal_scores = probe(calibration.cuda().float()).cpu().numpy().ravel()
    scores = probe(features.cuda().float()).cpu().numpy().reshape(kinds.shape)
    threshold = float(np.quantile(cal_scores, np.mean(calibration_kinds != 6)))
    deep = scores > threshold
    closed, copied = kinds == 6, kinds == 3
    return {
        "auc_closed_vs_other": auc(scores[closed], scores[~closed]),
        "auc_closed_vs_copy": auc(scores[closed], scores[copied]),
        "threshold": threshold,
        "short_fraction": float((~deep).mean()),
        "closed_short": int((closed & ~deep).sum()),
        "closed_total": int(closed.sum()),
        "copy_deep": int((copied & deep).sum()),
        "copy_total": int(copied.sum()),
        "syntax_deep": int((~(closed | copied) & deep).sum()),
        "reports_with_exact_route": int((deep == closed).all(axis=1).sum()),
        "reports": len(kinds),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", nargs="+", metavar="NAME=PATH")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--entities", type=int, default=40000)
    p.add_argument("--layers", type=int, nargs="+", default=tuple(range(12, 19)))
    p.add_argument("--fit-reports", type=int, default=2048)
    p.add_argument("--cal-reports", type=int, default=512)
    a = p.parse_args()
    if not all(0 < layer <= cap.SHAPE.split for layer in a.layers):
        p.error(f"--layers must be between 1 and {cap.SHAPE.split}")
    layers = sorted(set(a.layers))
    torch.set_num_threads(1)
    dyn.configure(a.entities, "mixrep", a.seed, "split")
    db = cap.fact_table(a.entities, a.seed)
    rng = np.random.default_rng([915308, a.seed])
    pool = rng.permutation(dyn.REPORT_POOL)
    if min(a.fit_reports, a.cal_reports) <= 0 or a.fit_reports + a.cal_reports > len(pool):
        p.error("fit and calibration need positive counts and disjoint report-pool entities")

    def cases(entity, split):
        attrs = rng.random((len(entity), cap.ATTRIBUTES)).argsort(axis=1)[:, :cap.REPORT_FIELDS]
        return cap.make_report(db, entity, attrs, rng, split)

    fit_ids, fit_kinds = cases(pool[:a.fit_reports], "train")
    cal_ids, cal_kinds = cases(pool[a.fit_reports:a.fit_reports + a.cal_reports], "dev")
    dev_ids, dev_kinds = dyn.report_cases(db, "dev", 256, dyn.HELD_OUT)
    results = {}
    for spec in a.checkpoints:
        label, path = spec.split("=", 1)
        if not label or label in results:
            p.error(f"expected a distinct checkpoint name in {spec!r}")
        net = narrow_factory(1.0)("full36", a.seed)
        net.load_state_dict(load_file(path))
        net = net.to(device="cuda", dtype=torch.bfloat16).eval()
        train = collect(net, fit_ids, layers)
        cal = collect(net, cal_ids, layers)
        dev = collect(net, dev_ids, layers)
        rows = {}
        for layer in layers:
            probe = fit(train.pop(layer), fit_kinds)
            rows[layer] = measure(probe, cal.pop(layer), dev.pop(layer), cal_kinds, dev_kinds)
            print(label, layer, json.dumps(rows[layer]), flush=True)
        results[label] = {"weights": path, "layers": rows}
        del net
    write_json(a.out, dict(protocol=__doc__, seed=a.seed, device=torch.cuda.get_device_name(),
                           fit_reports=len(fit_ids), calibration_reports=len(cal_ids),
                           dev_heldout_reports=len(dev_ids), checkpoints=results))


if __name__ == "__main__":
    main()

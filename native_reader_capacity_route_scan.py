"""Scan held-out report-role AUC and nominate a Reader boundary for online validation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_layer_probe import auc, fit
from native_reader_pointer import write_json


@torch.inference_mode()
def collect(net, ids, kinds, layers):
    bank_layer = net.s.split
    states = {f"h{layer}": [] for layer in layers}
    if bank_layer in layers:
        states[f"z{bank_layer}"] = []
    values = torch.from_numpy(kinds > 1).cuda()

    def record(name, state):
        states[name].append(state[:, cap.PREFIX - 1:][batch_values].cpu())

    hooks = [net.blocks[layer].attn_norm.register_forward_pre_hook(
        lambda _module, args, layer=layer: record(f"h{layer}", args[0])) for layer in layers]
    if bank_layer in layers:
        hooks.append(net.blocks[bank_layer].attn_norm.register_forward_hook(
            lambda _module, _args, state: record(f"z{bank_layer}", state)))
    try:
        last = torch.tensor([ids.shape[1] - 2], device="cuda")
        for start in range(0, len(ids), 128):
            batch_values = values[start:start + 128]
            net(torch.from_numpy(ids[start:start + 128, :-1]).cuda(), output_positions=last)
    finally:
        for hook in hooks:
            hook.remove()
    return {name: torch.cat(chunks) for name, chunks in states.items()}


def measure(train, dev, fit_roles, dev_roles):
    train, dev = train.float(), dev.float()
    mean, scale = train.mean(0), train.std(0, unbiased=False).clamp_min(1e-5)
    train, dev = (train - mean) / scale, (dev - mean) / scale
    probe = fit(train, fit_roles)
    with torch.inference_mode():
        fit_scores = probe(train.cuda()).flatten().cpu().numpy()
        scores = probe(dev.cuda()).flatten().cpu().numpy()
    return dict(fit_auc=auc(fit_scores[fit_roles == 6], fit_scores[fit_roles == 3]),
                auc=auc(scores[dev_roles == 6], scores[dev_roles == 3]))


def nominate(shape, probes, min_auc, max_layer, short_fraction):
    fixed_depth = cap.DEPTHS["static26"]
    for layer in range(shape.split, max_layer + 1):
        feature = f"z{layer}" if layer == shape.split else f"h{layer}"
        if feature not in probes or probes[feature]["auc"] < min_auc:
            continue
        prefix = layer - shape.split
        short_depth = shape.layers - len(shape.short_skip(prefix))
        expected_depth = short_fraction * short_depth + (1 - short_fraction) * shape.layers
        if expected_depth < fixed_depth:
            return dict(layer=layer, reader_prefix=prefix, feature=feature, auc=probes[feature]["auc"],
                        short_depth=short_depth, expected_depth=expected_depth,
                        equal_layer_speedup=fixed_depth / expected_depth)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--entities", type=int, default=40000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-layer", type=int, default=12)
    parser.add_argument("--last-layer", type=int, default=24)
    parser.add_argument("--max-route-layer", type=int, default=19)
    parser.add_argument("--min-auc", type=float, default=.99)
    args = parser.parse_args()
    shape = cap.SHAPE
    last_reader = shape.layers - shape.keep_tail
    if not 1 <= args.first_layer <= args.last_layer <= last_reader:
        parser.error(f"scan layers must be between 1 and {last_reader}")
    if not shape.split <= args.max_route_layer < last_reader or not .5 <= args.min_auc <= 1:
        parser.error("invalid route-layer or AUC limit")

    torch.set_num_threads(1)
    dyn.configure(args.entities, "mixrep", args.seed, "split")
    facts = cap.fact_table(args.entities, args.seed)
    rng = np.random.default_rng([915308, args.seed])
    entities = rng.permutation(dyn.REPORT_POOL)[:2048]
    attrs = rng.random((len(entities), cap.ATTRIBUTES)).argsort(axis=1)[:, :cap.REPORT_FIELDS]
    fit_ids, fit_kinds = cap.make_report(facts, entities, attrs, rng, "train")
    dev_ids, dev_kinds = dyn.report_cases(facts, "dev", 256, dyn.HELD_OUT)
    net = narrow_factory(1.0)("full36", args.seed)
    net.load_state_dict(load_file(args.checkpoint))
    net = net.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    layers = range(args.first_layer, args.last_layer + 1)
    train = collect(net, fit_ids, fit_kinds, layers)
    dev = collect(net, dev_ids, dev_kinds, layers)
    fit_roles, dev_roles = fit_kinds[fit_kinds > 1], dev_kinds[dev_kinds > 1]
    probes = {name: measure(train[name], dev[name], fit_roles, dev_roles)
              for name in train}
    short_fraction = float(np.mean(dev_kinds != 6))
    candidate = nominate(shape, probes, args.min_auc, args.max_route_layer, short_fraction)
    first_residual = next((layer for layer in layers if probes[f"h{layer}"]["auc"] >= args.min_auc), None)
    write_json(args.out, dict(protocol=__doc__, seed=args.seed, checkpoint=str(args.checkpoint),
                             device=torch.cuda.get_device_name(), torch_version=torch.__version__,
                             fit_reports=len(fit_ids), dev_heldout_reports=len(dev_ids),
                             min_auc=args.min_auc, max_route_layer=args.max_route_layer,
                             template_short_fraction=short_fraction, first_residual_layer=first_residual,
                             candidate=candidate, probes=probes))
    print(f"seed {args.seed} first residual layer {first_residual}, candidate {candidate}", flush=True)


if __name__ == "__main__":
    main()

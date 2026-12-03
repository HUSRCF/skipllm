"""Measure report-role geometry and replay the supervised router's first errors."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_layer_probe import auc, fit
from native_reader_capacity_selector import Probe
from native_reader_pointer import write_json
from native_reader_route_eval import generate


@torch.inference_mode()
def collect(net, ids):
    writer = net.s.split
    last_writer = net.blocks[writer - 1]
    hooks = [
        ("h17", last_writer.attn_norm, True),
        ("z17", last_writer.attn_norm, False),
        ("post_attention18", last_writer.ffn_norm, True),
        ("ffn_norm18", last_writer.ffn_norm, False),
        ("ffn_update18", last_writer.down, False),
        ("h18", net.blocks[writer].attn_norm, True),
        ("z18", net.blocks[writer].attn_norm, False),
        ("h19", net.blocks[writer + 1].attn_norm, True),
        ("z19", net.blocks[writer + 1].attn_norm, False),
    ]
    states = {name: [] for name, _, _ in hooks}

    def record(name, state):
        states[name].append(state[:, cap.PREFIX - 1:].cpu())

    handles = []
    for name, module, before in hooks:
        if before:
            handles.append(module.register_forward_pre_hook(lambda _m, x, n=name: record(n, x[0])))
        else:
            handles.append(module.register_forward_hook(lambda _m, _x, z, n=name: record(n, z)))
    try:
        last = torch.tensor([ids.shape[1] - 2], device="cuda")
        for batch in torch.from_numpy(ids[:, :-1]).split(128):
            net(batch.cuda(), output_positions=last)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.cat(parts) for name, parts in states.items()}


def run_probes(train, train_roles, dev, dev_roles):
    variants = {name: (name,) for name in train}
    variants.update(h17_h18=("h17", "h18"), z17_z18=("z17", "z18"),
                    h17_h18_h19=("h17", "h18", "h19"), z17_z18_z19=("z17", "z18", "z19"),
                    z18_unit=("z18",))
    fit_values = train_roles > 1
    dev_values = dev_roles > 1
    rows = {}
    for name, parts in variants.items():
        x = torch.cat([train[p][fit_values] for p in parts], dim=-1).float()
        y = torch.cat([dev[p][dev_values] for p in parts], dim=-1).float()
        if name == "z18_unit":
            x, y = F.normalize(x), F.normalize(y)
        mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
        probe = fit((x - mean) / scale, train_roles[fit_values])
        with torch.inference_mode():
            train_scores = probe(((x - mean) / scale).cuda()).flatten().cpu().numpy()
            scores = probe(((y - mean) / scale).cuda()).flatten().cpu().numpy()
        rows[name] = dict(fit_auc=auc(train_scores[train_roles[fit_values] == 6],
                                     train_scores[train_roles[fit_values] == 3]),
                          auc=auc(scores[dev_roles[dev_values] == 6], scores[dev_roles[dev_values] == 3]),
                          width=x.shape[-1])
    return rows


def project(states, roles, embeddings, seed):
    rng = np.random.default_rng([247731, seed])
    order = rng.permutation(len(roles))
    first, second = np.split(order, 2)
    state = states.float().numpy()
    sample = {name: state[first][roles[first] == kind] for name, kind in (("copy", 3), ("closed", 6))}
    sample = {k: x[rng.choice(len(x), 50, replace=False)] for k, x in sample.items()}
    copy_center, closed_center = sample["copy"].mean(0), sample["closed"].mean(0)
    diff = copy_center - closed_center
    length = np.linalg.norm(diff)
    axis = diff / length
    center = (copy_center + closed_center) / 2
    holdout = {name: state[second][roles[second] == kind] for name, kind in (("copy", 3), ("closed", 6))}

    def scores(groups):
        projected = {k: (x - center) @ axis for k, x in groups.items()}
        return {**{k: x.tolist() for k, x in projected.items()},
                "auc_copy_vs_closed": auc(projected["copy"], projected["closed"])}

    similarity = F.normalize(embeddings.float()) @ torch.from_numpy(axis)
    sim = similarity.numpy()
    strongest = np.argsort(-abs(sim))[:12]
    comparison = holdout["copy"].mean(0) - holdout["closed"].mean(0)
    return dict(difference_norm=float(length), sample_axis_cos_to_disjoint_axis=float(axis @ comparison / np.linalg.norm(comparison)),
                sample=scores(sample), disjoint=scores(holdout),
                embeddings=dict(mean_abs=float(abs(sim).mean()), p95_abs=float(np.quantile(abs(sim), .95)),
                                blank=float(sim[cap.BLANK]), value_mean_abs=float(abs(sim[cap.VALUE:cap.VALUE + cap.VALUES]).mean()),
                                top_by_abs=[dict(token=int(t), cosine=float(sim[t])) for t in strongest]),
                axis=axis.tolist())


def norms(states, roles, seed):
    sizes = states.float().norm(dim=-1).numpy()
    close, copy = roles == 6, roles == 3
    closed_by_report = sizes[close].reshape(len(roles), -1).mean(axis=1)
    copy_by_report = sizes[copy].reshape(len(roles), -1).mean(axis=1)
    rng = np.random.default_rng([247732, seed])
    draw = rng.integers(len(roles), size=(4096, len(roles)))
    contrast = (closed_by_report[draw].mean(1) / copy_by_report[draw].mean(1) - 1.) * 100
    return dict(closed_mean=float(sizes[close].mean()), closed_sd=float(sizes[close].std()),
                copy_mean=float(sizes[copy].mean()), copy_sd=float(sizes[copy].std()),
                ratio=float(closed_by_report.mean() / copy_by_report.mean()),
                ratio_minus_one_pp_95=[float(q) for q in np.quantile(contrast, [.025, .975])],
                norm_auc_closed_vs_copy=auc(sizes[close], sizes[copy]))


@torch.inference_mode()
def replay(net, router, ids, roles, threshold):
    errors, good, counts = [], [], Counter()
    for start in range(0, len(ids), 64):
        inputs = ids[start:start + 64]
        history = []

        def traced(feature):
            history.append(feature.float().cpu().numpy())
            return router(feature.float())

        gold = inputs[:, cap.PREFIX:]
        result, routes = generate(net, inputs[:, :cap.PREFIX], gold.shape[1] + 4, probe=traced, threshold=threshold)
        features = np.stack(history, axis=1)
        for i, (guess, route, target, row_roles) in enumerate(zip(result, routes, gold, roles[start:start + 64])):
            eos = np.flatnonzero(guess == cap.EOS)
            if eos.size:
                guess = guess[:eos[0] + 1]
            common = min(len(guess), len(target))
            mismatched = np.flatnonzero(guess[:common] != target[:common])
            stop = int(mismatched[0]) if mismatched.size else common
            correct_closed = np.flatnonzero((row_roles[:stop] == 6) & ~route[:stop])
            if correct_closed.size:
                good.append(features[i, correct_closed[-1]])
            if np.array_equal(guess, target):
                continue
            if not mismatched.size:
                counts["length"] += 1
                continue
            kind = "eos" if target[stop] == cap.EOS else {6: "closed", 3: "copy"}.get(row_roles[stop], "format")
            depth = "short" if route[stop] else "deep"
            counts[f"{kind}_{depth}"] += 1
            if kind == "closed" and depth == "short":
                errors.append((dict(report=start + i, position=stop, gold=int(target[stop]), predicted=int(guess[stop])),
                               features[i, stop]))
    return counts, errors, good


def gradient_summary(router, values, references):
    x = torch.tensor(np.stack(values), device="cuda", requires_grad=True)
    logits = router(x).flatten()
    loss = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction="sum")
    g, = torch.autograd.grad(loss, x)
    strength = g.abs()
    ordered, indices = strength.sort(dim=1, descending=True)
    mass = ordered.cumsum(dim=1) / ordered.sum(dim=1, keepdim=True)
    energy = ordered.square().cumsum(dim=1) / ordered.square().sum(dim=1, keepdim=True)
    ks = (1, 4, 8, 16, 32, 64)
    concentration = [dict(k=k, mean_l1=float(mass[:, k-1].mean()), mean_l2_energy=float(energy[:, k-1].mean()),
                          l1_p10_median_p90=torch.quantile(mass[:, k-1], g.new_tensor([.1, .5, .9])).tolist()) for k in ks]
    stable_dims = torch.bincount(indices[:, :8].flatten(), minlength=x.shape[1])
    top_dims = stable_dims.argsort(descending=True)[:12]
    return dict(count=len(x), l2_mean=float(g.norm(dim=1).mean()), topk=concentration,
                effective_dims=float((g.square().sum(1).square() / g.pow(4).sum(1)).mean()),
                mean_abs_cos={name: float(F.cosine_similarity(g.cpu(), v[None], dim=1).abs().mean())
                              for name, v in references.items()},
                common_top8=[dict(dim=int(i), cases=int(stable_dims[i])) for i in top_dims]), {
        "score": logits.detach().tolist(), "l2": g.norm(dim=1).tolist(),
        "top8": indices[:, :8].tolist(), "abs_top8": ordered[:, :8].tolist(),
        "top8_l1": mass[:, 7].tolist(),
    }


def attribution(net, dev, train, roles, directory):
    router = Probe(net.s.width, 192).cuda().eval().requires_grad_(False)
    router.load_state_dict(load_file(str(directory / "probe.safetensors")))
    run = json.loads((directory / "done.json").read_text())
    cut = min(run["dev"]["cuts"], key=lambda r: abs(r["cal_short"] - 27 / 33))
    threshold = cut["threshold"]
    counts, cases, good = replay(net, router, *dev, threshold)
    expected = cut["online"]["first_error_routes"]
    if dict(counts) != expected:
        raise RuntimeError(f"First-error replay differs: {dict(counts)} vs {expected}")
    z = train["z18"].float()
    directions = {"copy_minus_closed": z[roles == 3].mean(0) - z[roles == 6].mean(0),
                  "value_minus_syntax": z[roles > 1].mean(0) - z[roles == 1].mean(0)}
    summary, values = gradient_summary(router, [x for _, x in cases], directions)
    rng = np.random.default_rng(247733)
    selected = rng.choice(len(good), min(len(good), len(cases)), replace=False)
    control, _ = gradient_summary(router, [good[i] for i in selected], directions)
    per_case = [{**case, **{k: v[i] for k, v in values.items()}} for i, (case, _) in enumerate(cases)]
    return dict(checkpoint=str(directory), feature="layer-18 attention RMSNorm actually received by the router",
                objective="per-token BCE with deep target 1", threshold=threshold, replayed_first_errors=counts,
                closed_short=summary, prefix_correct_closed_deep=control, cases=per_case)


def analyze(label, seed, state, joint=None):
    dyn.configure(40000, "mixrep", seed, "split")
    facts = cap.fact_table(40000, seed)
    rng = np.random.default_rng([915308, seed])
    entities = rng.permutation(dyn.REPORT_POOL)[:2048]
    attrs = rng.random((len(entities), cap.ATTRIBUTES)).argsort(axis=1)[:, :cap.REPORT_FIELDS]
    fit_ids, fit_roles = cap.make_report(facts, entities, attrs, rng, "train")
    dev = dyn.report_cases(facts, "dev", 256, dyn.HELD_OUT)
    net = narrow_factory(1.0)("full36", seed)
    net.load_state_dict(load_file(str(state)))
    net = net.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    train = collect(net, fit_ids)
    held = collect(net, dev[0])
    result = dict(seed=seed, weight=str(state), probes=run_probes(train, fit_roles, held, dev[1]),
                  norms={name: norms(held[name], dev[1], seed) for name in ("h17", "ffn_norm18", "h18", "z18", "h19")},
                  direction=project(held["z18"], dev[1], net.embed.weight.cpu(), seed))
    if joint is not None:
        result["attribution"] = attribution(net, dev, train, fit_roles, joint)
    print(label, json.dumps({name: round(row["auc"], 5) for name, row in result["probes"].items()}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--mother", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--joint", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for label, seed, path, run in (("mother", 331, a.mother, None), ("b", 331, a.base, None),
                                  ("joint", 331, a.joint / "model.safetensors", a.joint),
                                  ("posthoc147", 147, a.reference, None)):
        results[label] = analyze(label, seed, path, run)
        write_json(a.out / "diagnostics.json", dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                   fit_reports=2048, dev_heldout_reports=256, roles="linear probes fit on value positions only",
                   feature_boundary="hN is the raw residual after N blocks; zN is RMSNorm before block N+1",
                   checkpoints=results))


if __name__ == "__main__":
    main()

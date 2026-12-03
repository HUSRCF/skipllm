"""Compare the 21/36 and 22/36 report templates on frozen checkpoints.

The 22-layer path keeps the first Reader and the three terminal blocks. For
mixed batches the offline scorer evaluates both branches on the same Writer
cache, then selects the logits per row. Its time is not a deployment timing.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_layer_probe import auc, fit
from native_reader_pointer import write_json
from native_reader_route_eval import generate


class OfflineTemplate:
    def __init__(self, net, short_skip):
        self.net = net
        self.s = net.s
        self.short_skip = short_skip

    def allocate(self, batch, capacity):
        return self.net.allocate(batch, capacity)

    def __call__(self, ids, skip, cache, pos, last, *, router, last_reader_only):
        tail = dict(last_reader_only=last_reader_only)
        if router is None:
            return self.net(ids, self.short_skip if skip else (), cache, pos, last, **tail)

        decisions = []

        def capture(feature):
            decisions.append(router(feature))
            return ()

        full = self.net(ids, (), cache, pos, last, router=capture, **tail)
        deep = decisions[0]
        if isinstance(deep, torch.Tensor):
            if deep.all():
                return full
            short = self.net(ids, self.short_skip, cache, pos, last, **tail)
            return torch.where(deep[:, None, None], full, short)
        if deep:
            return self.net(ids, self.short_skip, cache, pos, last, **tail)
        return full


@torch.inference_mode()
def verify_decode(net, ids, kinds, short_skip):
    ids, kinds = ids[:8], kinds[:8]
    prompt = ids[:, :cap.PREFIX]
    limit = kinds.shape[1] + 4
    plan = dyn.template_plan(kinds, limit)
    original = generate(net, prompt, limit, short_plan=plan)
    offline = generate(OfflineTemplate(net, net.s.middle(15)), prompt, limit, short_plan=plan)
    if not all(np.array_equal(x, y) for x, y in zip(original, offline)):
        raise RuntimeError("Offline scorer differs from the original 21/36 template")

    length = prompt.shape[1]
    x = torch.as_tensor(prompt, device="cuda")
    caches = [net.allocate(len(x), length + 1) for _ in range(2)]
    for skip, cache in zip(((), short_skip), caches):
        net(x, skip, cache, 0, True, last_reader_only=True)
    if not all(torch.equal(a[:, :, :length], b[:, :, :length])
               for left, right in zip(*caches) for a, b in zip(left, right)):
        raise RuntimeError("22-layer route changed the Writer KV")
    follow = torch.as_tensor(ids[:, length:length + 1], device="cuda")
    logits = [net(follow, (), cache, length, True, last_reader_only=True) for cache in caches]
    if not torch.equal(*logits):
        raise RuntimeError("Full-depth logits changed after a 22-layer step")
    return dict(reports=len(ids), original_template_tokens_match=True, writer_kv_equal=True,
                resumed_full_logits_equal=True)


@torch.inference_mode()
def read_first_reader(net, ids, skip, *, read_logits=False):
    block = net.blocks[net.s.split]
    features, logits = [], []
    residual, update = [], []
    handles = [
        block.ffn_norm.register_forward_pre_hook(lambda _m, x: residual.append(x[0][:, cap.PREFIX - 1:])),
        block.down.register_forward_hook(lambda _m, _x, y: update.append(y[:, cap.PREFIX - 1:])),
    ]
    positions = torch.arange(cap.PREFIX - 1, ids.shape[1] - 1, device="cuda")
    try:
        for batch in torch.from_numpy(ids[:, :-1]).split(128):
            rows = net(batch.cuda(), skip, output_positions=positions if read_logits else positions[-1:])
            features.append((residual.pop() + update.pop()).cpu())
            if read_logits:
                logits.append(rows.cpu())
    finally:
        for handle in handles:
            handle.remove()
    return torch.cat(features), torch.cat(logits) if read_logits else None


def teacher_forcing(net, train, dev, short_skip):
    h_short, short = read_first_reader(net, dev[0], short_skip, read_logits=True)
    h_full, full = read_first_reader(net, dev[0], (), read_logits=True)
    if not torch.equal(h_short, h_full):
        raise RuntimeError("The first Reader output depends on the later route")
    roles = dev[1]
    closed, copied = roles == 6, roles == 3
    deep = torch.from_numpy(closed[..., None])
    scores = torch.where(deep, full, short).float()
    gold = torch.from_numpy(dev[0][:, cap.PREFIX:])
    correct = (scores.argmax(-1) == gold).numpy()
    token_ce = F.cross_entropy(scores.flatten(0, 1), gold.flatten(), reduction="none").reshape(roles.shape).numpy()

    train_h, _ = read_first_reader(net, train[0], short_skip)
    train_values, values = train[1] > 1, roles > 1
    x = train_h[train_values].float()
    y = h_short[values].float()
    mean, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-5)
    classifier = fit((x - mean) / scale, train[1][train_values])
    with torch.inference_mode():
        probe_scores = classifier(((y - mean) / scale).cuda()).flatten().cpu().numpy()
    return dict(h19_auc_closed_vs_copy=auc(probe_scores[roles[values] == 6], probe_scores[roles[values] == 3]),
                h19_equal_across_later_routes=True, exact=int(correct.all(1).sum()),
                copied=int(correct[copied].sum()), recalled=int(correct[closed].sum()),
                copied_ce=float(token_ce[copied].mean()), recalled_ce=float(token_ce[closed].mean()))


def analyze(weight, seed, db, train_data, dev):
    net = narrow_factory(1.0)("full36", seed)
    net.load_state_dict(load_file(str(weight)))
    net = net.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    skip_short22 = net.s.middle(14, start=1)
    offline = OfflineTemplate(net, skip_short22)
    verification = verify_decode(net, *dev, skip_short22)
    common = dict(entities=dyn.HELD_OUT, per_case=True)
    template21 = dyn.report_scores(net, db, "dev", (), dyn.template_plan, **common)
    template22 = dyn.report_scores(offline, db, "dev", (), dyn.template_plan, **common)
    total22 = dyn.report_scores(offline, db, "dev", skip_short22, **common)
    full = dyn.report_scores(net, db, "dev", (), **common)
    original, later = (np.asarray(x["exact_cases"]) for x in (template21, template22))
    return dict(weight=str(weight), short22_skips_1based=[i + 1 for i in skip_short22], verification=verification,
                template21=template21, template22=template22, fixed22=total22, full36=full,
                paired_template22_vs_21=dict(only22=int((later & ~original).sum()), only21=int((original & ~later).sum())),
                template22_teacher_forced=teacher_forcing(net, train_data, dev, skip_short22))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("weights", metavar="NAME=CHECKPOINT", nargs="+")
    p.add_argument("--seed", type=int, default=331)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    dyn.configure(40000, "mixrep", a.seed, "split")
    db = cap.fact_table(40000, a.seed)
    rng = np.random.default_rng([915308, a.seed])
    entities = rng.permutation(dyn.REPORT_POOL)[:2048]
    attrs = rng.random((len(entities), cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
    train = cap.make_report(db, entities, attrs, rng, "train")
    dev = dyn.report_cases(db, "dev", 256, dyn.HELD_OUT)
    results = {}
    for spec in a.weights:
        label, separator, weight = spec.partition("=")
        if not (label and separator and weight) or label in results:
            p.error(f"Expected a unique NAME=CHECKPOINT, got {spec!r}")
        row = results[label] = analyze(Path(weight), a.seed, db, train, dev)
        print(label, json.dumps({name: [row[name][key] for key in ("exact", "copied", "recalled")]
                                 for name in ("template21", "template22", "fixed22", "full36")}),
              row["template22_teacher_forced"], flush=True)
        write_json(a.out / "results.json", dict(protocol=__doc__, seed=a.seed, split="held-out dev", reports=256,
                   device=torch.cuda.get_device_name(), torch=torch.__version__, checkpoints=results))


if __name__ == "__main__":
    main()

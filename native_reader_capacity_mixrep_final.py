"""Final held-out comparison for one seed of the 12.8 Mbit mixrep line: fixed26 and fixed36 against the
dynamic 21/36 model with a locked directed selector.

Static baselines: each candidate (a mixrep mother milestone eXXXX.safetensors, or a fine-tune run directory
with done.json) is scored on dev held-out reports; the candidate with the most exact reports is the
opponent (ties keep the earlier candidate). Dynamic: the selector threshold is locked on dev held-out with
native_reader_capacity_timing.lock_cut (most exact reports among cuts with short fraction >= --min-short).
Everything is then scored once on the 256 test held-out reports (entities e % 10 == 9, never seen in
closed-book reports during training). Paired statistics use the same 256 test cases for every arm:
case counts, a 10,000-resample paired bootstrap 95% interval of the exact-rate gain, and a two-sided exact
McNemar (binomial) p-value on the discordant cases. Recalled = closed fields correct (6 per report),
copied = supplied values reproduced (2 per report).
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_selector import Probe
from native_reader_capacity_timing import lock_cut
from native_reader_pointer import write_json


def load(path, arm, seed):
    path = Path(path)
    weights = path if path.suffix == ".safetensors" else \
        path/f"step-{json.loads((path/'done.json').read_text())['step']}.safetensors"
    net = narrow_factory(1.)(arm, seed)
    net.load_state_dict(load_file(str(weights)))
    return net.to(device="cuda", dtype=torch.bfloat16).eval(), str(weights)


def brief(row):
    keys = ("exact", "recalled", "closed_total", "copied", "copied_total", "deep_fraction")
    return {k: row[k] for k in keys}


def paired(a, b, rng):
    """a, b: per-case exact booleans of the opponent and the dynamic arm."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    draws = rng.integers(len(a), size=(10000, len(a)))
    gain = (b[draws].mean(1)-a[draws].mean(1))
    n = only_a+only_b
    k = min(only_a, only_b)
    p = min(1., 2*sum(math.comb(n, i) for i in range(k+1))/2**n) if n else 1.
    return dict(opponent=int(a.sum()), dynamic=int(b.sum()), n=len(a), both=int((a & b).sum()),
                only_opponent=only_a, only_dynamic=only_b, gain=float(b.mean()-a.mean()),
                gain_95pct=[float(np.quantile(gain, .025)), float(np.quantile(gain, .975))], mcnemar_p=p)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--recipe36", choices=("ref", "split"), required=True)
    p.add_argument("--entities", type=int, default=40000)
    p.add_argument("--fixed26", nargs="+", required=True, help="candidates: milestones or fine-tune run dirs")
    p.add_argument("--fixed36", nargs="+", required=True)
    p.add_argument("--dynamic", type=Path, required=True, help="dynamic fine-tune run dir with a selector")
    p.add_argument("--selector-target", default="ce-gain")
    p.add_argument("--min-short", type=float, default=.78)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    dyn.configure(a.entities, "multicopy-mixrep", a.seed, a.recipe36)
    db = cap.fact_table(a.entities, a.seed)
    held = dyn.HELD_OUT
    score = lambda net, split, skip, **kw: dyn.report_scores(net, db, split, skip, entities=held, per_case=True, **kw)  # noqa: E731

    static, picks = {}, {}
    for arm, model_arm, skip in (("fixed26", "static26", cap.SHAPE.middle(10)), ("fixed36", "full36", ())):
        rows = []
        for candidate in getattr(a, arm):
            net, weights = load(candidate, model_arm, a.seed)
            dev = score(net, "dev", skip)
            rows.append(dict(candidate=candidate, weights=weights, dev=brief(dev), net=net))
            print(arm, candidate, "dev held-out", brief(dev), flush=True)
        best = max(range(len(rows)), key=lambda i: (rows[i]["dev"]["exact"], -i))
        test = score(rows[best]["net"], "test", skip)
        picks[arm] = test
        static[arm] = dict(candidates=[{k: v for k, v in r.items() if k != "net"} for r in rows],
                           pick=rows[best]["candidate"], test=brief(test))
        print(arm, "pick", rows[best]["candidate"], "test held-out", brief(test), flush=True)
        del rows

    selector_dir = "selector" if a.selector_target == "kl" else f"selector-{a.selector_target}"
    cut = lock_cut(a.dynamic, a.min_short, selector_dir=selector_dir)
    probe = Probe(cap.SHAPE.width).cuda().eval()
    probe.load_state_dict(load_file(str(a.dynamic/selector_dir/"probe.safetensors")))
    net, weights = load(a.dynamic, "full36", a.seed)
    reader_prefix = dyn.reader_prefix_from_run(a.dynamic)
    gen = dict(probe=lambda feature: probe(feature.float()), threshold=cut["threshold"])
    dynamic = score(net, "test", (), gen_kwargs=gen, reader_prefix=reader_prefix)
    template = score(net, "test", (), plan_fn=dyn.template_plan, reader_prefix=reader_prefix)
    print("dynamic cut", cut, "test held-out", brief(dynamic), "template", brief(template), flush=True)

    rng = np.random.default_rng(20261201)
    result = dict(
        protocol=__doc__, seed=a.seed, recipe36=a.recipe36, device=torch.cuda.get_device_name(),
        static=static,
        dynamic=dict(run=str(a.dynamic), weights=weights, cut=cut, reader_prefix=reader_prefix,
                     test=brief(dynamic), template_test=brief(template),
                     first_error_routes=dynamic.get("first_error_routes")),
        paired={arm: paired(picks[arm]["exact_cases"], dynamic["exact_cases"], rng) for arm in picks},
        cases={**{arm: dict(exact=picks[arm]["exact_cases"], recalled=picks[arm]["recalled_cases"]) for arm in picks},
               "dynamic": dict(exact=dynamic["exact_cases"], recalled=dynamic["recalled_cases"])})
    write_json(a.out, result)
    print("paired", json.dumps(result["paired"]), flush=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()

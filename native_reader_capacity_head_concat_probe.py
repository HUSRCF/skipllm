"""Check whether the last Writer's attention head outputs help separate report roles."""

import argparse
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


@torch.inference_mode()
def collect(net, ids, kinds):
    heads, normalized = [], []
    handles = [
        net.blocks[net.s.split - 1].out.register_forward_pre_hook(
            lambda _m, x: heads.append(x[0][:, cap.PREFIX - 1:].cpu())
        ),
        net.blocks[net.s.split].attn_norm.register_forward_hook(
            lambda _m, _x, y: normalized.append(y[:, cap.PREFIX - 1:].cpu())
        ),
    ]
    try:
        final_position = torch.tensor([ids.shape[1] - 2], device="cuda")
        for batch in torch.from_numpy(ids[:, :-1]).split(128):
            net(batch.cuda(), output_positions=final_position)
    finally:
        for hook in handles:
            hook.remove()
    select = kinds > 1
    return [torch.cat(values)[select].float() for values in (normalized, heads)], kinds[select]


def fit_mlp(x, roles):
    torch.manual_seed(4287)
    model = Probe(x.shape[-1], 192).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    x = x.cuda()
    y = torch.from_numpy(roles == 6).cuda().float()
    for step in range(1600):
        samples = torch.randint(len(x), (1024,), device="cuda")
        loss = F.binary_cross_entropy_with_logits(model(x[samples]).flatten(), y[samples])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt.param_groups[0]["lr"] = 3e-3 * (1. - step / 1600)
    return model.eval()


def evaluate(train, train_roles, dev, dev_roles):
    norm_mean, norm_scale = train.mean(0), train.std(0, unbiased=False).clamp_min(1e-5)
    x, y = (train - norm_mean) / norm_scale, (dev - norm_mean) / norm_scale
    results = {}
    for name, procedure in (("linear", fit), ("mlp192", fit_mlp)):
        model = procedure(x, train_roles)
        with torch.inference_mode():
            values = model(y.cuda()).flatten().cpu().numpy()
            fit_values = model(x.cuda()).flatten().cpu().numpy()
        results[name] = dict(auc=auc(values[dev_roles == 6], values[dev_roles == 3]),
                             fit_auc=auc(fit_values[train_roles == 6], fit_values[train_roles == 3]))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("checkpoints", metavar="NAME=SEED=PATH", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(1)
    results = {}
    for spec in a.checkpoints:
        name, seed, path = spec.split("=", 2)
        seed = int(seed)
        dyn.configure(40000, "mixrep", seed, "split")
        db = cap.fact_table(40000, seed)
        rng = np.random.default_rng([915308, seed])
        entities = rng.permutation(dyn.REPORT_POOL)[:2048]
        attrs = rng.random((len(entities), cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
        train = cap.make_report(db, entities, attrs, rng, "train")
        dev = dyn.report_cases(db, "dev", 256, dyn.HELD_OUT)
        net = narrow_factory(1.0)("full36", seed)
        net.load_state_dict(load_file(path))
        net = net.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
        x, training_roles = collect(net, *train)
        y, dev_roles = collect(net, *dev)
        results[name] = dict(weight=path, seed=seed, probes={
            name: evaluate(train_x, training_roles, dev_x, dev_roles)
            for name, train_x, dev_x in (("z18", x[0], y[0]), ("head18", x[1], y[1]),
                                         ("concat", torch.cat(x, 1), torch.cat(y, 1)))
        })
        print(name, results[name]["probes"], flush=True)
    write_json(a.out, dict(device=torch.cuda.get_device_name(), fit_reports=2048, dev_reports=256,
                           head18="Concatenated attention head outputs before layer 18 output projection",
                           z18="Existing normalized router input", checkpoints=results))


if __name__ == "__main__":
    main()

"""Train a supervised pre-Reader router with either a frozen or trainable Writer.

The readers and tied embedding stay frozen. The joint arm protects the existing
paths with template-routed LM training and full-depth fact replay. Both arms
balance the per-field BCE and start with extra weight on copying. Calibration
uses report-pool dev cases; all evaluations use held-out dev cases.
"""
import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_layer_probe import auc, collect
from native_reader_capacity_selector import Probe
from native_reader_dense_train import store_weights
from native_reader_pointer import write_json


def supervised_loss(net, probe, ids, kinds, copy_weight):
    x = torch.as_tensor(ids[:, :-1], device="cuda")
    gold = torch.as_tensor(ids[:, cap.PREFIX:], device="cuda")
    importance = torch.as_tensor(kinds, device="cuda")
    closed, copied = importance == 6, importance == 3
    positions = torch.arange(cap.PREFIX - 1, x.shape[1], device="cuda")
    deep = torch.zeros_like(x, dtype=torch.bool)
    deep[:, cap.PREFIX - 1:] = closed
    features = []
    hook = net.blocks[net.s.split].attn_norm.register_forward_hook(
        lambda _m, _i, out: features.append(out[:, cap.PREFIX - 1:])
    )
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(x, deep_positions=deep, output_positions=positions)
            ce = F.cross_entropy(logits.flatten(0, 1), gold.flatten(), reduction="none").view_as(importance)
            weights = torch.where(copied, 4., importance)
            lm = (ce * weights).sum() / weights.sum()
    finally:
        hook.remove()
    scores = probe(features[0].float()).squeeze(-1)
    bce = F.binary_cross_entropy_with_logits(scores, closed.float(), reduction="none")
    bce_closed, bce_copy = bce[closed].mean(), bce[copied].mean()
    router = ((2. - copy_weight) * bce_closed + copy_weight * bce_copy) / 2.
    router = router + .25 * bce[~(closed | copied)].mean()
    return lm + router, dict(copy_bce=bce_copy, closed_bce=bce_closed, copy_ce=ce[copied].mean(),
                             closed_ce=ce[closed].mean(), template_ce=lm)


@torch.inference_mode()
def trace_readers(net, reports):
    """Track the residual at the Writer boundary and the update by the first Reader."""
    ids, kinds = reports
    reader = net.s.split
    before, after, copied_ce = [], [], []
    hooks = [net.blocks[layer].attn_norm.register_forward_pre_hook(
        lambda _m, inputs, values=values: values.append(inputs[0][:, cap.PREFIX - 1:].float().cpu())
    ) for layer, values in ((reader, before), (reader + 1, after))]
    try:
        for start in range(0, len(ids), 128):
            block = slice(start, start + 128)
            x = torch.as_tensor(ids[block, :-1], device="cuda")
            gold = torch.as_tensor(ids[block, cap.PREFIX:], device="cuda")
            importance = torch.as_tensor(kinds[block], device="cuda")
            deep = torch.zeros_like(x, dtype=torch.bool)
            deep[:, cap.PREFIX - 1:] = importance == 6
            positions = torch.arange(cap.PREFIX - 1, x.shape[1], device="cuda")
            logits = net(x, deep_positions=deep, output_positions=positions)
            copied = importance == 3
            copied_ce.append(F.cross_entropy(logits[copied].float(), gold[copied]).item())
    finally:
        for hook in hooks:
            hook.remove()
    hidden = torch.cat(before)
    update = torch.cat(after) - hidden
    return (hidden, update), float(np.mean(copied_ce))


def relative_drift(current, source, kinds):
    readings = {}
    for name, mask in (("copy", kinds == 3), ("closed", kinds == 6)):
        readings[name] = {
            key: float((new[mask] - old[mask]).norm() / old[mask].norm().clamp_min(1e-8))
            for key, new, old in zip(("layer18", "update_18_to_19"), current, source)
        }
    return readings


@torch.inference_mode()
def evaluate(net, probe, db, seed, calibration, dev, source_trace, final):
    model = deepcopy(net).to(dtype=torch.bfloat16).eval()
    layer = model.s.split
    cal_scores, scores = [probe(collect(model, ids, (layer,))[layer].cuda().float()).cpu().numpy().reshape(kinds.shape)
                          for ids, kinds in (calibration, dev)]
    kinds = dev[1]
    closed, copied = kinds == 6, kinds == 3
    template_rate = float(np.mean(calibration[1] != 6))

    def at_rate(rate):
        threshold = float(np.quantile(cal_scores, rate))
        deep = scores > threshold
        return dict(cal_short=rate, threshold=threshold, tf_short=float((~deep).mean()),
                    tf_layers=21. + 15. * float(deep.mean()), closed_short=int((closed & ~deep).sum()),
                    copy_deep=int((copied & deep).sum()), syntax_deep=int((~(closed | copied) & deep).sum()),
                    exact_routes=int((closed == deep).all(axis=1).sum()))

    rates = (.75, .78, .80, .81, template_rate, .83, .85, .90) if final else (template_rate,)
    cuts = []
    for rate in rates:
        point = at_rate(rate)
        point["online"] = dyn.report_scores(model, db, "dev", (), entities=dyn.HELD_OUT,
                                             gen_kwargs=dict(probe=probe, threshold=point["threshold"]))
        point["online_layers"] = 21. + 15. * point["online"]["deep_fraction"]
        cuts.append(point)
    by_budget = [cut for cut in cuts if 1. - cut["online"]["deep_fraction"] >= .78]
    trace, ce = trace_readers(model, dev)
    template = dyn.report_scores(model, db, "dev", (), dyn.template_plan, entities=dyn.HELD_OUT)
    drill = cap.independent_recall(model, (), db, seed, "dev", "cuda")
    return dict(auc_closed_vs_copy=auc(scores[closed], scores[copied]),
                auc_closed_vs_other=auc(scores[closed], scores[~closed]),
                closed_total=int(closed.sum()), copied_total=int(copied.sum()), template_copy_ce=ce,
                template=template, drill=drill, cuts=cuts,
                best_budgeted=max(by_budget, key=lambda row: row["online"]["exact"], default=None),
                drift=relative_drift(trace, source_trace, kinds),
                curve=[at_rate(float(r)) for r in np.linspace(.5, .98, 97)] if final else [])


def run(a):
    torch.set_num_threads(1)
    dyn.configure(a.entities, "mixrep", a.seed, "split")
    db = cap.fact_table(a.entities, a.seed)
    calibration = dyn.report_cases(db, "dev", 512, dyn.REPORT_POOL)
    dev = dyn.report_cases(db, "dev", 256, dyn.HELD_OUT)
    net = narrow_factory(1.0)("full36", a.seed).cuda()
    source = load_file(str(a.checkpoint))
    net.load_state_dict(source)
    net.requires_grad_(False)
    if a.arm == "joint":
        net.blocks[:net.s.split].requires_grad_(True)
        net.bank_proj.requires_grad_(True)
    writer = {name: p for name, p in net.named_parameters() if p.requires_grad}
    torch.manual_seed(a.seed + 853)
    probe = Probe(net.s.width, 192).cuda()
    opt = torch.optim.AdamW([dict(params=probe.parameters(), lr=a.router_lr, name="router"),
                            dict(params=writer.values(), lr=a.writer_lr if writer else 0., name="writer")],
                           betas=(.9, .95), weight_decay=.01, fused=True)
    writer_lr, writer_clip = a.writer_lr if writer else 0., 1.
    copy_weight = 1.5
    source_trace, _ = trace_readers(deepcopy(net).to(dtype=torch.bfloat16).eval(), dev)
    a.out.mkdir(parents=True, exist_ok=False)
    write_json(a.out / "design.json", {**vars(a), "checkpoint": str(a.checkpoint), "out": str(a.out),
               "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
               "router_params": sum(p.numel() for p in probe.parameters()),
               "writer_params": sum(p.numel() for p in writer.values()), "replay_every": 4,
               "lr_warmup_steps": 48, "clip_writer_initial": writer_clip, "clip_router": 1.,
               "copy_early_weight": copy_weight, "closed_early_weight": 2. - copy_weight,
               "equal_weight_earliest_step": 384, "equal_weight_auc_closed_vs_copy": .90,
               "copy_guard_drop": 10, "copy_update_drift_clip_trigger": .25, "syntax_bce_weight": .25})
    curve = a.out / "curve.jsonl"
    start = time.monotonic()
    result = evaluate(net, probe, db, a.seed, calibration, dev, source_trace, False)
    source_copy = result["template"]["copied"]
    previous_copy_ce = result["template_copy_ce"]
    with curve.open("x") as log:
        log.write(json.dumps(dict(step=0, dev=result)) + "\n")
    print("step 0", "template", result["template"]["exact"], "copy", source_copy, flush=True)
    losses, norms = [], []
    for step in range(1, a.steps + 1):
        rng = np.random.default_rng([963407, a.seed, step])
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = a.router_lr * min(1., step / 48.)
        opt.param_groups[1]["lr"] = writer_lr * min(1., step / 48.)
        if step % 4 == 0:
            if writer:
                inputs, labels, select = dyn.replay_batch(db, rng, a.batch)
                x = torch.as_tensor(inputs, device="cuda")
                y = torch.as_tensor(labels, device="cuda")
                positions = torch.arange(x.shape[1], device="cuda")[select]
                cap.backward(net, (), x, y, positions, None, clip=False)
        else:
            entity = rng.choice(dyn.REPORT_POOL, a.batch)
            attrs = rng.random((a.batch, cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
            ids, kinds = cap.make_report(db, entity, attrs, rng, "train")
            loss, parts = supervised_loss(net, probe, ids, kinds, copy_weight)
            loss.backward()
            losses.append({key: value.detach() for key, value in parts.items()})
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.)
        if writer:
            norms.append(torch.nn.utils.clip_grad_norm_(writer.values(), writer_clip).detach())
        opt.step()
        if step % a.eval_every and step not in (384, a.steps):
            continue

        result = evaluate(net, probe, db, a.seed, calibration, dev, source_trace, step == a.steps)
        grad = torch.stack(norms).cpu().numpy() if norms else np.empty(0)
        tick = dict(step=step, elapsed=time.monotonic() - start, dev=result, copy_bce_weight=copy_weight,
                    closed_bce_weight=2. - copy_weight, writer_lr=writer_lr, writer_clip=writer_clip,
                    train={key: float(torch.stack([row[key] for row in losses]).mean()) for key in losses[0]} if losses else {},
                    writer_grad=dict(p50=float(np.median(grad)), maximum=float(grad.max()),
                                     clipped_fraction=float((grad > writer_clip).mean())) if len(grad) else None)
        if step >= 384 and result["auc_closed_vs_copy"] >= .90:
            copy_weight = 1.
        if writer and 384 <= step < a.steps:
            copy_dropped = result["template"]["copied"] < source_copy - 10
            copy_stalled = result["template_copy_ce"] >= previous_copy_ce
            drift = result["drift"]["copy"]["update_18_to_19"]
            if (copy_dropped or copy_stalled) and drift > .25 and writer_clip > .5:
                writer_clip = .5
            elif copy_dropped:
                writer_lr = min(writer_lr, 1e-5)
        previous_copy_ce = result["template_copy_ce"]
        tick.update(next_writer_lr=writer_lr, next_writer_clip=writer_clip, next_copy_bce_weight=copy_weight)
        with curve.open("a") as log:
            log.write(json.dumps(tick) + "\n")
        matched = min(result["cuts"], key=lambda row: abs(row["cal_short"] - 27 / 33))
        print("step", step, "auc", round(result["auc_closed_vs_copy"], 5),
              "template", result["template"]["exact"], "copy", result["template"]["copied"],
              "online", matched["online"]["exact"], "next_writer_lr", writer_lr,
              "next_writer_clip", writer_clip, flush=True)
        losses, norms = [], []

    changed = [name for name, param in net.state_dict().items()
               if not torch.equal(param.cpu(), source[name].to(dtype=param.dtype))]
    if set(changed) - writer.keys() or (writer and not changed):
        raise RuntimeError("Unexpected backbone parameters changed during router warm-up")
    store_weights(net, a.out / "model.safetensors")
    save_file({key: value.detach().cpu().contiguous() for key, value in probe.state_dict().items()},
              str(a.out / "probe.safetensors"))
    write_json(a.out / "done.json", {**tick, "backbone_tensors_changed": len(changed)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm", choices=("joint", "frozen"), required=True)
    p.add_argument("--seed", type=int, default=331)
    p.add_argument("--entities", type=int, default=40000)
    p.add_argument("--steps", type=int, default=768)
    p.add_argument("--eval-every", type=int, default=192)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--router-lr", type=float, default=3e-4)
    p.add_argument("--writer-lr", type=float, default=3e-5)
    a = p.parse_args()
    if min(a.steps, a.eval_every, a.batch) <= 0 or not all(
        math.isfinite(lr) and lr > 0 for lr in (a.router_lr, a.writer_lr)
    ):
        p.error("Steps, evaluation interval, batch size and both learning rates must be positive")
    run(a)

"""Continue a report checkpoint with random closed-book slots assigned to the short path."""

import argparse
import json
import math
import os
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

import native_reader_capacity as cap
import native_reader_capacity_dynamic as dyn
from native_reader_capacity_ffn import narrow_factory
from native_reader_dense_train import store_weights
from native_reader_model import rotate
from native_reader_pointer import write_json


def force_short(roles, rate, rng):
    closed = np.flatnonzero(roles.ravel() == 6)
    forced = np.zeros_like(roles, dtype=bool)
    forced.flat[rng.choice(closed, round(rate * len(closed)), replace=False)] = True
    return forced


def fixed_plan(dev_roles, forced):
    offset = 0

    def plan(roles, limit):
        nonlocal offset
        take = slice(offset, offset + len(roles))
        if not np.array_equal(roles, dev_roles[take]):
            raise RuntimeError("The paired report order changed")
        result = dyn.template_plan(roles, limit)
        result[:, :roles.shape[1]] |= forced[take]
        offset += len(roles)
        return result

    return plan


@contextmanager
def writer_attention(net):
    block = net.blocks[net.s.split - 1]
    projections = {}
    handles = [module.register_forward_hook(lambda _m, _x, y, k=name: projections.__setitem__(k, y))
               for name, module in (("q", block.q), ("kv", block.kv))]
    try:
        yield projections
    finally:
        for handle in handles:
            handle.remove()


def region_mass(net, projection, slots):
    """Average over heads before comparing the two checkpoints."""
    b, length, _ = projection["q"].shape
    s = net.s
    q = projection["q"].reshape(b, length, s.heads, s.dim).transpose(1, 2)
    k = projection["kv"].chunk(2, dim=-1)[0].reshape(b, length, s.kv_heads, s.dim).transpose(1, 2)
    cos, sin = net.cos[:length].to(q.dtype), net.sin[:length].to(q.dtype)
    row, output_position = slots.unbind(1)
    query_position = output_position + cap.PREFIX - 1
    q = rotate(q, cos, sin)[row, :, query_position]
    k = rotate(k, cos, sin)[row].repeat_interleave(s.heads // s.kv_heads, dim=1)
    scores = (q.float().unsqueeze(2) @ k.float().transpose(-1, -2)).squeeze(2) / math.sqrt(s.dim)
    mask = torch.arange(length, device=scores.device)[None, :] <= query_position[:, None]
    mass = scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(-1).mean(1)
    attr = 5 + 2 * (output_position // 4)
    pair = mass.gather(1, torch.stack((attr, attr + 1), dim=1)).sum(1)
    entity = mass[:, 2:4].sum(1)
    groups = torch.stack((entity, pair, 1. - entity - pair), dim=1).clamp_min(1e-7)
    return groups / groups.sum(1, keepdim=True)


@torch.no_grad()
def teacher_regions(teacher, ids, positions, slots):
    with writer_attention(teacher) as target:
        teacher(ids, teacher.s.middle(15), output_positions=positions[-1:])
    return region_mass(teacher, target, slots)


def report_loss(model, net, teacher, ids, kinds, forced, aux_weight):
    x = torch.as_tensor(ids[:, :-1], device="cuda")
    y = torch.as_tensor(ids[:, cap.PREFIX:], device="cuda")
    pos = torch.arange(cap.PREFIX - 1, x.shape[1], device="cuda")
    roles = torch.as_tensor(kinds, device="cuda")
    deep = torch.zeros_like(x, dtype=torch.bool)
    deep[:, cap.PREFIX - 1:] = torch.as_tensor((kinds == 6) & ~forced, device="cuda")
    with writer_attention(net) as qk, torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x, deep_positions=deep, output_positions=pos)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(roles)
        weights = torch.where(roles == 3, 4., roles)
        lm = (ce * weights).sum() / weights.sum()

    aux = lm.new_zeros(())
    if aux_weight and forced.any():
        slots = torch.as_tensor(np.argwhere(forced), device="cuda")
        target = teacher_regions(teacher, x, pos, slots)
        student = region_mass(net, qk, slots)
        aux = F.kl_div(student.log(), target, reduction="batchmean")
    return lm + aux_weight * aux, lm.detach(), aux.detach()


@torch.inference_mode()
def diagnose(net, dev, forced):
    totals = {name: dict(correct=0, count=0, ce_sum=0.) for name in ("forced_closed", "deep_closed", "copy", "format")}
    regions, copy_kl, copy_full = [], [], []
    for offset in range(0, len(dev[0]), 64):
        take = slice(offset, offset + 64)
        ids, kinds, force = dev[0][take], dev[1][take], forced[take]
        x = torch.as_tensor(ids[:, :-1], device="cuda")
        y = torch.as_tensor(ids[:, cap.PREFIX:], device="cuda")
        positions = torch.arange(cap.PREFIX - 1, x.shape[1], device="cuda")
        with writer_attention(net) as shadow:
            short = net(x, net.s.middle(15), output_positions=positions).float()
        full = net(x, output_positions=positions).float()
        deep = (kinds == 6) & ~force
        routed = torch.where(torch.as_tensor(deep[..., None], device="cuda"), full, short)
        correct = routed.argmax(-1) == y
        ce = F.cross_entropy(routed.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        for name, mask in (("forced_closed", force), ("deep_closed", deep), ("copy", kinds == 3), ("format", kinds == 1)):
            selected = torch.as_tensor(mask, device="cuda")
            totals[name]["correct"] += int(correct[selected].sum())
            totals[name]["count"] += int(mask.sum())
            totals[name]["ce_sum"] += float(ce[selected].sum())
        copied = torch.as_tensor(kinds == 3, device="cuda")
        p, q = full[copied].log_softmax(-1), short[copied].log_softmax(-1)
        copy_kl.append((p.exp() * (p - q)).sum(-1).cpu())
        copy_full.append(F.cross_entropy(full[copied], y[copied], reduction="none").cpu())
        if force.any():
            slots = torch.as_tensor(np.argwhere(force), device="cuda")
            regions.append(region_mass(net, shadow, slots).cpu())
    for v in totals.values():
        v["ce"] = v.pop("ce_sum") / v["count"]
    return dict(token_metrics=totals, copy_kl_full_to_short=float(torch.cat(copy_kl).mean()),
                copy_ce_full=float(torch.cat(copy_full).mean()),
                forced_closed_attention=torch.cat(regions).mean(0).tolist())


def load_net(path, seed, dtype):
    net = narrow_factory(1.0)("full36", seed)
    net.load_state_dict(load_file(str(path)))
    return net.to(device="cuda", dtype=dtype)


def evaluate(net, db, dev, forced, by_case):
    ev = deepcopy(net).to(dtype=torch.bfloat16).eval()
    common = dict(entities=dyn.HELD_OUT, per_case=by_case)
    return dict(template=dyn.report_scores(ev, db, "dev", (), dyn.template_plan, **common),
                misrouted=dyn.report_scores(ev, db, "dev", (), fixed_plan(dev[1], forced), **common),
                **diagnose(ev, dev, forced))


def train(a, rank, world):
    dyn.configure(40000, "mixrep", a.seed, "split")
    db = cap.fact_table(40000, a.seed)
    dev = dyn.report_cases(db, "dev", 256, dyn.HELD_OUT)
    eval_mask = force_short(dev[1], .10, np.random.default_rng([916402, a.seed]))
    net = load_net(a.checkpoint, a.seed, torch.float32)
    model = DistributedDataParallel(net, device_ids=[torch.cuda.current_device()], broadcast_buffers=False) if world > 1 else net
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .95), weight_decay=.01, fused=True)
    teacher = load_net(a.teacher, 147, torch.bfloat16).eval().requires_grad_(False) if rank == 0 or a.attention_weight else None
    checkpoints = set(a.checkpoints) | {0, a.steps}
    group_size = world * a.batch
    shard = slice(rank * a.batch, (rank + 1) * a.batch)
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=False)
        design = {**vars(a), "checkpoint": str(a.checkpoint), "teacher": str(a.teacher), "out": str(a.out),
                  "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
                  "world": world, "global_batch": group_size, "fact_replay_every": 4,
                  "schedule": "48-step warmup, cosine to 1%",
                  "attention_groups": ["entity HI/LO", "matching prompt attribute/value pair", "rest"],
                  "attention_reference": "147 attention conditioned on the same literal 331 report prefixes",
                  "eval_forced_closed": int(eval_mask.sum()), "eval_closed_total": int((dev[1] == 6).sum())}
        write_json(a.out / "design.json", design)
        write_json(a.out / "ref147-on-331-dev.json", diagnose(teacher, dev, eval_mask))

    def record(step):
        if rank == 0:
            dev_score = evaluate(net, db, dev, eval_mask, step in (0, a.steps))
            if step:
                store_weights(net, a.out / f"step-{step}.safetensors")
            row = dict(step=step, elapsed=time.monotonic() - start, boxes=dev_score,
                       report_examples=(step - step // 4) * group_size,
                       replay_examples=(step // 4) * group_size,
                       training_closed_forced=(step - step // 4) * world * round(a.rate * a.batch * cap.RECALL_POSITIONS))
            with (a.out / "curve.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            print(f"step={step} elapsed={row['elapsed']:.1f} exact={dev_score['template']['exact']} "
                  f"misrouted={dev_score['misrouted']['exact']} copied={dev_score['template']['copied']} "
                  f"forced_closed={dev_score['token_metrics']['forced_closed']['correct']}/{int(eval_mask.sum())}", flush=True)
            if step == a.steps:
                write_json(a.out / "done.json", row)
        if world > 1:
            dist.barrier()

    start = time.monotonic()
    record(0)
    for step in range(1, a.steps + 1):
        rng = np.random.default_rng([963407, a.seed, step])
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = a.lr * min(1., step / 48) * (.01 + .99 * (1 + math.cos(math.pi * step / a.steps)) / 2)
        if step % 4 == 0:
            ids, labels, select = dyn.replay_batch(db, rng, group_size)
            x = torch.as_tensor(ids[shard], device="cuda")
            y = torch.as_tensor(labels[shard], device="cuda")
            positions = torch.arange(x.shape[1], device="cuda")[select]
            loss = cap.backward(model, (), x, y, positions, None, clip=False).detach()
            lm, aux = loss, loss.new_zeros(())
        else:
            entities = rng.choice(dyn.REPORT_POOL, group_size, replace=False)
            attrs = rng.random((group_size, cap.ATTRIBUTES)).argsort(1)[:, :cap.REPORT_FIELDS]
            ids, roles = cap.make_report(db, entities, attrs, rng, "train")
            forced = force_short(roles[shard], a.rate, np.random.default_rng([916401, a.seed, step, rank]))
            loss, lm, aux = report_loss(model, net, teacher, ids[shard], roles[shard], forced, a.attention_weight)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        if rank == 0 and step % 255 == 0:
            print(f"train step={step} elapsed={time.monotonic() - start:.1f} lm={lm.item():.4f} attn={aux.item():.4f}", flush=True)
        if step in checkpoints:
            record(step)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--seed", type=int, default=331)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--attention-weight", type=float, default=0.)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--checkpoints", type=int, nargs="+", default=(512, 1024, 2048))
    p.add_argument("--batch", type=int, default=128, help="Reports per device")
    p.add_argument("--lr", type=float, default=3e-5)
    a = p.parse_args()
    if not 0 <= a.rate <= 1 or not math.isfinite(a.attention_weight) or a.attention_weight < 0:
        p.error("Invalid closed-book misroute rate or attention coefficient")
    if min(a.steps, a.batch) <= 0 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Batch, steps and LR must be positive")
    torch.set_num_threads(1)
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        train(a, rank, world)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()

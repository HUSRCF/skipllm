"""Online Qwen3.5 distillation with one Writer and shared short/deep Readers."""

import argparse
import hashlib
import inspect
import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_kernels

from native_reader_qwen35 import Qwen35ReaderLM


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def grouped_log_probs(logits, indices):
    total = logits.logsumexp(-1)
    top = logits.gather(1, indices) - total[:, None]
    tail = torch.log1p(-top.exp().sum(1).clamp(max=1 - 1e-7))
    return torch.cat((top, tail[:, None]), dim=1), total


def student_terms(h, weight, ids, teacher_logp, gold, reverse_kl, teacher_forward=False):
    logits = F.linear(h, weight).float()
    logp, total = grouped_log_probs(logits, ids)
    ce = total - logits.gather(1, gold[:, None]).squeeze(1)
    source, target = (logp, teacher_logp) if reverse_kl else (teacher_logp, logp)
    kl = (source.exp() * (source - target)).sum(-1)
    if teacher_forward:
        expected = (teacher_logp.exp() * (teacher_logp - logp.detach())).sum(-1)
        return ce, kl, expected
    return ce, kl


def token_terms(features, teacher_hidden, teacher_weight, student_weight, gold, *, topk, chunk,
                reverse_kl, training, vocab_checkpoint=True, compiled_terms=None, teacher_forward=False):
    ce = [[] for _ in features]
    kl = [[] for _ in features]
    expected = [[] for _ in features] if teacher_forward else None
    weights, teacher_ce = [], []
    terms = compiled_terms if training and compiled_terms is not None else student_terms
    for offset in range(0, gold.numel(), chunk):
        sl = slice(offset, offset + chunk)
        with torch.no_grad():
            logits = F.linear(teacher_hidden[sl], teacher_weight).float()
            indices = logits.topk(topk, sorted=False).indices
            targets, norm = grouped_log_probs(logits, indices)
            weights.append((-targets[:, -1].expm1()).mean())
            teacher_ce.append(norm - logits.gather(1, gold[sl, None]).squeeze(1))
            del logits
        for i, state in enumerate(features):
            args = (state[sl], student_weight, indices, targets, gold[sl], reverse_kl, teacher_forward)
            result = (checkpoint(terms, *args, use_reentrant=False)
                      if training and vocab_checkpoint else terms(*args))
            loss, divergence = result[:2]
            ce[i].append(loss)
            kl[i].append(divergence)
            if expected is not None:
                expected[i].append(result[2])
    return ([torch.cat(row) for row in ce], [torch.cat(row) for row in kl],
            torch.cat(teacher_ce).mean(), torch.stack(weights).mean(),
            [torch.cat(row) for row in expected] if expected is not None else None)


class Student(nn.Module):
    def __init__(self, teacher, arm, *, route_writer_grad=False):
        super().__init__()
        self.reader = Qwen35ReaderLM(teacher, static_depth=18 if arm == "static18" else None)
        self.route_writer_grad = route_writer_grad
        self.route = None
        if arm == "dynamic":
            width = teacher.config.hidden_size
            self.route = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))

    def forward(self, ids, *, dual):
        deep, short, writer = self.reader(ids, dual=dual)
        features = writer if self.route_writer_grad else writer.detach()
        scores = self.route(features).squeeze(-1) if self.route is not None else None
        return deep, short, scores

    @torch.inference_mode()
    def decode(self, ids, cache, start, threshold):
        state = self.reader.write(ids, cache=cache, start=start)
        if threshold is not None and (self.route is None or ids.shape[0] != 1):
            raise ValueError("Online routing uses a dynamic student and batch size one")
        short = threshold is not None and self.route(state[0][:, -1]).item() <= threshold
        return self.reader.logits(self.reader.read(*state, short=short)[:, -1:]), short


class Batches:
    def __init__(self, data, row_length, split):
        self.rows = np.memmap(data / split["file"], dtype="<u4", mode="r", shape=(split["rows"], row_length))
        self.epoch = None

    def train(self, index, batch, world, rank, device):
        stride = batch * world
        epoch, part = divmod(index, len(self.rows) // stride)
        if self.epoch != epoch:
            self.order = np.random.default_rng([64944, epoch]).permutation(len(self.rows))
            self.epoch = epoch
        start = part * stride + rank * batch
        return torch.as_tensor(self.rows[self.order[start:start + batch]].astype(np.int64), device=device)


def route_objective(scores, ce, expected, deep_rate):
    scores = scores.flatten().float()
    if expected is None:
        delta = (ce[1] - ce[0]).detach().clamp_min(0)
        return F.smooth_l1_loss(scores, delta), delta
    delta = (expected[1] - expected[0]).detach().float()
    threshold = torch.quantile(delta, 1 - deep_rate)
    weight = (delta - threshold).abs()
    labels = (delta > threshold).float()
    losses = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    return (losses * weight).mean() / weight.mean().clamp_min(1e-6), delta


def loss_batch(student, model, teacher, tokens, a, short_weight, *, training, dual):
    inputs = tokens[:, :-1]
    gold = tokens[:, 1:].reshape(-1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            reference = teacher(inputs, use_cache=False).last_hidden_state.flatten(0, 1)
        deep, short, scores = student(inputs, dual=dual)
        features = (deep,) if short is None else (deep, short)
        teacher_boundary = short is not None and getattr(a, "route_objective", "ce") == "teacher-boundary"
        ce, kl, teacher_ce, coverage, expected = token_terms(
            [value.flatten(0, 1) for value in features], reference, teacher.embed_tokens.weight,
            model.reader.embed.weight, gold, topk=a.topk, chunk=a.chunk,
            reverse_kl=a.kl_direction == "student-teacher", training=training,
            vocab_checkpoint=getattr(a, "vocab_checkpoint", True), compiled_terms=getattr(a, "compiled_terms", None),
            teacher_forward=teacher_boundary)
        result = dict(deep_ce=ce[0].mean(), deep_kl=kl[0].mean(), teacher_ce=teacher_ce, teacher_topk_mass=coverage)
        loss = .3 * result["deep_ce"] + .7 * result["deep_kl"]
        delta = None
        if short is not None:
            route_loss, delta = route_objective(scores, ce, expected, getattr(a, "route_deep_rate", .31))
            result.update(short_ce=ce[1].mean(), short_kl=kl[1].mean(), route_loss=route_loss)
            loss = loss + short_weight * (.3 * result["short_ce"] + .7 * result["short_kl"]) + .05 * result["route_loss"]
        elif scores is not None:
            loss = loss + 0. * scores.mean()
    return loss, result, scores, delta


def average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - .5 * counts)[inverse]


@torch.inference_mode()
def validate(model, teacher, dev, a, device):
    model.eval()
    values, predicted, actual = [], [], []
    selected = np.linspace(0, len(dev.rows) - 1, a.dev_rows, dtype=np.int64)
    for index in range(0, a.dev_rows, a.batch):
        rows = torch.as_tensor(dev.rows[selected[index:index + a.batch]].astype(np.int64), device=device)
        _, metrics, scores, delta = loss_batch(model, model, teacher, rows, a, .25, training=False,
                                               dual=a.arm == "dynamic")
        values.append({k: v.item() for k, v in metrics.items()})
        if delta is not None:
            predicted.append(scores.float().flatten().cpu().numpy())
            actual.append(delta.cpu().numpy())
    summary = {k: float(np.mean([row[k] for row in values])) for k in values[0]}
    if actual:
        x, y = np.concatenate(predicted), np.concatenate(actual)
        rx, ry = average_ranks(x), average_ranks(y)
        measured = float(np.corrcoef(rx, ry)[0, 1]) if rx.std() and ry.std() else None
        k = max(1, len(x) // 4)
        expected = np.argsort(y, kind="stable")[-k:]
        found = np.argsort(x, kind="stable")[-k:]
        summary.update(route_spearman=measured,
                       route_top25_recall=float(np.intersect1d(expected, found).size / k))
    model.train()
    return summary


def save(path, model, optimizer, step, design):
    temp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step, design=design), temp)
    temp.replace(path)


def configure_delta_kernel(teacher, mode):
    blocks = [layer.linear_attn for layer in teacher.layers if hasattr(layer, "linear_attn")]
    chunk = inspect.unwrap(qwen_kernels.torch_chunk_gated_delta_rule)
    recurrent = inspect.unwrap(qwen_kernels.torch_recurrent_gated_delta_rule)
    if hasattr(blocks[0], "chunk_gated_delta_rule"):
        if mode == "torch":
            for block in blocks:
                block.chunk_gated_delta_rule = chunk
                block.recurrent_gated_delta_rule = recurrent
        return blocks[0].chunk_gated_delta_rule.__module__

    # Newer Transformers dispatches through functions, not attributes on the block.
    if mode == "native":
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        except ImportError:
            pass
        else:
            chunk, recurrent = chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    qwen_kernels.torch_chunk_gated_delta_rule = chunk
    qwen_kernels.torch_recurrent_gated_delta_rule = recurrent
    return chunk.__module__


def short_path_weight(step, args):
    warm = min(max(step - args.deep_warmup, 0) / args.short_ramp, 1.)
    decay = 0.
    if args.short_decay_fraction:
        duration = args.steps * args.short_decay_fraction
        decay = max(0., (step - (args.steps - duration)) / duration)
    return .25 * warm * (1 - decay * (1 - args.short_final_scale))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("dynamic", "static18"), required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seconds", type=int, default=25200)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--deep-warmup", type=int, default=50)
    p.add_argument("--short-ramp", type=int, default=100)
    p.add_argument("--short-decay-fraction", type=float, default=0.)
    p.add_argument("--short-final-scale", type=float, default=.5)
    p.add_argument("--route-objective", choices=("ce", "teacher-boundary"), default="ce")
    p.add_argument("--route-deep-rate", type=float, default=.31)
    p.add_argument("--route-writer-grad", action="store_true")
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--vocab-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-vocab", action="store_true")
    p.add_argument("--kl-direction", choices=("student-teacher", "teacher-student"), default="student-teacher")
    p.add_argument("--delta-kernel", choices=("native", "torch"), default="native")
    p.add_argument("--dev-rows", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    a = p.parse_args()
    if min(a.batch, a.accumulate, a.steps, a.seconds, a.chunk, a.topk, a.short_ramp, a.dev_rows,
           a.eval_every, a.save_every, a.log_every) <= 0 or a.deep_warmup < 0:
        p.error("Batch, steps, duration and evaluation settings must be positive")
    if not 0 <= a.short_decay_fraction < 1 or not 0 < a.short_final_scale <= 1 or not 0 < a.route_deep_rate < 1:
        p.error("Invalid short-path or routing budget")

    torch.set_num_threads(1)
    torch.manual_seed(3417)
    if a.compile_vocab:
        a.compiled_terms = torch.compile(student_terms, fullgraph=True, dynamic=False)
    rank, local, world = (int(os.environ.get(k, default)) for k, default in
                          (("RANK", 0), ("LOCAL_RANK", 0), ("WORLD_SIZE", 1)))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    config = (a.model / "config.json").read_bytes()
    manifest_bytes = (a.data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    context = manifest["context"]
    train, dev = (Batches(a.data, manifest["row_length"], manifest["splits"][part]) for part in ("train", "dev"))
    if len(train.rows) < a.batch * world or a.dev_rows > len(dev.rows):
        raise ValueError("The packed data is smaller than the requested batch or development sample")
    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    teacher = source.model.language_model.requires_grad_(False)
    kernel = configure_delta_kernel(teacher, a.delta_kernel)
    model = Student(teacher, a.arm, route_writer_grad=a.route_writer_grad)
    model = model.requires_grad_(True).to(device=device, dtype=torch.float32).train()
    teacher.to(device)
    del source
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(.9, .95), fused=True)
    design = dict(arm=a.arm, model=str(a.model), config_sha256=hashlib.sha256(config).hexdigest(),
                  data_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(), context=context, world=world,
                  batch=a.batch, accumulate=a.accumulate, topk=a.topk, chunk=a.chunk, lr=a.lr,
                  deep_warmup=a.deep_warmup, short_ramp=a.short_ramp, kl_direction=a.kl_direction,
                  gdn_kernel=kernel, reader_sources=model.reader.reader_sources, torch=str(torch.__version__),
                  hip=torch.version.hip, device=torch.cuda.get_device_name(device),
                  params=sum(p.numel() for p in model.parameters()))
    if not a.vocab_checkpoint:
        design["vocab_checkpoint"] = False
    if a.compile_vocab:
        design["compile_vocab"] = True
    if a.route_writer_grad:
        design["route_writer_grad"] = True
    if a.route_objective != "ce":
        design.update(route_objective=a.route_objective, route_deep_rate=a.route_deep_rate)
    if a.short_decay_fraction:
        design.update(short_decay_fraction=a.short_decay_fraction, short_final_scale=a.short_final_scale, steps=a.steps)
    resume = a.out / "resume.pt"
    start = 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["design"] != design:
            raise ValueError("The saved pilot configuration differs")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    student = model
    if world > 1:
        from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

        student = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False,
                                          gradient_as_bucket_view=True)
        student.register_comm_hook(state=None, hook=bf16_compress_hook)
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        if start == 0:
            write_json(a.out / "dev-step-0.json", validate(model, teacher, dev, a, device))
        print("ready", json.dumps(design), flush=True)
    if world > 1:
        dist.barrier()
    tick = time.monotonic()
    step = start
    for step in range(start + 1, a.steps + 1):
        short_weight = short_path_weight(step, a) if a.arm == "dynamic" else 0.
        dual = short_weight > 0.
        opt.param_groups[0]["lr"] = a.lr * min(step / 50, 1.)
        opt.zero_grad(set_to_none=True)
        for micro in range(a.accumulate):
            rows = train.train((step - 1) * a.accumulate + micro, a.batch, world, rank, device)
            sync = student.no_sync() if world > 1 and micro + 1 < a.accumulate else nullcontext()
            with sync:
                loss, metrics, _, _ = loss_batch(student, model, teacher, rows, a, short_weight,
                                                 training=True, dual=dual)
                (loss / a.accumulate).backward()
        grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        if not ((grad > 0) & torch.isfinite(grad)).item():
            raise FloatingPointError(f"Zero or non-finite gradients at step {step}")
        opt.step()
        if step == start + 1 or step % a.log_every == 0:
            if rank == 0:
                wall = time.monotonic() - tick
                row = dict(step=step, wall=wall, short_weight=short_weight, loss=loss.item(), grad_norm=grad.item(),
                           tokens=step * a.accumulate * a.batch * world * context,
                           tokens_per_second=(step-start)*a.accumulate*a.batch*world*context/wall,
                           memory_gib=torch.cuda.max_memory_reserved() / 2**30,
                           **{k: v.item() for k, v in metrics.items()})
                with (a.out / "curve.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
        if step % a.eval_every == 0 or step % a.save_every == 0:
            if rank == 0:
                if step % a.save_every == 0:
                    save(resume, model, opt, step, design)
                if step % a.eval_every == 0:
                    write_json(a.out / f"dev-step-{step}.json", validate(model, teacher, dev, a, device))
            if world > 1:
                dist.barrier()
        stop = torch.as_tensor(time.monotonic() - tick >= a.seconds, device=device, dtype=torch.int32)
        if world > 1:
            dist.broadcast(stop, src=0)
        if stop.item():
            break
    if rank == 0:
        save(resume, model, opt, step, design)
        write_json(a.out / "done.json", dict(step=step, tokens=step*a.accumulate*a.batch*world*context,
                                             wall=time.monotonic()-tick, dev=validate(model, teacher, dev, a, device)))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

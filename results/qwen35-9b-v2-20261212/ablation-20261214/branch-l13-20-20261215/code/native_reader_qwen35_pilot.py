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
from torch.optim.adamw import adamw
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen_kernels

from native_reader_qwen35 import Qwen35ReaderLM


def adamw_decay_groups(parameters, weight_decay):
    """Keep affine and recurrence parameters out of AdamW weight decay."""
    decay, no_decay = [], []
    for parameter in parameters:
        if parameter.requires_grad:
            (decay if parameter.ndim >= 2 else no_decay).append(parameter)
    return [
        {"params": group, "weight_decay": rate}
        for group, rate in ((decay, weight_decay), (no_decay, 0.0)) if group
    ]


def load_fp32_master_state_dict(optimizer, state_dict, *, offload_cpu=False):
    """Restore parameter groups without letting Optimizer cast FP32 state to replica dtype."""
    torch.optim.Optimizer.load_state_dict(optimizer, {**state_dict, "state": {}})
    saved_states = state_dict["state"]
    for saved_group, group in zip(state_dict["param_groups"], optimizer.param_groups, strict=True):
        for index, parameter in zip(saved_group["params"], group["params"], strict=True):
            if index not in saved_states:
                continue
            device = torch.device("cpu") if offload_cpu else parameter.device
            optimizer.state[parameter] = {
                name: value.detach().to(device=device, dtype=torch.float32, copy=True)
                if torch.is_tensor(value) else value
                for name, value in saved_states[index].items()
            }


class FP32MasterAdamW(torch.optim.Optimizer):
    """Update only the owning ZeRO rank's FP32 master from the BF16 replica's gradient."""

    def __init__(self, params, lr, betas, weight_decay=.01, eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps))

    def load_state_dict(self, state_dict):
        load_fp32_master_state_dict(self, state_dict)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            replicas = [p for p in group["params"] if p.grad is not None]
            states = [self.state[p] for p in replicas]
            for p, state in zip(replicas, states, strict=True):
                if not state:
                    state.update(master=p.float(), exp_avg=torch.zeros_like(p, dtype=torch.float32),
                                 exp_avg_sq=torch.zeros_like(p, dtype=torch.float32),
                                 step=torch.zeros((), device=p.device, dtype=torch.float32))
                elif state["step"].device != p.device:
                    # ZeRO restores scalar state on CPU; fused AdamW reads it on the parameter device.
                    for name, value in state.items():
                        state[name] = value.to(device=p.device, non_blocking=True)
            masters = [state["master"] for state in states]
            if masters:
                adamw(masters, [p.grad.float() for p in replicas], [s["exp_avg"] for s in states],
                      [s["exp_avg_sq"] for s in states], [], [s["step"] for s in states], fused=True,
                      amsgrad=False, beta1=group["betas"][0], beta2=group["betas"][1], lr=group["lr"],
                      weight_decay=group["weight_decay"], eps=group["eps"], maximize=False)
                torch._foreach_copy_(replicas, masters)


def clip_bf16_grad_norm(parameters, max_norm):
    params = [p for p in parameters if p.grad is not None]
    norms = torch._foreach_norm([p.grad for p in params], 2., dtype=torch.float32)
    grad_norm = torch.linalg.vector_norm(torch.stack(norms))
    torch.nn.utils.clip_grads_with_norm_(params, max_norm, grad_norm)
    return grad_norm


def load_text_teacher(path):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    config = Qwen3_5TextConfig.from_pretrained(path, local_files_only=True)
    teacher, report = Qwen3_5TextModel.from_pretrained(
        path, config=config, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        key_mapping={r"^model\.language_model\.": ""}, output_loading_info=True)
    if report["missing_keys"] or report["mismatched_keys"]:
        raise ValueError(f"Incomplete Qwen3.5 text backbone: {report}")
    return teacher.eval().requires_grad_(False)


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


def teacher_terms(hidden, weight, gold, topk, *, topk_bf16=False, screened_topk=False):
    logits = F.linear(hidden, weight)
    if topk_bf16 and logits.dtype == torch.bfloat16:
        if screened_topk and topk == 64:
            from native_reader_qwen_teacher_topk import teacher_top64

            indices = teacher_top64(logits)
        else:
            indices = logits.topk(topk, sorted=False).indices
        logits = logits.float()
    else:
        logits = logits.float()
        indices = logits.topk(topk, sorted=False).indices
    targets, norm = grouped_log_probs(logits, indices)
    return indices, targets, norm - logits.gather(1, gold[:, None]).squeeze(1)


def token_terms(features, teacher_hidden, teacher_weight, student_weight, gold, *, topk, chunk,
                reverse_kl, training, vocab_checkpoint=True, compiled_terms=None, teacher_forward=False,
                joint_vocab=False, teacher_topk_bf16=False, teacher_topk_screened=False, cached_targets=None):
    ce = [[] for _ in features]
    kl = [[] for _ in features]
    expected = [[] for _ in features] if teacher_forward else None
    weights, teacher_ce = [], []
    terms = compiled_terms if training and compiled_terms is not None else student_terms

    def project(state, indices, targets, labels):
        args = (state, student_weight, indices, targets, labels, reverse_kl, teacher_forward)
        return (checkpoint(terms, *args, use_reentrant=False)
                if training and vocab_checkpoint else terms(*args))

    for offset in range(0, gold.numel(), chunk):
        sl = slice(offset, offset + chunk)
        with torch.no_grad():
            if cached_targets is None:
                indices, targets, teacher_token_ce = teacher_terms(
                    teacher_hidden[sl], teacher_weight, gold[sl], topk, topk_bf16=teacher_topk_bf16,
                    screened_topk=teacher_topk_screened,
                )
            else:
                indices, targets, teacher_token_ce = (item[sl] for item in cached_targets)
            weights.append((-targets[:, -1].expm1()).mean())
            teacher_ce.append(teacher_token_ce)
        if joint_vocab and len(features) > 1:
            paths = len(features)
            result = project(torch.cat([state[sl] for state in features]), indices.repeat(paths, 1),
                             targets.repeat(paths, 1), gold[sl].repeat(paths))
            projected = zip(*(value.chunk(paths) for value in result), strict=True)
        else:
            projected = (project(state[sl], indices, targets, gold[sl]) for state in features)
        for i, result in enumerate(projected):
            loss, divergence = result[:2]
            ce[i].append(loss)
            kl[i].append(divergence)
            if expected is not None:
                expected[i].append(result[2])
    return ([torch.cat(row) for row in ce], [torch.cat(row) for row in kl],
            torch.cat(teacher_ce).mean(), torch.stack(weights).mean(),
            [torch.cat(row) for row in expected] if expected is not None else None)


def fla_convolution(hidden_states=None, weight=None, bias=None, activation=None, *, x=None, seq_idx=None,
                    cu_seq_lens_q=None, cu_seqlens_cpu=None, **kwargs):
    """Adapt Qwen's channels-first convolution arguments to FLA."""
    from fla.modules.causal_conv1d.ops import causal_conv1d

    if isinstance(seq_idx, tuple):
        cu_seq_lens_q, cu_seqlens_cpu = seq_idx
        seq_idx = None
    if seq_idx is not None or activation not in ("silu", "swish", None):
        raise ValueError("FLA convolution expects SiLU or no activation and cumulative sequence offsets")
    x = hidden_states if x is None else x
    if cu_seq_lens_q is not None:
        return packed_fla_convolution(x, weight, bias, activation, cu_seq_lens_q, cu_seqlens_cpu)
    value, _ = causal_conv1d(x.transpose(1, 2).contiguous(), weight.to(x.dtype),
                             bias=None if bias is None else bias.to(x.dtype), backend="triton")
    return (F.silu(value) if activation else value).transpose(1, 2)


@torch.compiler.disable
def packed_fla_convolution(x, weight, bias, activation, offsets, offsets_cpu):
    from fla.modules.causal_conv1d.ops import causal_conv1d

    value, _ = causal_conv1d(x.transpose(1, 2).contiguous(), weight.to(x.dtype),
                             bias=None if bias is None else bias.to(x.dtype), backend="triton",
                             cu_seqlens=offsets, cu_seqlens_cpu=offsets_cpu)
    return (F.silu(value) if activation else value).transpose(1, 2)


class StockForwardFlaBackward(torch.autograd.Function):
    """Preserve the PyTorch Conv1d forward and use the FLA linear backward."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        value = F.conv1d(x, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1,
                         groups=x.shape[1])[..., :x.shape[2]]
        ctx.save_for_backward(x, weight, bias)
        return value

    @staticmethod
    def backward(ctx, gradient):
        from fla.modules.causal_conv1d.ops import causal_conv1d_bwd

        x, weight, bias = ctx.saved_tensors
        dx, dw, db, *_ = causal_conv1d_bwd(x.transpose(1, 2), gradient.transpose(1, 2),
                                         None, weight=weight, bias=bias)
        return dx.transpose(1, 2), dw, db


def stock_forward_fla_backward(hidden_states=None, weight=None, bias=None, activation=None, *, x=None,
                               seq_idx=None, cu_seq_lens_q=None, **kwargs):
    if seq_idx is not None or cu_seq_lens_q is not None or activation not in (None, "silu", "swish"):
        raise ValueError("FLA backward with stock forward expects rectangular convolution with optional SiLU")
    x = hidden_states if x is None else x
    value = StockForwardFlaBackward.apply(x, weight, bias)
    return F.silu(value) if activation else value


def configure_fla_convolution(teacher, student=None, *, implementation=fla_convolution):
    """Select FLA convolution and return the previous callables for parity checks."""
    swapped = []
    models = (teacher,) if student is None else (teacher, student)
    for block in dict.fromkeys(block for model in models for block in model.modules()):
        if hasattr(block, "causal_conv1d_fn"):
            swapped.append((block, "causal_conv1d_fn", block.causal_conv1d_fn))
            block.causal_conv1d_fn = implementation
    if not swapped:
        swapped.append((qwen_kernels, "causal_conv1d_fn", qwen_kernels.causal_conv1d_fn))
        qwen_kernels.causal_conv1d_fn = implementation
    return swapped


def supports_packed_delta(block):
    """Check that convolution and recurrence both consume sequence boundaries."""
    convolution = getattr(block, "causal_conv1d_fn", None)
    recurrence = getattr(block, "chunk_gated_delta_rule", None)
    if type(block) is qwen_kernels.Qwen3_5GatedDeltaNet and not hasattr(block, "chunk_gated_delta_rule"):
        # Newer Transformers dispatches both kernels through module functions.
        convolution = qwen_kernels.causal_conv1d_fn
        recurrence = qwen_kernels.torch_chunk_gated_delta_rule
    return (convolution is fla_convolution
            and getattr(recurrence, "__module__", None) == "fla.ops.gated_delta_rule.chunk")


def compile_delta_layers(layers, *, dynamic=False):
    """Compile each decoder layer around the native DeltaNet operators."""
    for block in layers:
        block.compile(fullgraph=False, dynamic=dynamic,
                      options={"triton.cudagraphs": False, "emulate_precision_casts": True})


class Student(nn.Module):
    def __init__(self, teacher, arm, *, route_writer_grad=False):
        super().__init__()
        self.reader = Qwen35ReaderLM(teacher, static_depth=18 if arm == "static18" else None)
        self.route_writer_grad = route_writer_grad
        self.route = None
        if arm == "dynamic":
            width = teacher.config.hidden_size
            self.route = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))

    def forward(self, ids, *, dual, packed=None, query_indices=None):
        if packed is None:
            deep, short, writer = self.reader(ids, dual=dual)
        else:
            deep, short, writer = self.reader(ids, dual=dual, packed=packed, query_indices=query_indices)
        features = writer if self.route_writer_grad else writer.detach()
        scores = self.route(features).squeeze(-1) if self.route is not None else None
        return deep, short, scores

    def compile_reader(self, *, dynamic=False):
        for block in (*self.reader.middle, *self.reader.tail):
            block.compile(fullgraph=True, dynamic=dynamic, options={"triton.cudagraphs": False,
                                                                    "emulate_precision_casts": True})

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
        return self.read(self.order[start:start + batch], device)

    def read(self, indices, device):
        return torch.as_tensor(self.rows[indices].astype(np.int64), device=device)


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


def grouped_route_objective(scores, ce, expected, deep_rate, group_rows):
    if not group_rows or group_rows == scores.size(0):
        return route_objective(scores, ce, expected, deep_rate)
    if scores.size(0) % group_rows:
        raise ValueError("The route group must divide the number of input rows")
    group_tokens = group_rows * scores.size(1)
    results = []
    for offset in range(0, scores.numel(), group_tokens):
        region = slice(offset, offset + group_tokens)
        group_expected = [item[region] for item in expected] if expected is not None else None
        results.append(route_objective(scores.flatten()[region], [item[region] for item in ce],
                                       group_expected, deep_rate))
    losses, gains = zip(*results, strict=True)
    return torch.stack(losses).mean(), torch.cat(gains)


def cached_loss_batch(student, model, batch, a, short_weight, *, training, dual):
    with torch.autocast(batch.tokens.device.type, dtype=torch.bfloat16):
        queries = {} if batch.reader is None else {"packed": batch.reader, "query_indices": batch.indices}
        deep, short, scores = student(batch.tokens[:, :-1], dual=dual, **queries)
        features = (deep,) if short is None else (deep, short)
        states = [value.flatten(0, 1) for value in features]
        if batch.reader is None:
            states = [value.index_select(0, batch.indices) for value in states]
        gold = batch.tokens[:, 1:].reshape(-1).index_select(0, batch.indices)
        boundary = short is not None and a.route_objective == "teacher-boundary"
        terms = getattr(a, "compiled_terms", student_terms) if training else student_terms
        reverse_kl = a.kl_direction == "student-teacher"
        weight = model.reader.embed.weight
        results = [[] for _ in states]

        def project(value, ids, teacher_logp, labels):
            operands = (value, weight, ids, teacher_logp, labels, reverse_kl, boundary)
            if training and a.vocab_checkpoint:
                return checkpoint(terms, *operands, use_reentrant=False)
            return terms(*operands)

        group_ends = batch.loss_group_ends or (batch.count,)
        groups = tuple(zip((0, *group_ends[:-1]), group_ends, strict=True))
        vocab_groups = ((0, batch.count),) if getattr(a, "cached_merge_vocab", False) else groups
        for first, last in vocab_groups:
            for start in range(first, last, a.chunk):
                sl = slice(start, min(start + a.chunk, last))
                targets = (batch.teacher_ids[sl], batch.teacher_logp[sl], gold[sl])
                if len(states) == 2 and a.joint_vocab:
                    joined = project(torch.cat([value[sl] for value in states]),
                                     *(torch.cat((value, value)) for value in targets))
                    parts = zip(*(value.chunk(2) for value in joined), strict=True)
                else:
                    parts = (project(value[sl], *targets) for value in states)
                for branch, part in zip(results, parts, strict=True):
                    branch.append(part)
        paths = [tuple(torch.cat(column) for column in zip(*chunks, strict=True)) for chunks in results]
        ce = [part[0] for part in paths]
        metrics = dict(deep_ce=ce[0].mean(), deep_kl=paths[0][1].mean(),
                       teacher_topk_mass=(-batch.teacher_logp[:, -1].expm1()).mean())
        loss = .3 * metrics["deep_ce"] + .7 * metrics["deep_kl"]
        delta = None
        if scores is not None:
            scores = scores.flatten()
            if batch.reader is None:
                scores = scores.index_select(0, batch.indices)
        if short is not None:
            expected = [part[2] for part in paths] if boundary else None
            if batch.loss_group_ends:
                route_losses, deltas = [], []
                for start, stop in groups:
                    region = slice(start, stop)
                    group_ce = [value[region] for value in ce]
                    group_expected = [value[region] for value in expected] if expected is not None else None
                    route_loss, delta = route_objective(scores[region], group_ce, group_expected, a.route_deep_rate)
                    route_losses.append(route_loss * ((stop - start) / batch.count))
                    deltas.append(delta)
                route_loss, delta = sum(route_losses), torch.cat(deltas)
            else:
                route_loss, delta = route_objective(scores, ce, expected, a.route_deep_rate)
            metrics.update(short_ce=ce[1].mean(), short_kl=paths[1][1].mean(), route_loss=route_loss)
            loss = loss + short_weight * (.3 * metrics["short_ce"] + .7 * metrics["short_kl"]) + .05 * route_loss
        elif scores is not None:
            loss = loss + 0. * scores.mean()
    return loss, metrics, scores, delta


def loss_batch(student, model, teacher, tokens, a, short_weight, *, training, dual, cached=None):
    if cached is not None:
        return cached_loss_batch(student, model, cached, a, short_weight, training=training, dual=dual)
    if getattr(a, "native_triplet", False):
        return native_triplet_loss(student, model, teacher, tokens, a, training=training)
    inputs = tokens[:, :-1]
    gold = tokens[:, 1:].reshape(-1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            reference = teacher(inputs, use_cache=False).last_hidden_state.flatten(0, 1)
        if getattr(a, "native_mode", None):
            deep, short, _, scores = student(inputs, dual=dual)
            student_weight = model.embed_weight
        else:
            deep, short, scores = student(inputs, dual=dual)
            student_weight = model.reader.embed.weight
        features = (deep,) if short is None else (deep, short)
        teacher_boundary = short is not None and getattr(a, "route_objective", "ce") == "teacher-boundary"
        ce, kl, teacher_ce, coverage, expected = token_terms(
            [value.flatten(0, 1) for value in features], reference, teacher.embed_tokens.weight,
            student_weight, gold, topk=a.topk, chunk=a.chunk,
            reverse_kl=a.kl_direction == "student-teacher", training=training,
            vocab_checkpoint=getattr(a, "vocab_checkpoint", True), compiled_terms=getattr(a, "compiled_terms", None),
            teacher_forward=teacher_boundary, joint_vocab=getattr(a, "joint_vocab", False),
            teacher_topk_bf16=getattr(a, "teacher_topk_bf16", False),
            teacher_topk_screened=getattr(a, "teacher_topk_screened", False))
        result = dict(deep_ce=ce[0].mean(), deep_kl=kl[0].mean(), teacher_ce=teacher_ce, teacher_topk_mass=coverage)
        loss = .3 * result["deep_ce"] + .7 * result["deep_kl"]
        delta = None
        if short is not None:
            route_loss, delta = grouped_route_objective(scores, ce, expected, getattr(a, "route_deep_rate", .31),
                                                        getattr(a, "route_group_rows", 0))
            result.update(short_ce=ce[1].mean(), short_kl=kl[1].mean(), route_loss=route_loss)
            loss = loss + short_weight * (.3 * result["short_ce"] + .7 * result["short_kl"]) + .05 * result["route_loss"]
        elif scores is not None:
            loss = loss + 0. * scores.mean()
    return loss, result, scores, delta


def native_triplet_loss(student, model, teacher, tokens, a, *, training):
    inputs, labels, prompts, *cached = tokens
    record_phase = getattr(a, "record_phase", None)
    indices = (labels.flatten() != -100).nonzero(as_tuple=True)[0]
    gold = labels.flatten().index_select(0, indices)
    route_config = dict(labels=labels, deep_rate=a.route_deep_rate, use_router=True, noise_std=0.)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference = None
        with torch.no_grad():
            if not cached:
                reference = teacher(inputs, use_cache=False).last_hidden_state.flatten(0, 1).index_select(0, indices)
        if record_phase is not None:
            record_phase("teacher_backbone")
        deep, short, inter, scores = student(inputs, dual=model.is_dynamic, prompt_mask=prompts,
                                              auto_interleave_cfg=route_config if model.is_dynamic else None)
        if record_phase is not None:
            record_phase("student_backbone")
        states = (deep, short, inter) if model.is_dynamic else (deep,)
        features = [state.flatten(0, 1).index_select(0, indices) for state in states]
        ce, kl, teacher_ce, coverage, expected = token_terms(
            features, reference, None if cached else teacher.embed_tokens.weight, model.embed_weight,
            gold, topk=a.topk, chunk=a.chunk,
            reverse_kl=False, training=training, vocab_checkpoint=False, compiled_terms=a.compiled_terms,
            teacher_forward=model.is_dynamic, joint_vocab=a.joint_vocab, cached_targets=cached or None)
        result = dict(deep_ce=ce[0].mean(), deep_kl=kl[0].mean(), teacher_ce=teacher_ce, teacher_topk_mass=coverage)
        objective = [(.3 * hard + .7 * soft).mean() for hard, soft in zip(ce, kl, strict=True)]
        if not model.is_dynamic:
            return objective[0], result, None, None
        scores = scores.flatten().index_select(0, indices)
        eligible = ~prompts.flatten().index_select(0, indices)
        selected_scores = scores[eligible]
        if selected_scores.numel():
            route_loss, delta = route_objective(selected_scores, [value[eligible] for value in ce],
                                               [value[eligible] for value in expected], a.route_deep_rate)
        else:
            route_loss, delta = scores.sum() * 0., None
        result.update(short_ce=ce[1].mean(), short_kl=kl[1].mean(), inter_ce=ce[2].mean(),
                      inter_kl=kl[2].mean(), route_loss=route_loss)
        loss = .35 * objective[0] + .15 * objective[1] + .50 * objective[2] + .05 * route_loss
    return loss, result, selected_scores, delta


def average_ranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (counts.cumsum() - .5 * counts)[inverse]


@torch.inference_mode()
def validate(model, teacher, dev, a, device):
    model.eval()
    values, predicted, actual = [], [], []
    cached = getattr(a, "cached_teacher", False)
    counts = []
    selected = np.linspace(0, (len(dev) if cached else len(dev.rows)) - 1, a.dev_rows, dtype=np.int64)
    batch_rows = (getattr(a, "cached_loss_group_rows", 0) or a.batch) if cached else a.batch
    for index in range(0, a.dev_rows, batch_rows):
        indices = selected[index:index + batch_rows]
        batch = dev.batch(indices).to(device) if cached else None
        rows = batch.tokens if cached else dev.read(indices, device)
        _, metrics, scores, delta = loss_batch(model, model, teacher, rows, a, .25, training=False,
                                               dual=a.arm == "dynamic", cached=batch)
        values.append({k: v.item() for k, v in metrics.items()})
        if cached:
            counts.append(batch.count)
        elif getattr(a, "native_triplet", False):
            counts.append(int((rows[1] != -100).sum()))
        if delta is not None:
            predicted.append(scores.float().flatten().cpu().numpy())
            actual.append(delta.cpu().numpy())
    summary = {k: float(np.average([row[k] for row in values], weights=counts or None))
               for k in values[0]}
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


def make_optimizer(model, lr, *, shard=False):
    options = dict(lr=lr, betas=(.9, .95), fused=True)
    if shard:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        return ZeroRedundancyOptimizer(model.parameters(), optimizer_class=torch.optim.AdamW, **options)
    return torch.optim.AdamW(model.parameters(), **options)


def configure_delta_kernel(teacher, mode, *, pack_writer=False):
    blocks = [layer.linear_attn for layer in teacher.layers if hasattr(layer, "linear_attn")]
    chunk = inspect.unwrap(qwen_kernels.torch_chunk_gated_delta_rule)
    recurrent = inspect.unwrap(qwen_kernels.torch_recurrent_gated_delta_rule)
    if hasattr(blocks[0], "chunk_gated_delta_rule"):
        if mode == "torch":
            for block in blocks:
                block.chunk_gated_delta_rule = chunk
                block.recurrent_gated_delta_rule = recurrent
        module = blocks[0].chunk_gated_delta_rule.__module__
        if pack_writer and module.startswith("fla."):
            for block in blocks:
                block.chunk_gated_delta_rule = torch.compiler.disable(block.chunk_gated_delta_rule)
        return module

    # Newer Transformers dispatches through functions, not attributes on the block.
    if mode == "native":
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        except ImportError:
            pass
        else:
            chunk, recurrent = chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
    # FLA's varlen index cache uses tensor identity and CPU sequence offsets. Let
    # FLA prepare these outside Dynamo while still compiling the layer projections.
    qwen_kernels.torch_chunk_gated_delta_rule = torch.compiler.disable(chunk) if pack_writer else chunk
    qwen_kernels.torch_recurrent_gated_delta_rule = recurrent
    return chunk.__module__


def short_path_weight(step, args):
    warm = min(max(step - args.deep_warmup, 0) / args.short_ramp, 1.)
    decay = 0.
    if args.short_decay_fraction:
        duration = args.steps * args.short_decay_fraction
        decay = max(0., (step - (args.steps - duration)) / duration)
    return .25 * warm * (1 - decay * (1 - args.short_final_scale))


def main(*, cached_vocab_terms=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("dynamic", "static18"), required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-weights", type=Path, help="Start a new run from a student weight export")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seconds", type=int, default=25200)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--deep-warmup", type=int, default=50)
    p.add_argument("--short-ramp", type=int, default=100)
    p.add_argument("--short-decay-fraction", type=float, default=0.)
    p.add_argument("--short-final-scale", type=float, default=.5)
    p.add_argument("--route-objective", choices=("ce", "teacher-boundary"))
    p.add_argument("--route-deep-rate", type=float, default=.31)
    p.add_argument("--route-writer-grad", action=argparse.BooleanOptionalAction)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--teacher-topk-bf16", action="store_true",
                   help="Select teacher Top-64 directly from BF16 logits on gfx90a")
    p.add_argument("--teacher-topk-screened", action="store_true",
                   help="Screen vocabulary candidates before the BF16 teacher Top-64")
    p.add_argument("--chunk", type=int)
    p.add_argument("--cached-trim-multiple", type=int, default=0,
                   help="Round cached input length up to this multiple after removing right padding")
    p.add_argument("--vocab-checkpoint", action=argparse.BooleanOptionalAction)
    p.add_argument("--compile-vocab", action=argparse.BooleanOptionalAction)
    p.add_argument("--compile-reader", action="store_true")
    p.add_argument("--cached-pack-reader", action="store_true",
                   help="Run the read-only Reader only at supervised positions with varlen FlashAttention")
    p.add_argument("--cached-loss-group-rows", type=int, default=0,
                   help="Keep vocabulary chunks and route supervision within this many rows")
    p.add_argument("--cached-pack-writer", action="store_true",
                   help="Run Writer attention and DeltaNet on packed cached sequences")
    p.add_argument("--cached-merge-vocab", action="store_true",
                   help="Allow vocabulary chunks to span route supervision groups")
    p.add_argument("--cached-align-epoch-updates", action="store_true",
                   help="End cached epochs on complete optimizer updates across ranks")
    p.add_argument("--compile-writer", action="store_true")
    p.add_argument("--compile-teacher", action="store_true")
    p.add_argument("--fla-conv", action="store_true")
    p.add_argument("--joint-vocab", action=argparse.BooleanOptionalAction)
    p.add_argument("--kl-direction", choices=("student-teacher", "teacher-student"), default="student-teacher")
    p.add_argument("--delta-kernel", choices=("native", "torch"), default="native")
    p.add_argument("--dev-rows", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=10)
    a = p.parse_args()
    manifest_bytes = (a.data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    cache_format = manifest.get("format")
    cached = cache_format == "qwen35-cached-top64-v1"
    a.cached_teacher = cached
    if (a.cached_trim_multiple or a.cached_pack_reader or a.cached_pack_writer or a.cached_loss_group_rows
            or a.cached_merge_vocab or a.cached_align_epoch_updates) and not cached:
        p.error("Cached batching options require an offline teacher manifest")
    if a.cached_pack_writer and not (a.cached_pack_reader and a.fla_conv and a.delta_kernel == "native"):
        p.error("--cached-pack-writer requires --cached-pack-reader and native FLA convolution and DeltaNet")
    if a.cached_loss_group_rows < 0 or (a.cached_loss_group_rows and a.batch % a.cached_loss_group_rows):
        p.error("The loss group must be positive and divide the physical batch size")
    resume = a.out / "resume.pt"
    if a.chunk is None:
        a.chunk = 1536 if cached else 256
    if a.vocab_checkpoint is None:
        a.vocab_checkpoint = not cached
    if a.compile_vocab is None:
        a.compile_vocab = cached
    if cached_vocab_terms is not None and not (cached and a.compile_vocab):
        p.error("A custom cached vocabulary loss requires compiled offline training")
    if a.joint_vocab is None:
        a.joint_vocab = cached
    if a.route_objective is None:
        a.route_objective = "teacher-boundary" if cached else "ce"
    if a.route_writer_grad is None:
        a.route_writer_grad = cached
    if cached and (a.topk != 64 or a.teacher_topk_bf16 or a.teacher_topk_screened or a.compile_teacher):
        p.error("Cached distillation uses stored Top-64 targets and has no online teacher execution")
    if cached and a.init_weights is None and not resume.is_file():
        p.error("Start cached distillation with --init-weights pointing to the matching student")
    if min(a.batch, a.accumulate, a.steps, a.seconds, a.chunk, a.topk, a.short_ramp, a.dev_rows,
           a.eval_every, a.save_every, a.log_every) <= 0 or a.deep_warmup < 0:
        p.error("Batch, steps, duration and evaluation settings must be positive")
    if not 0 <= a.short_decay_fraction < 1 or not 0 < a.short_final_scale <= 1 or not 0 < a.route_deep_rate < 1:
        p.error("Invalid short-path or routing budget")

    torch.set_num_threads(1)
    torch.manual_seed(3417)
    if a.compile_vocab:
        a.compiled_terms = torch.compile(cached_vocab_terms or student_terms, fullgraph=True, dynamic=cached)
    rank, local, world = (int(os.environ.get(k, default)) for k, default in
                          (("RANK", 0), ("LOCAL_RANK", 0), ("WORLD_SIZE", 1)))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if a.teacher_topk_screened and not a.teacher_topk_bf16:
        p.error("--teacher-topk-screened requires --teacher-topk-bf16")
    if a.teacher_topk_bf16:
        from native_reader_qwen_teacher_topk import SCREENED_TOKEN_CHUNKS

        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        if (not torch.version.hip or not arch.startswith("gfx90a") or a.topk != 64
                or a.chunk not in SCREENED_TOKEN_CHUNKS):
            p.error("--teacher-topk-bf16 requires gfx90a, --topk 64 and a 4096- or 6144-token chunk")
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    config = (a.model / "config.json").read_bytes()
    context = manifest["context"]
    if cached:
        from native_reader_qwen35_cached import CachedBatches, global_cache_counts

        train, dev = (CachedBatches(a.data, context, manifest["splits"][part],
                                    trim_multiple=a.cached_trim_multiple,
                                    pack_reader=a.cached_pack_reader and part == "train",
                                    loss_group_rows=a.cached_loss_group_rows)
                      for part in ("train", "dev"))
        train_rows, dev_rows = len(train), len(dev)
    else:
        train, dev = (Batches(a.data, manifest["row_length"], manifest["splits"][part]) for part in ("train", "dev"))
        train_rows, dev_rows = len(train.rows), len(dev.rows)
    epoch_accumulate = a.accumulate if a.cached_align_epoch_updates else 1
    if train_rows < a.batch * world * epoch_accumulate or a.dev_rows > dev_rows:
        raise ValueError("The packed data is smaller than the requested batch or development sample")
    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    teacher = source.model.language_model.requires_grad_(False)
    kernel = configure_delta_kernel(teacher, a.delta_kernel, pack_writer=a.cached_pack_writer)
    if a.cached_pack_writer and not kernel.startswith("fla."):
        p.error("--cached-pack-writer needs the Qwen3.5 FLA dispatch with cumulative sequence offsets")
    model = Student(teacher, a.arm, route_writer_grad=a.route_writer_grad)
    model.reader.pack_writer = a.cached_pack_writer
    if a.init_weights is not None and not resume.is_file():
        initial = torch.load(a.init_weights, map_location="cpu", weights_only=True, mmap=True)
        if initial["design"]["arm"] != a.arm:
            raise ValueError("The student weight export was made for a different arm")
        model.load_state_dict(initial["model"])
        del initial
    model = model.requires_grad_(True).to(device=device, dtype=torch.float32).train()
    if a.compile_reader:
        model.compile_reader(dynamic=a.cached_pack_reader)
    if a.compile_writer:
        compile_delta_layers(model.reader.writer, dynamic=a.cached_pack_writer)
    if a.compile_teacher:
        compile_delta_layers(teacher.layers)
    if a.fla_conv:
        configure_fla_convolution(teacher, model)
    if cached:
        teacher = None
    else:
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
    if a.init_weights is not None:
        design["init_weights"] = str(a.init_weights)
    if cached:
        design.update(teacher_cache=cache_format, normalization="global-supervised-tokens",
                      grad_reduce="fp32")
        if a.cached_pack_reader:
            design["cached_pack_reader"] = True
        if a.cached_pack_writer:
            design["cached_pack_writer"] = True
        if a.cached_loss_group_rows:
            design["cached_loss_group_rows"] = a.cached_loss_group_rows
        if a.cached_merge_vocab:
            design["cached_merge_vocab"] = True
        if a.cached_align_epoch_updates:
            design["cached_align_epoch_updates"] = True
        if cached_vocab_terms is not None:
            design["cached_vocab_terms"] = cached_vocab_terms.__name__
        if a.cached_trim_multiple:
            design["cached_trim_multiple"] = a.cached_trim_multiple
    if not a.vocab_checkpoint:
        design["vocab_checkpoint"] = False
    if a.compile_vocab:
        design["compile_vocab"] = True
    if a.compile_reader:
        design["compile_reader"] = True
    for option in ("compile_writer", "compile_teacher", "fla_conv", "joint_vocab",
                   "teacher_topk_bf16", "teacher_topk_screened"):
        if getattr(a, option):
            design[option] = True
    if a.route_writer_grad:
        design["route_writer_grad"] = True
    if a.route_objective != "ce":
        design.update(route_objective=a.route_objective, route_deep_rate=a.route_deep_rate)
    if a.short_decay_fraction:
        design.update(short_decay_fraction=a.short_decay_fraction, short_final_scale=a.short_final_scale, steps=a.steps)
    start = 0
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if a.init_weights is None and "init_weights" in state["design"]:
            design["init_weights"] = state["design"]["init_weights"]
        execution_options = {"teacher_topk_bf16", "teacher_topk_screened"}
        saved_design = {key: value for key, value in state["design"].items() if key not in execution_options}
        current_design = {key: value for key, value in design.items() if key not in execution_options}
        if saved_design != current_design:
            raise ValueError("The saved pilot configuration differs")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        del state
    student = model
    if world > 1:
        student = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False,
                                          gradient_as_bucket_view=True)
        if not cached:
            from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook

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
    supervised = torch.zeros((), device=device, dtype=torch.long) if cached else None
    computed = torch.zeros_like(supervised) if cached else None
    step = start
    for step in range(start + 1, a.steps + 1):
        short_weight = short_path_weight(step, a) if a.arm == "dynamic" else 0.
        dual = short_weight > 0.
        opt.param_groups[0]["lr"] = a.lr * min(step / 50, 1.)
        opt.zero_grad(set_to_none=True)
        base = (step - 1) * a.accumulate
        log_step = step == start + 1 or step % a.log_every == 0
        cached_metrics = None
        if cached:
            batches = [train.train(base + micro, a.batch, world, rank, accumulate=epoch_accumulate)
                       for micro in range(a.accumulate)]
            global_targets, global_inputs = global_cache_counts(batches, device, world, pack_writer=a.cached_pack_writer)
            supervised += global_targets
            computed += global_inputs
            scale = world / global_targets
        for micro in range(a.accumulate):
            batch = batches[micro].to(device) if cached else None
            rows = batch.tokens if cached else train.train(base + micro, a.batch, world, rank, device)
            sync = student.no_sync() if world > 1 and micro + 1 < a.accumulate else nullcontext()
            with sync:
                loss, metrics, _, _ = loss_batch(student, model, teacher, rows, a, short_weight,
                                                 training=True, dual=dual, cached=batch)
                if cached:
                    (loss * (batch.count * scale)).backward()
                else:
                    (loss / a.accumulate).backward()
            if cached and log_step:
                sums = torch.stack([value.detach() for value in (loss, *metrics.values())]) * batch.count
                cached_metrics = sums if cached_metrics is None else cached_metrics + sums
        grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        if not ((grad > 0) & torch.isfinite(grad)).item():
            raise FloatingPointError(f"Zero or non-finite gradients at step {step}")
        opt.step()
        if log_step:
            if cached and world > 1:
                dist.all_reduce(cached_metrics)
            if rank == 0:
                wall = time.monotonic() - tick
                values = {"loss": loss.item(), **{k: v.item() for k, v in metrics.items()}} if not cached else dict(
                    zip(("loss", *metrics), (cached_metrics / global_targets).tolist(), strict=True))
                row = dict(step=step, wall=wall, short_weight=short_weight, grad_norm=grad.item(),
                           tokens=step * a.accumulate * a.batch * world * context,
                           tokens_per_second=(step-start)*a.accumulate*a.batch*world*context/wall,
                           memory_gib=torch.cuda.max_memory_reserved() / 2**30,
                           **values)
                if cached:
                    count = supervised.item()
                    row.update(supervised_tokens_since_start=count, supervised_tokens_per_second=count/wall,
                               computed_input_tokens_since_start=computed.item())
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
        done = dict(step=step, tokens=step*a.accumulate*a.batch*world*context,
                    wall=time.monotonic()-tick, dev=validate(model, teacher, dev, a, device))
        if cached:
            done["supervised_tokens_since_start"] = supervised.item()
            done["computed_input_tokens_since_start"] = computed.item()
        write_json(a.out / "done.json", done)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

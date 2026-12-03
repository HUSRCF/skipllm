"""Scheme A Symmetric SFT for Native Qwen3.5-0.8B (static18 vs Gather-Scatter interleaved dynamic 15/16<->24L)."""

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

FLA_RUNTIME = Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0")
if FLA_RUNTIME.is_dir() and str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import (
    FP32MasterAdamW,
    average_ranks,
    clip_bf16_grad_norm,
    configure_delta_kernel,
    load_text_teacher,
    write_json,
)
from qwen_math_cot_rollout import reserve_cards
from qwen_math_cot_sft import (
    PAD_ID,
    build_epoch_schedule,
    build_replay_schedule,
    ce_only_terms,
    cosine_lr,
    deep_ce_and_targets,
    deep_ce_targets_from_logits,
    save_checkpoint,
    short_kl_terms,
    short_kl_from_logits,
    soft_route_loss,
)
from qwen_native_skip import NATIVE_DYNAMIC_PRESETS, STATIC_PRESETS, NativeSkipLM


ALL_MODES = ("native24", *STATIC_PRESETS, *NATIVE_DYNAMIC_PRESETS)


def collate_math_with_prompt_mask(examples, context, device, *, pad_to_multiple=64):
    max_seq = max(int(ex["full_ids"].numel()) - 1 for ex in examples)
    padded_len = min(context, ((max_seq + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple)
    bsz = len(examples)
    inputs = torch.full((bsz, padded_len), PAD_ID, dtype=torch.int64)
    labels = torch.full((bsz, padded_len), -100, dtype=torch.int64)
    prompt_mask = torch.zeros((bsz, padded_len), dtype=torch.bool)
    for idx, ex in enumerate(examples):
        full = ex["full_ids"].to(torch.int64)
        seq_len = full.numel() - 1
        p_len = ex["prompt_len"]
        inputs[idx, :seq_len] = full[:-1]
        labels[idx, p_len - 1 : seq_len] = full[p_len:]
        prompt_mask[idx, :p_len] = True
    return (
        inputs.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        prompt_mask.to(device, non_blocking=True),
    )


def scheduled_math_counts(batches, batch_per_rank):
    counts = []
    for batch in batches:
        labels = [row["full_ids"].numel() - row["prompt_len"] for row in batch]
        # The first supervised prediction is at the last prompt position.
        decode = [max(n - 1, 0) for n in labels]
        per_rank = tuple(sum(decode[i : i + batch_per_rank])
                         for i in range(0, len(decode), batch_per_rank))
        counts.append((sum(labels), per_rank))
    return counts


def joint_head_terms(deep, short, inter, weight, gold):
    logits_d, logits_s, logits_i = F.linear(torch.cat((deep, short, inter)), weight).float().chunk(3, dim=0)
    ce_d, top_ids, teacher_logp = deep_ce_targets_from_logits(logits_d, gold)
    ce_s, kl_s = short_kl_from_logits(logits_s, top_ids, teacher_logp, gold)
    ce_i = F.cross_entropy(logits_i, gold, reduction="none")
    return ce_d, ce_i, ce_s, kl_s


def forward_loss_native_skip(
    student,
    raw_model,
    inputs,
    labels,
    prompt_mask,
    *,
    inter_weight,
    deep_weight,
    short_weight,
    route_deep_rate,
    use_router_for_interleave,
    chunk,
    training,
    is_math_batch,
    world,
    device,
    route_sizes=None,
):
    valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
    gold_valid = labels.reshape(-1).index_select(0, valid_idx)
    n_valid = int(gold_valid.numel())
    weight = raw_model.embed_weight
    dual = raw_model.is_dynamic
    checkpoint_vocab = training and getattr(raw_model, "checkpoint_vocab", True)

    auto_cfg = (
        {
            "labels": labels,
            "deep_rate": route_deep_rate,
            "use_router": use_router_for_interleave,
            "noise_std": 0.15,
            "chunk": chunk,
        }
        if dual
        else None
    )
    prepared = []
    prepare_oracle_kl = None
    if dual and not use_router_for_interleave and getattr(raw_model, "reuse_oracle_kl", False):
        decode_in_valid = ~prompt_mask.reshape(-1).index_select(0, valid_idx)

        def prepare_oracle_kl(deep, short):
            deep_valid = deep.flatten(0, 1).index_select(0, valid_idx)
            short_valid = short.flatten(0, 1).index_select(0, valid_idx)
            for offset in range(0, n_valid, chunk):
                sl = slice(offset, offset + chunk)
                gold = gold_valid[sl]
                if checkpoint_vocab:
                    ce_d, top_ids, target_logp = checkpoint(
                        deep_ce_and_targets, deep_valid[sl], weight, gold, use_reentrant=False)
                    ce_s, kl_s = checkpoint(
                        short_kl_terms, short_valid[sl], weight, top_ids, target_logp, gold,
                        use_reentrant=False)
                else:
                    ce_d, top_ids, target_logp = deep_ce_and_targets(deep_valid[sl], weight, gold)
                    ce_s, kl_s = short_kl_terms(short_valid[sl], weight, top_ids, target_logp, gold)
                prepared.append((ce_d, ce_s, kl_s))
            return torch.cat([kl.detach() for _, _, kl in prepared]).masked_select(decode_in_valid)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        deep, short, inter, scores = student(
            inputs,
            dual=dual,
            prompt_mask=prompt_mask,
            auto_interleave_cfg=auto_cfg,
            prepare_oracle_kl=prepare_oracle_kl,
        )
        if not prepared:
            deep_valid = deep.reshape(-1, deep.shape[-1]).index_select(0, valid_idx)

        if dual:
            if not prepared:
                short_valid = short.reshape(-1, short.shape[-1]).index_select(0, valid_idx)
            inter_valid = inter.reshape(-1, inter.shape[-1]).index_select(0, valid_idx)
            ce_deep_parts = []
            ce_short_parts = []
            kl_short_parts = []
            ce_inter_parts = []

            for offset in range(0, n_valid, chunk):
                sl = slice(offset, offset + chunk)
                if prepared:
                    ce_d, ce_s, kl_s = prepared[offset // chunk]
                    args = (inter_valid[sl], weight, gold_valid[sl])
                    ce_i = (checkpoint(ce_only_terms, *args, use_reentrant=False)
                            if checkpoint_vocab else ce_only_terms(*args))
                elif getattr(raw_model, "joint_vocab", False):
                    args = (deep_valid[sl], short_valid[sl], inter_valid[sl], weight, gold_valid[sl])
                    ce_d, ce_i, ce_s, kl_s = (checkpoint(joint_head_terms, *args, use_reentrant=False)
                                             if checkpoint_vocab else joint_head_terms(*args))
                elif checkpoint_vocab:
                    ce_d, top_ids, target_logp = checkpoint(
                        deep_ce_and_targets, deep_valid[sl], weight, gold_valid[sl], use_reentrant=False)
                    ce_i = checkpoint(ce_only_terms, inter_valid[sl], weight, gold_valid[sl], use_reentrant=False)
                    ce_s, kl_s = checkpoint(
                        short_kl_terms,
                        short_valid[sl],
                        weight,
                        top_ids,
                        target_logp,
                        gold_valid[sl],
                        use_reentrant=False,
                    )
                else:
                    ce_d, top_ids, target_logp = deep_ce_and_targets(deep_valid[sl], weight, gold_valid[sl])
                    ce_i = ce_only_terms(inter_valid[sl], weight, gold_valid[sl])
                    ce_s, kl_s = short_kl_terms(short_valid[sl], weight, top_ids, target_logp, gold_valid[sl])
                ce_deep_parts.append(ce_d)
                ce_inter_parts.append(ce_i)
                ce_short_parts.append(ce_s)
                kl_short_parts.append(kl_s)

            ce_deep_vec = torch.cat(ce_deep_parts, dim=0)
            ce_inter_vec = torch.cat(ce_inter_parts, dim=0)
            ce_short_vec = torch.cat(ce_short_parts, dim=0)
            kl_short_vec = torch.cat(kl_short_parts, dim=0)

            token_loss_vec = (
                inter_weight * ce_inter_vec
                + deep_weight * ce_deep_vec
                + short_weight * (0.5 * ce_short_vec + 0.5 * kl_short_vec)
            )

            scores_valid = scores.reshape(-1).index_select(0, valid_idx)
            decode_in_valid = ~prompt_mask.reshape(-1).index_select(0, valid_idx)
            scores_dec = scores_valid.masked_select(decode_in_valid)
            kl_dec = kl_short_vec.masked_select(decode_in_valid)
            ce_diff_dec = (ce_short_vec - ce_deep_vec).masked_select(decode_in_valid)

            if is_math_batch:
                r_loss = soft_route_loss(
                    scores_dec,
                    kl_dec,
                    route_deep_rate,
                    world if training else 1,
                    device,
                    sizes=route_sizes,
                )
            else:
                r_loss = 0.0 * scores_valid.sum()

            stats = {
                "deep_ce_sum": ce_deep_vec.detach().sum(),
                "inter_ce_sum": ce_inter_vec.detach().sum(),
                "short_ce_sum": ce_short_vec.detach().sum(),
                "short_kl_sum": kl_short_vec.detach().sum(),
                "route_loss": r_loss.detach(),
                "n_valid": n_valid,
                "scores_dec": scores_dec.detach(),
                "delta_kl_dec": kl_dec.detach(),
                "delta_ce_dec": ce_diff_dec.detach(),
            }
            return token_loss_vec.sum(), r_loss, stats

        ce_deep_parts = []
        for offset in range(0, n_valid, chunk):
            sl = slice(offset, offset + chunk)
            if checkpoint_vocab:
                ce_d = checkpoint(ce_only_terms, deep_valid[sl], weight, gold_valid[sl], use_reentrant=False)
            else:
                ce_d = ce_only_terms(deep_valid[sl], weight, gold_valid[sl])
            ce_deep_parts.append(ce_d)
        ce_deep_vec = torch.cat(ce_deep_parts, dim=0)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        stats = {
            "deep_ce_sum": ce_deep_vec.detach().sum(),
            "n_valid": n_valid,
        }
        return ce_deep_vec.sum() + zero, zero, stats


@torch.inference_mode()
def evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device):
    raw_model.eval()
    deep_ce_sum = 0.0
    short_ce_sum = 0.0
    short_kl_sum = 0.0
    total_math_toks = 0
    pred_scores, gain_kl, gain_ce = [], [], []

    for start in range(0, len(subval_examples), a.eval_batch):
        ex_batch = subval_examples[start : start + a.eval_batch]
        inputs, labels, prompt_mask = collate_math_with_prompt_mask(ex_batch, a.context, device)
        _, _, st = forward_loss_native_skip(
            raw_model,
            raw_model,
            inputs,
            labels,
            prompt_mask,
            inter_weight=a.inter_weight,
            deep_weight=a.deep_weight,
            short_weight=a.short_weight,
            route_deep_rate=a.route_deep_rate,
            use_router_for_interleave=True,
            chunk=a.chunk,
            training=False,
            is_math_batch=True,
            world=1,
            device=device,
        )
        total_math_toks += st["n_valid"]
        deep_ce_sum += float(st["deep_ce_sum"].item())
        if raw_model.is_dynamic:
            short_ce_sum += float(st["short_ce_sum"].item())
            short_kl_sum += float(st["short_kl_sum"].item())
            pred_scores.append(st["scores_dec"].float().cpu().numpy())
            gain_kl.append(st["delta_kl_dec"].float().cpu().numpy())
            gain_ce.append(st["delta_ce_dec"].float().cpu().numpy())

    # Exact global-threshold Gather-Scatter interleaved CE on subval-300 for dynamic models
    inter_ce_sum = 0.0
    inter_deep_dec = 0
    inter_total_dec = 0
    tau_subval = None
    if raw_model.is_dynamic:
        s_arr = np.concatenate(pred_scores)
        tau_subval = float(np.quantile(s_arr, 1.0 - a.route_deep_rate))
        weight = raw_model.embed_weight
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(subval_examples), a.eval_batch):
                ex_batch = subval_examples[start : start + a.eval_batch]
                inputs, labels, prompt_mask = collate_math_with_prompt_mask(ex_batch, a.context, device)
                valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
                gold_valid = labels.reshape(-1).index_select(0, valid_idx)
                h_w, pos_emb, pos_ids, scores = raw_model.forward_writer(inputs)
                decode_mask = (labels != -100) & (~prompt_mask)
                routed_dec = (scores.float() > tau_subval) & decode_mask
                active_mask = prompt_mask | routed_dec
                h_inter = raw_model.forward_interleaved_from_writer(h_w, pos_emb, pos_ids, active_mask)
                h_v = h_inter.reshape(-1, h_inter.shape[-1]).index_select(0, valid_idx)
                for off in range(0, int(gold_valid.numel()), a.chunk):
                    sl = slice(off, off + a.chunk)
                    ce_i = ce_only_terms(h_v[sl], weight, gold_valid[sl])
                    inter_ce_sum += float(ce_i.sum().item())
                inter_deep_dec += int(routed_dec.sum().item())
                inter_total_dec += int(decode_mask.sum().item())

    fw_ce_sum = 0.0
    fw_toks = 0
    n_fw_eval = min(32, len(fw_dev_rows))
    for idx in range(n_fw_eval):
        row = torch.as_tensor(fw_dev_rows[idx : idx + 1].astype(np.int64), device=device)
        inputs, labels = row[:, :-1], row[:, 1:]
        fw_pmask = torch.zeros_like(inputs, dtype=torch.bool)
        fw_pmask[:, :128] = True
        _, _, st = forward_loss_native_skip(
            raw_model,
            raw_model,
            inputs,
            labels,
            fw_pmask,
            inter_weight=a.inter_weight,
            deep_weight=a.deep_weight,
            short_weight=a.short_weight,
            route_deep_rate=a.route_deep_rate,
            use_router_for_interleave=True,
            chunk=a.chunk,
            training=False,
            is_math_batch=False,
            world=1,
            device=device,
        )
        fw_ce_sum += float(st["deep_ce_sum"].item())
        fw_toks += st["n_valid"]

    out = {
        "subval_math_tokens": total_math_toks,
        "subval_deep_ce": round(deep_ce_sum / total_math_toks, 6),
        "fineweb_1024_ce": round(fw_ce_sum / fw_toks, 6),
    }
    if raw_model.is_dynamic:
        kl_arr = np.concatenate(gain_kl)
        ce_arr = np.concatenate(gain_ce)
        rs, rkl, rce = average_ranks(s_arr), average_ranks(kl_arr), average_ranks(ce_arr)
        sp_kl = float(np.corrcoef(rs, rkl)[0, 1]) if rs.std() > 0 and rkl.std() > 0 else None
        sp_ce = float(np.corrcoef(rs, rce)[0, 1]) if rs.std() > 0 and rce.std() > 0 else None
        deep_ce_val = deep_ce_sum / total_math_toks
        short_ce_val = short_ce_sum / total_math_toks
        inter_ce_val = inter_ce_sum / total_math_toks
        gap = short_ce_val - deep_ce_val
        out.update(
            subval_inter_ce=round(inter_ce_val, 6),
            subval_short_ce=round(short_ce_val, 6),
            subval_short_kl=round(short_kl_sum / total_math_toks, 6),
            subval_inter_gap_recovered=round((short_ce_val - inter_ce_val) / gap, 5) if gap > 1e-6 else None,
            subval_realized_decode_deep_rate=round(inter_deep_dec / max(inter_total_dec, 1), 4),
            subval_tau=round(tau_subval, 6),
            subval_route_spearman_kl=round(sp_kl, 5) if sp_kl is not None else None,
            subval_route_spearman_ce=round(sp_ce, 5) if sp_ce is not None else None,
        )
    raw_model.train()
    return out


def run_worker(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if a.bf16_zero and world < 2:
        raise ValueError("BF16 ZeRO requires at least two ranks")
    if a.checkpoint_long_middle_only and a.mode not in NATIVE_DYNAMIC_PRESETS:
        raise ValueError("Middle-only checkpointing requires a dynamic student")
    if a.reuse_oracle_kl and (a.mode not in NATIVE_DYNAMIC_PRESETS or a.joint_vocab):
        raise ValueError("Oracle KL reuse needs a dynamic student with separate vocab projections")
    if a.math_pad_to_multiple < 1:
        raise ValueError("--math-pad-to-multiple must be positive")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    manifest = json.loads((a.data / "sft-data-manifest.json").read_text())
    if manifest["context"] != a.context:
        raise ValueError(f"Prepared SFT context {manifest['context']} != {a.context}")

    train_groups = torch.load(a.data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    subval_examples = torch.load(a.data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    row_width = manifest["row_width"]
    fw_train_rows = np.memmap(
        a.data / "fineweb-train-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_train_rows"], row_width),
    )
    fw_dev_rows = np.memmap(
        a.data / "fineweb-dev-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_dev_rows"], row_width),
    )

    global_math_micro = world * a.batch_math
    math_microbatches = build_epoch_schedule(
        train_groups,
        a.epochs,
        global_math_micro,
        a.math_micro_per_step,
        a.seed,
    )
    total_steps = len(math_microbatches) // a.math_micro_per_step
    if a.max_steps is not None:
        total_steps = min(total_steps, a.max_steps)
    batch_counts = (scheduled_math_counts(math_microbatches[:total_steps * a.math_micro_per_step], a.batch_math)
                    if a.precompute_batch_counts else None)
    benchmark = a.benchmark_warmup is not None
    if benchmark and (a.max_steps is None or not 0 <= a.benchmark_warmup < total_steps):
        raise ValueError("Benchmark timing needs --max-steps greater than --benchmark-warmup")
    if a.benchmark_eval and not benchmark:
        raise ValueError("--benchmark-eval requires --benchmark-warmup")
    warmup_steps = max(20, round(0.05 * total_steps))

    if a.bf16_zero:
        text_backbone = load_text_teacher(a.model)
    else:
        source = Qwen3_5ForConditionalGeneration.from_pretrained(
            a.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).eval()
        text_backbone = source.model.language_model
        del source
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk Gated DeltaNet kernel, got {kernel}")

    raw_model = NativeSkipLM(
        text_backbone,
        mode=a.mode,
        route_writer_grad=True,
        long_seq_ckpt_threshold=640,
    )
    dtype = torch.bfloat16 if a.bf16_zero else torch.float32
    raw_model = raw_model.requires_grad_(True).to(device=device, dtype=dtype).train()
    raw_model.checkpoint_vocab = a.vocab_checkpoint
    raw_model.joint_vocab = a.joint_vocab
    raw_model.reuse_oracle_kl = a.reuse_oracle_kl
    if a.checkpoint_long_middle_only:
        raw_model.checkpoint_middle_threshold = raw_model.long_seq_ckpt_threshold
        raw_model.long_seq_ckpt_threshold = float("inf")
    optimizer_options = dict(lr=a.lr, betas=(0.9, 0.95), weight_decay=a.weight_decay)
    if a.bf16_zero:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(raw_model.parameters(), optimizer_class=FP32MasterAdamW,
                                      parameters_as_bucket_view=True, **optimizer_options)
    else:
        opt = torch.optim.AdamW(raw_model.parameters(), fused=True, **optimizer_options)

    student = raw_model
    if world > 1:
        student = DistributedDataParallel(
            raw_model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )

    design = {
        "scheme": "scheme_a_native_skip",
        "mode": a.mode,
        "is_dynamic": raw_model.is_dynamic,
        "short_depth": raw_model.short_depth,
        "full_depth": raw_model.full_depth,
        "base_model": str(a.model.resolve()),
        "sft_data": str(a.data.resolve()),
        "context": a.context,
        "epochs": a.epochs,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "world": world,
        "batch_math": a.batch_math,
        "math_micro_per_step": a.math_micro_per_step,
        "math_pad_to_multiple": a.math_pad_to_multiple,
        "batch_fineweb": a.batch_fineweb,
        "math_questions_per_step": global_math_micro * a.math_micro_per_step,
        "fineweb_rows_per_step": world * a.batch_fineweb,
        "math_loss_weight": a.math_weight,
        "fineweb_loss_weight": round(1.0 - a.math_weight, 6),
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "weight_decay": a.weight_decay,
        "inter_weight": a.inter_weight if raw_model.is_dynamic else 0.0,
        "deep_weight": a.deep_weight if raw_model.is_dynamic else 1.0,
        "short_weight": a.short_weight if raw_model.is_dynamic else 0.0,
        "route_weight": a.route_weight if raw_model.is_dynamic else 0.0,
        "route_deep_rate": a.route_deep_rate if raw_model.is_dynamic else None,
        "router_mask_warmup_steps": a.router_mask_warmup if raw_model.is_dynamic else None,
        "gdn_kernel": kernel,
        "parameter_dtype": str(dtype),
        "bf16_zero": a.bf16_zero,
        "vocab_checkpoint": a.vocab_checkpoint,
        "joint_vocab": a.joint_vocab,
        "reuse_oracle_kl": a.reuse_oracle_kl,
        "precompute_batch_counts": a.precompute_batch_counts,
        "checkpoint_long_middle_only": a.checkpoint_long_middle_only,
        "params": sum(p.numel() for p in raw_model.parameters()),
        "device": torch.cuda.get_device_name(device),
        "seed": a.seed,
    }

    best_score = math.inf
    best_step = 0
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        if not benchmark or a.benchmark_eval:
            val0 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
            write_json(a.out / "subval-step-0.json", val0)
            print(f"[{a.mode}] step 0 subval:", json.dumps(val0), flush=True)
    if world > 1:
        dist.barrier()

    replay_schedule = build_replay_schedule(manifest, total_steps, world * a.batch_fineweb, a.seed)
    mask_rng = np.random.default_rng([a.seed, 1777, rank])

    tick = time.monotonic()
    cum_math_supervised = 0
    cum_fw_supervised = 0
    timed_input = 0
    timed_supervised = 0
    timed_start = None

    for step in range(1, total_steps + 1):
        if benchmark and step == a.benchmark_warmup + 1:
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            timed_start = time.monotonic()
        lr_now = cosine_lr(step, total_steps, warmup_steps, a.lr, a.lr_min)
        opt.param_groups[0]["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        local_math_batches = []
        local_math_valid = 0
        base_m = (step - 1) * a.math_micro_per_step
        for m in range(a.math_micro_per_step):
            g_micro = math_microbatches[base_m + m]
            rank_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
            inp_m, lbl_m, pmask_m = collate_math_with_prompt_mask(
                rank_slice, a.context, device, pad_to_multiple=a.math_pad_to_multiple)
            local_math_valid += sum(ex["full_ids"].numel() - ex["prompt_len"] for ex in rank_slice)
            local_math_batches.append((inp_m, lbl_m, pmask_m))

        if batch_counts is None:
            global_math_tok_t = torch.tensor(local_math_valid, device=device, dtype=torch.int64)
            if world > 1:
                dist.all_reduce(global_math_tok_t)
            global_math_tok = int(global_math_tok_t.item())
        else:
            global_math_tok = sum(total for total, _ in batch_counts[base_m : base_m + a.math_micro_per_step])
        cum_math_supervised += global_math_tok

        math_token_scale = a.math_weight * (world / max(global_math_tok, 1))

        step_math_deep_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_inter_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_short_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_route_sum = torch.zeros((), device=device, dtype=torch.float32)

        for micro, (inp_m, lbl_m, pmask_m) in enumerate(local_math_batches):
            use_router_mask = bool(step > a.router_mask_warmup and mask_rng.random() < 0.50)
            route_sizes = batch_counts[base_m + micro][1] if batch_counts is not None else None
            with student.no_sync() if world > 1 else nullcontext():
                tok_loss_sum, r_loss, st = forward_loss_native_skip(
                    student,
                    raw_model,
                    inp_m,
                    lbl_m,
                    pmask_m,
                    inter_weight=a.inter_weight,
                    deep_weight=a.deep_weight,
                    short_weight=a.short_weight,
                    route_deep_rate=a.route_deep_rate,
                    use_router_for_interleave=use_router_mask,
                    chunk=a.chunk,
                    training=True,
                    is_math_batch=True,
                    world=world,
                    device=device,
                    route_sizes=route_sizes,
                )
                scaled = tok_loss_sum * math_token_scale
                if raw_model.is_dynamic:
                    scaled = scaled + (a.route_weight / a.math_micro_per_step) * r_loss
                scaled.backward()

            step_math_deep_sum += st["deep_ce_sum"]
            if raw_model.is_dynamic:
                step_math_inter_sum += st["inter_ce_sum"]
                step_math_short_sum += st["short_ce_sum"]
                step_math_kl_sum += st["short_kl_sum"]
                step_route_sum += st["route_loss"] / a.math_micro_per_step

        # The final microbatch synchronizes gradients across DDP.
        fw_indices = replay_schedule[step - 1, rank * a.batch_fineweb : (rank + 1) * a.batch_fineweb]
        fw_arr = torch.as_tensor(fw_train_rows[fw_indices].astype(np.int64), device=device)
        fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
        fw_pmask = torch.zeros_like(fw_inp, dtype=torch.bool)
        fw_pmask[:, :128] = True
        fw_local_valid = int(fw_lbl.numel())
        cum_fw_supervised += fw_local_valid * world
        if timed_start is not None:
            timed_input += fw_inp.numel() + sum(inputs.numel() for inputs, _, _ in local_math_batches)
            timed_supervised += local_math_valid + fw_local_valid

        fw_weight = 1.0 - a.math_weight
        fw_loss_sum, fw_zero_route, fw_st = forward_loss_native_skip(
            student,
            raw_model,
            fw_inp,
            fw_lbl,
            fw_pmask,
            inter_weight=a.inter_weight,
            deep_weight=a.deep_weight,
            short_weight=a.short_weight,
            route_deep_rate=a.route_deep_rate,
            use_router_for_interleave=bool(step > a.router_mask_warmup),
            chunk=a.chunk,
            training=True,
            is_math_batch=False,
            world=world,
            device=device,
        )
        (fw_weight * (fw_loss_sum / fw_local_valid) + fw_zero_route).backward()

        grad_norm = (clip_bf16_grad_norm(student.parameters(), 1.) if a.bf16_zero
                     else torch.nn.utils.clip_grad_norm_(student.parameters(), 1.))
        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(f"Non-finite gradient norm at step {step} on {a.mode}")
        opt.step()

        if step == 1 or step % a.log_every == 0 or step == total_steps:
            metrics_vec = torch.stack(
                [
                    step_math_deep_sum,
                    step_math_inter_sum,
                    step_math_short_sum,
                    step_math_kl_sum,
                    step_route_sum,
                    fw_st["deep_ce_sum"],
                ]
            )
            if world > 1:
                dist.all_reduce(metrics_vec)
            if rank == 0:
                wall = time.monotonic() - tick
                m_deep = float(metrics_vec[0].item()) / global_math_tok
                fw_ce = float(metrics_vec[5].item()) / (fw_local_valid * world)
                row = {
                    "step": step,
                    "total_steps": total_steps,
                    "wall_sec": round(wall, 2),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "math_deep_ce": round(m_deep, 5),
                    "fineweb_1024_ce": round(fw_ce, 5),
                    "math_supervised_tokens": cum_math_supervised,
                    "fineweb_supervised_tokens": cum_fw_supervised,
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                }
                if raw_model.is_dynamic:
                    row.update(
                        math_inter_ce=round(float(metrics_vec[1].item()) / global_math_tok, 5),
                        math_short_ce=round(float(metrics_vec[2].item()) / global_math_tok, 5),
                        math_short_kl=round(float(metrics_vec[3].item()) / global_math_tok, 5),
                        route_loss=round(float(metrics_vec[4].item()) / world, 5),
                    )
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{a.mode}] {json.dumps(row)}", flush=True)

        if not benchmark and (step % a.eval_every == 0 or step == total_steps):
            if rank == 0:
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{step}.json", val)
                print(f"[{a.mode}] step {step} subval: {json.dumps(val)}", flush=True)
                sel_score = (
                    0.5 * val["subval_inter_ce"] + 0.5 * val["subval_deep_ce"]
                    if raw_model.is_dynamic
                    else val["subval_deep_ce"]
                )
                if sel_score <= best_score:
                    best_score = sel_score
                    best_step = step
                    save_checkpoint(a.out / "best.pt", raw_model, step, val, design)
                if step == total_steps:
                    save_checkpoint(a.out / "final.pt", raw_model, step, val, design)
                    write_json(
                        a.out / "done.json",
                        {
                            "mode": a.mode,
                            "total_steps": total_steps,
                            "best_step": best_step,
                            "best_selection_score": round(best_score, 6),
                            "final_subval": val,
                            "wall_seconds": round(time.monotonic() - tick, 2),
                            "math_supervised_tokens": cum_math_supervised,
                            "fineweb_supervised_tokens": cum_fw_supervised,
                        },
                    )
            if world > 1:
                dist.barrier()

    if benchmark:
        torch.cuda.synchronize(device)
        duration = torch.tensor(time.monotonic() - timed_start, device=device, dtype=torch.float64)
        counts = torch.tensor([timed_input, timed_supervised], device=device)
        peak = torch.tensor(torch.cuda.max_memory_reserved(device), device=device)
        if world > 1:
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            dist.all_reduce(counts)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank == 0:
            sample = torch.cat([p.detach().flatten()[::4093] for p in raw_model.parameters()])
            digest = hashlib.sha256(sample.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            elapsed = float(duration)
            input_tokens, supervised_tokens = counts.tolist()
            summary = dict(timed_steps=total_steps - a.benchmark_warmup, seconds=elapsed,
                           input_tokens=input_tokens, supervised_tokens=supervised_tokens,
                           input_tokens_per_second=input_tokens / elapsed,
                           supervised_tokens_per_second=supervised_tokens / elapsed,
                           max_reserved_gib=int(peak) / 2**30, sampled_weights_sha256=digest)
            write_json(a.out / "benchmark.json", summary)
            print(json.dumps(summary), flush=True)
            if a.benchmark_eval:
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{total_steps}.json", val)
                print(f"[{a.mode}] step {total_steps} subval: {json.dumps(val)}", flush=True)

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_launch(a):
    indices, uuids, leases = reserve_cards(len(a.devices), a.devices)
    try:
        prev_pp = os.environ.get("PYTHONPATH", "")
        pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=",".join(indices),
            OMP_NUM_THREADS="1",
            PYTHONPATH=pp,
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        torchrun_bin = Path(sys.executable).with_name("torchrun")
        cmd = [
            str(torchrun_bin),
            "--standalone",
            f"--nproc_per_node={len(indices)}",
            str(Path(__file__).resolve()),
            "worker",
            "--mode",
            a.mode,
            "--model",
            str(a.model),
            "--data",
            str(a.data),
            "--out",
            str(a.out),
            "--context",
            str(a.context),
            "--epochs",
            str(a.epochs),
            "--batch-math",
            str(a.batch_math),
            "--math-micro-per-step",
            str(a.math_micro_per_step),
            "--math-pad-to-multiple",
            str(a.math_pad_to_multiple),
            "--batch-fineweb",
            str(a.batch_fineweb),
            "--math-weight",
            str(a.math_weight),
            "--lr",
            str(a.lr),
            "--lr-min",
            str(a.lr_min),
            "--weight-decay",
            str(a.weight_decay),
            "--inter-weight",
            str(a.inter_weight),
            "--deep-weight",
            str(a.deep_weight),
            "--short-weight",
            str(a.short_weight),
            "--route-weight",
            str(a.route_weight),
            "--route-deep-rate",
            str(a.route_deep_rate),
            "--router-mask-warmup",
            str(a.router_mask_warmup),
            "--chunk",
            str(a.chunk),
            "--eval-every",
            str(a.eval_every),
            "--log-every",
            str(a.log_every),
            "--seed",
            str(a.seed),
        ]
        if a.max_steps is not None:
            cmd.extend(["--max-steps", str(a.max_steps)])
        if a.bf16_zero:
            cmd.append("--bf16-zero")
        if not a.vocab_checkpoint:
            cmd.append("--no-vocab-checkpoint")
        if a.joint_vocab:
            cmd.append("--joint-vocab")
        if a.reuse_oracle_kl:
            cmd.append("--reuse-oracle-kl")
        if a.precompute_batch_counts:
            cmd.append("--precompute-batch-counts")
        if a.checkpoint_long_middle_only:
            cmd.append("--checkpoint-long-middle-only")
        if a.benchmark_warmup is not None:
            cmd.extend(["--benchmark-warmup", str(a.benchmark_warmup)])
        if a.benchmark_eval:
            cmd.append("--benchmark-eval")
        print(f"[launch {a.mode}] Reserved GPUs indices={indices} uuids={uuids}", flush=True)
        subprocess.run(cmd, env=env, check=True)
    finally:
        for lease in leases:
            lease.close()


def add_worker_args(p):
    p.add_argument("--mode", choices=ALL_MODES, required=True)
    p.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    p.add_argument(
        "--data",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/tokenized"),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--bf16-zero", action="store_true", help="BF16 replicas and sharded FP32 AdamW")
    p.add_argument("--vocab-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--joint-vocab", action="store_true", help="Project three paths once per supervised chunk")
    p.add_argument("--reuse-oracle-kl", action="store_true", help="Reuse training KL to select interleaved tokens")
    p.add_argument("--precompute-batch-counts", action="store_true", help="Get math label counts from the shared schedule")
    p.add_argument("--checkpoint-long-middle-only", action="store_true",
                   help="Recompute only the optional Middle above the long-sequence threshold")
    p.add_argument("--benchmark-warmup", type=int, help="Time updates after this warmup, without checkpoint exports")
    p.add_argument("--benchmark-eval", action="store_true", help="Evaluate before and after the timed updates")
    p.add_argument("--batch-math", type=int, default=2)
    p.add_argument("--math-micro-per-step", type=int, default=5)
    p.add_argument("--math-pad-to-multiple", type=int, default=64,
                   help="Round up math training microbatches to this many positions")
    p.add_argument("--batch-fineweb", type=int, default=1)
    p.add_argument("--math-weight", type=float, default=0.80)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--lr-min", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--inter-weight", type=float, default=0.50)
    p.add_argument("--deep-weight", type=float, default=0.35)
    p.add_argument("--short-weight", type=float, default=0.15)
    p.add_argument("--route-weight", type=float, default=0.05)
    p.add_argument("--route-deep-rate", type=float, default=0.30)
    p.add_argument("--router-mask-warmup", type=int, default=200)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=3417)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    ln = sub.add_parser("launch")
    add_worker_args(ln)
    ln.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2])
    ln.set_defaults(run=run_launch)

    wk = sub.add_parser("worker")
    add_worker_args(wk)
    wk.set_defaults(run=run_worker)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

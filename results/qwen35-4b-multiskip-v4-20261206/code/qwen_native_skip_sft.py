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
from datetime import timedelta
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
    adamw_decay_groups,
    average_ranks,
    clip_bf16_grad_norm,
    configure_delta_kernel,
    configure_fla_convolution,
    load_text_teacher,
    stock_forward_fla_backward,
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
from qwen_native_skip import NATIVE_DYNAMIC_PRESETS, STATIC_PRESETS, NativeSkipLM, route_slot_count
from qwen_native_multiskip import MODE as MULTI_MODE, QUOTAS as MULTI_QUOTAS
from qwen_native_multiskip import NativeMultiSkipLM, evaluate_multiskip, multiskip_loss
from qwen_sft_resume import SFTRecovery, atomic_save, checkpoint_io


ALL_MODES = ("native24", "native32", *STATIC_PRESETS, *NATIVE_DYNAMIC_PRESETS, MULTI_MODE)


def save_eval_weights(out, raw_model, step, val, design, *, best, final, keep_step):
    aliases = [name for name, selected in (("best", best), ("final", final)) if selected]
    if keep_step:
        path = out / f"step-{step:04d}.pt"
        save_checkpoint(path, raw_model, step, val, design)
        for name in aliases:
            link = out / f".{name}.link"
            link.unlink(missing_ok=True)
            link.hardlink_to(path)
            link.replace(out / f"{name}.pt")
    else:
        for name in aliases:
            save_checkpoint(out / f"{name}.pt", raw_model, step, val, design)


def archive_weights(out, raw_model, step, val, design, *, final):
    path = out / ("final.pt" if final else f"step-{step:04d}.pt")
    if any(p.dtype != torch.bfloat16 for p in raw_model.parameters()):
        raise ValueError("Archived model parameters must be BF16")
    with checkpoint_io():
        atomic_save(path, {"model": raw_model.state_dict(), "step": step, "subval": val, "design": design})


def build_token_indices(labels, prompt_mask, device):
    """Keep model-space supervised indices and their decode subset in row-major order."""
    valid = (labels.reshape(-1) != -100).nonzero(as_tuple=True)[0]
    decode = (~prompt_mask.reshape(-1).index_select(0, valid)).nonzero(as_tuple=True)[0]
    packed = torch.cat((valid, decode)).to(device, non_blocking=True)
    return packed.split((valid.numel(), decode.numel()))


def collate_math_with_prompt_mask(examples, context, device, *, pad_to_multiple=64, with_token_indices=False):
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
    batch = (
        inputs.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        prompt_mask.to(device, non_blocking=True),
    )
    if with_token_indices:
        return (*batch, build_token_indices(labels, prompt_mask, device))
    return batch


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


def pair_equal_math_batches(batches, batch_per_rank, math_micros, context, alignment):
    """Build matching groups across ranks without moving questions between updates."""
    groups = []
    for start in range(0, len(batches), math_micros):
        unmatched = {}
        update = []
        for i, batch in enumerate(batches[start : start + math_micros]):
            widths = []
            for offset in range(0, len(batch), batch_per_rank):
                rows = batch[offset : offset + batch_per_rank]
                length = max(row["full_ids"].numel() - 1 for row in rows)
                widths.append(min(context, ((length + alignment - 1) // alignment) * alignment))
            if 2 * batch_per_rank * max(widths) > 1024:
                update.append((i,))
                continue
            key = tuple(widths)
            if key in unmatched:
                update.append((unmatched.pop(key), i))
            else:
                unmatched[key] = i
        update.extend((i,) for i in unmatched.values())
        groups.append(sorted(update))
    return groups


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
    writer_features=None,
    router_noise=None,
    token_indices=None,
    active_width=None,
    inter_kl_weight=0.0,
):
    if getattr(raw_model, "is_multiskip", False):
        return multiskip_loss(
            student, raw_model, inputs, labels, prompt_mask,
            inter_weight=inter_weight, deep_weight=deep_weight, short_weight=short_weight,
            use_router=use_router_for_interleave, chunk=chunk, training=training, is_math_batch=is_math_batch,
            token_indices=token_indices, router_noise=router_noise, inter_kl_weight=inter_kl_weight,
        )
    if token_indices is None:
        valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=True)[0]
        decode_positions = None
    else:
        valid_idx, decode_positions = token_indices
    gold_valid = labels.reshape(-1).index_select(0, valid_idx)
    n_valid = int(gold_valid.numel())
    weight = raw_model.embed_weight
    dual = raw_model.is_dynamic
    distill_inter = dual and training and is_math_batch and inter_kl_weight > 0.0
    checkpoint_vocab = training and getattr(raw_model, "checkpoint_vocab", True)
    decode_in_valid = (~prompt_mask.reshape(-1).index_select(0, valid_idx)
                       if dual and decode_positions is None else None)

    def select_decode(values):
        if decode_positions is not None:
            return values.index_select(0, decode_positions)
        return values.masked_select(decode_in_valid)

    auto_cfg = (
        {
            "labels": labels,
            "deep_rate": route_deep_rate,
            "use_router": use_router_for_interleave,
            "noise_std": 0.15,
            "chunk": chunk,
            "router_noise": router_noise,
        }
        if dual
        else None
    )
    if dual and decode_positions is not None:
        auto_cfg["decode_indices"] = valid_idx.index_select(0, decode_positions)
        if active_width is not None:
            auto_cfg["active_width"] = active_width
    prepared = []
    prepare_oracle_kl = None
    if dual and not use_router_for_interleave and getattr(raw_model, "reuse_oracle_kl", False):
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
                targets = (top_ids, target_logp) if distill_inter else ()
                prepared.append((ce_d, ce_s, kl_s, *targets))
            return select_decode(torch.cat([terms[2].detach() for terms in prepared]))

    with torch.autocast("cuda", dtype=torch.bfloat16):
        writer_args = {} if writer_features is None else {"writer_features": writer_features}
        if distill_inter:
            writer_args["return_active_mask"] = True
        paths = student(
            inputs,
            dual=dual,
            prompt_mask=prompt_mask,
            auto_interleave_cfg=auto_cfg,
            prepare_oracle_kl=prepare_oracle_kl,
            **writer_args,
        )
        deep, short, inter, scores = paths[:4]
        if distill_inter:
            skipped = (~paths[4] & ~prompt_mask).reshape(-1).index_select(0, valid_idx)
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
            kl_inter_parts = []
            joint_vocab = getattr(raw_model, "joint_vocab", False) and not distill_inter

            for offset in range(0, n_valid, chunk):
                sl = slice(offset, offset + chunk)
                gold = gold_valid[sl]
                if prepared:
                    ce_d, ce_s, kl_s, *targets = prepared[offset // chunk]
                    if distill_inter:
                        top_ids, target_logp = targets
                elif joint_vocab:
                    args = (deep_valid[sl], short_valid[sl], inter_valid[sl], weight, gold)
                    ce_d, ce_i, ce_s, kl_s = (checkpoint(joint_head_terms, *args, use_reentrant=False)
                                             if checkpoint_vocab else joint_head_terms(*args))
                elif checkpoint_vocab:
                    ce_d, top_ids, target_logp = checkpoint(
                        deep_ce_and_targets, deep_valid[sl], weight, gold, use_reentrant=False)
                    ce_s, kl_s = checkpoint(
                        short_kl_terms,
                        short_valid[sl],
                        weight,
                        top_ids,
                        target_logp,
                        gold,
                        use_reentrant=False,
                    )
                else:
                    ce_d, top_ids, target_logp = deep_ce_and_targets(deep_valid[sl], weight, gold)
                    ce_s, kl_s = short_kl_terms(short_valid[sl], weight, top_ids, target_logp, gold)
                if distill_inter:
                    args = (inter_valid[sl], weight, top_ids, target_logp, gold)
                    ce_i, kl_i = (checkpoint(short_kl_terms, *args, use_reentrant=False)
                                  if checkpoint_vocab else short_kl_terms(*args))
                    kl_inter_parts.append(kl_i)
                elif prepared or not joint_vocab:
                    args = (inter_valid[sl], weight, gold)
                    ce_i = (checkpoint(ce_only_terms, *args, use_reentrant=False)
                            if checkpoint_vocab else ce_only_terms(*args))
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
            scores_dec = select_decode(scores_valid)
            kl_dec = select_decode(kl_short_vec)
            ce_diff_dec = select_decode(ce_short_vec - ce_deep_vec)

            if is_math_batch or (training and getattr(raw_model, "seam_only", False)):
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
            token_loss = token_loss_vec.sum()
            if distill_inter:
                kl_sum = (torch.cat(kl_inter_parts) * skipped).sum()
                kl_count = skipped.sum()
                token_loss = token_loss + inter_kl_weight * n_valid * (kl_sum / kl_count.clamp_min(1))
                stats.update(inter_kl_sum=kl_sum.detach(), inter_kl_tokens=kl_count)
            return token_loss, r_loss, stats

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
    if getattr(raw_model, "is_multiskip", False):
        return evaluate_multiskip(raw_model, subval_examples, fw_dev_rows, a, device, collate_math_with_prompt_mask)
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
    if a.gsm8k_weight < 1 or a.inter_kl_weight < 0:
        raise ValueError("GSM8K weight must be positive and interleaved KL weight nonnegative")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if a.bf16_zero and world < 2:
        raise ValueError("BF16 ZeRO requires at least two ranks")
    if a.fla_conv_backward and not a.bf16_zero:
        raise ValueError("--fla-conv-backward requires BF16 replicas (--bf16-zero)")
    if a.seam_with_math and not a.seam_only:
        raise ValueError("--seam-with-math requires --seam-only")
    if a.resume_every < 0 or (a.resume_every and not a.bf16_zero):
        raise ValueError("Resume checkpoints require BF16 ZeRO and a positive interval")
    if a.archive_steps is not None and not a.bf16_zero:
        raise ValueError("BF16 archives require --bf16-zero")
    if (a.checkpoint_long_middle_only or a.long_middle_checkpoint) and a.mode not in NATIVE_DYNAMIC_PRESETS:
        raise ValueError("Middle-only checkpointing requires a dynamic student")
    if a.reuse_oracle_kl and (a.mode not in NATIVE_DYNAMIC_PRESETS or a.joint_vocab):
        raise ValueError("Oracle KL reuse needs a dynamic student with separate vocab projections")
    if a.pair_equal_writer and a.mode not in NATIVE_DYNAMIC_PRESETS:
        raise ValueError("Paired Writer batches require a dynamic student")
    if a.prefetch_route_width and (a.mode not in NATIVE_DYNAMIC_PRESETS or not a.precompute_token_indices):
        raise ValueError("Prefetching route width requires a dynamic student and precomputed token indices")
    if a.online_tail_mode != "separate" and a.mode not in NATIVE_DYNAMIC_PRESETS:
        raise ValueError("Packing online Tail batches requires a dynamic student")
    if a.math_pad_to_multiple < 1:
        raise ValueError("--math-pad-to-multiple must be positive")
    if a.replay_micro_per_step < 1:
        raise ValueError("--replay-micro-per-step must be positive")
    if a.seam_only and (not a.max_steps or a.pair_equal_writer or a.init_checkpoint):
        raise ValueError("Seam-only expects --max-steps and starts from the base model")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    gemm_table_sha256 = None
    if a.gemm_table is not None:
        if not torch.version.hip:
            raise ValueError("--gemm-table requires ROCm")
        from torch.cuda import tunable

        tunable.enable(True)
        tunable.tuning_enable(False)
        if not tunable.read_file(str(a.gemm_table)) or not tunable.get_results():
            raise ValueError(f"No valid GEMM entries in {a.gemm_table}")
        gemm_table_sha256 = hashlib.sha256(a.gemm_table.read_bytes()).hexdigest()
    if world > 1:
        options = {"timeout": timedelta(minutes=30)} if a.resume_every else {}
        dist.init_process_group("nccl", device_id=device, **options)

    manifest = json.loads((a.data / "sft-data-manifest.json").read_text())
    if manifest["context"] != a.context:
        raise ValueError(f"Prepared SFT context {manifest['context']} != {a.context}")

    subval_examples = torch.load(a.data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    if a.multiskip_calibration is not None:
        if a.mode != MULTI_MODE:
            raise ValueError("--multiskip-calibration requires the nested route mode")
        calibration = json.loads(a.multiskip_calibration.read_text())
        keep = set(calibration["keep_ids"])
        subval_examples = [row for row in subval_examples if row["id"] in keep]
        if len(keep) != len(calibration["keep_ids"]) or len(subval_examples) != len(keep):
            raise ValueError("The clean calibration IDs do not match the tokenized sub-val")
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
    replay_only = a.seam_only and not a.seam_with_math
    math_micros = 0 if replay_only else a.math_micro_per_step
    if replay_only:
        math_microbatches = []
        total_steps = a.max_steps
    else:
        train_groups = torch.load(a.data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
        if a.gsm8k_weight > 1:
            gsm8k_groups = [group for group in train_groups if group[0]["dataset"] == "gsm8k"]
            train_groups.extend(gsm8k_groups * (a.gsm8k_weight - 1))
        math_microbatches = build_epoch_schedule(train_groups, a.epochs, global_math_micro, math_micros, a.seed)
        total_steps = len(math_microbatches) // math_micros
        if a.max_steps is not None:
            total_steps = min(total_steps, a.max_steps)
        math_microbatches = math_microbatches[:total_steps * math_micros]
    if total_steps < 1:
        raise ValueError("The training schedule is empty")
    batch_counts = (scheduled_math_counts(math_microbatches, a.batch_math)
                    if a.precompute_batch_counts or a.pair_equal_writer else None)
    writer_groups = (pair_equal_math_batches(math_microbatches, a.batch_math, math_micros,
                                             a.context, a.math_pad_to_multiple)
                     if a.pair_equal_writer else None)
    benchmark = a.benchmark_warmup is not None
    if benchmark and (a.max_steps is None or not 0 <= a.benchmark_warmup < total_steps):
        raise ValueError("Benchmark timing needs --max-steps greater than --benchmark-warmup")
    if a.benchmark_eval and not benchmark:
        raise ValueError("--benchmark-eval requires --benchmark-warmup")
    if benchmark and (a.resume_every or a.archive_steps is not None):
        raise ValueError("Benchmark timing cannot write recovery or archived weights")
    if a.stop_after_step is not None and (
        not a.resume_every or not 0 < a.stop_after_step < total_steps or a.stop_after_step % a.resume_every
    ):
        raise ValueError("The stop step must be a recovery milestone before the last step")
    archives = set(a.archive_steps or ())
    if any(not 0 < step <= total_steps for step in archives):
        raise ValueError("Archive steps must be inside the training schedule")
    warmup_steps = a.warmup_steps if a.warmup_steps is not None else max(20, round(0.05 * total_steps))
    if warmup_steps < 0:
        raise ValueError("--warmup-steps cannot be negative")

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

    if a.mode == MULTI_MODE:
        if a.pair_equal_writer or a.online_tail_mode != "separate" or not a.bf16_zero:
            raise ValueError("The nested training worker requires separate tails and --bf16-zero")
        raw_model = NativeMultiSkipLM(text_backbone, route_writer_grad=True,
                                      long_seq_ckpt_threshold=a.multiskip_checkpoint_threshold)
    else:
        raw_model = NativeSkipLM(text_backbone, mode=a.mode, route_writer_grad=True, long_seq_ckpt_threshold=640)
    dtype = torch.bfloat16 if a.bf16_zero else torch.float32
    raw_model.requires_grad_(True)
    if a.seam_only:
        raw_model.freeze_for_seam()
    if a.init_checkpoint is not None:
        initial = torch.load(a.init_checkpoint, map_location="cpu", mmap=True, weights_only=True)
        if initial["design"]["mode"] != a.mode:
            raise ValueError("Initial checkpoint and student use different layer layouts")
        raw_model.load_state_dict(initial["model"], strict=True)
        del initial
    raw_model = raw_model.to(device=device, dtype=dtype).train()
    original_convs = (configure_fla_convolution(raw_model, implementation=stock_forward_fla_backward)
                      if a.fla_conv_backward else ())
    raw_model.checkpoint_vocab = a.vocab_checkpoint
    raw_model.joint_vocab = a.joint_vocab
    raw_model.reuse_oracle_kl = a.reuse_oracle_kl
    raw_model.prefetch_route_width = a.prefetch_route_width
    raw_model.online_tail_mode = a.online_tail_mode
    if a.checkpoint_long_middle_only or a.long_middle_checkpoint:
        if a.long_middle_checkpoint != "none":
            raw_model.checkpoint_middle_threshold = raw_model.long_seq_ckpt_threshold
        raw_model.long_seq_ckpt_threshold = float("inf")
        raw_model.checkpoint_interleaved_middle = a.long_middle_checkpoint != "deep-only"
    trainable = [p for p in raw_model.parameters() if p.requires_grad]
    groups = adamw_decay_groups(trainable, a.weight_decay)
    optimizer_options = dict(lr=a.lr, betas=(0.9, 0.95))
    if a.bf16_zero:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(groups, optimizer_class=FP32MasterAdamW,
                                      parameters_as_bucket_view=True, **optimizer_options)
    else:
        opt = torch.optim.AdamW(groups, fused=True, **optimizer_options)

    student = raw_model
    if world > 1:
        student = DistributedDataParallel(
            raw_model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )

    math_weight = 0.0 if replay_only else a.math_weight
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
        "math_micro_per_step": math_micros,
        "math_pad_to_multiple": a.math_pad_to_multiple,
        "batch_fineweb": a.batch_fineweb,
        "math_questions_per_step": global_math_micro * math_micros,
        "gsm8k_weight": a.gsm8k_weight,
        "fineweb_rows_per_step": world * a.batch_fineweb * a.replay_micro_per_step,
        "math_loss_weight": math_weight,
        "fineweb_loss_weight": round(1.0 - math_weight, 6),
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "weight_decay": a.weight_decay,
        "weight_decay_min_ndim": 2,
        "inter_weight": a.inter_weight if raw_model.is_dynamic else 0.0,
        "deep_weight": a.deep_weight if raw_model.is_dynamic else 1.0,
        "short_weight": a.short_weight if raw_model.is_dynamic else 0.0,
        "inter_kl_weight": a.inter_kl_weight if raw_model.is_dynamic else 0.0,
        "route_weight": a.route_weight if raw_model.is_dynamic else 0.0,
        "route_deep_rate": a.route_deep_rate if raw_model.is_dynamic else None,
        "router_mask_warmup_steps": a.router_mask_warmup if raw_model.is_dynamic else None,
        "gdn_kernel": kernel,
        "parameter_dtype": str(dtype),
        "bf16_zero": a.bf16_zero,
        "fla_conv_backward": a.fla_conv_backward,
        "vocab_checkpoint": a.vocab_checkpoint,
        "joint_vocab": a.joint_vocab,
        "reuse_oracle_kl": a.reuse_oracle_kl,
        "precompute_batch_counts": a.precompute_batch_counts,
        "gemm_table_sha256": gemm_table_sha256,
        "pair_equal_writer": a.pair_equal_writer,
        "scheduled_writer_pairs": sum(len(group) == 2 for step_groups in writer_groups for group in step_groups)
        if writer_groups is not None else 0,
        "checkpoint_long_middle_only": a.checkpoint_long_middle_only,
        "params": sum(p.numel() for p in raw_model.parameters()),
        "trainable_params": sum(p.numel() for p in trainable),
        "seam_only": a.seam_only,
        "seam_with_math": a.seam_with_math,
        "init_checkpoint": str(a.init_checkpoint.resolve()) if a.init_checkpoint is not None else None,
        "device": torch.cuda.get_device_name(device),
        "seed": a.seed,
    }
    if a.long_middle_checkpoint:
        design["long_middle_checkpoint"] = a.long_middle_checkpoint
    if a.mode == MULTI_MODE:
        design.update(nested_quotas=MULTI_QUOTAS,
                      multiskip_checkpoint_threshold=a.multiskip_checkpoint_threshold,
                      multiskip_calibration_sha256=(hashlib.sha256(a.multiskip_calibration.read_bytes()).hexdigest()
                                                    if a.multiskip_calibration else None),
                      router_target="smooth_l1_log1p_remaining_kl",
                      seam_objective="equal_weight_four_pure_paths")
    if a.precompute_token_indices:
        design["precompute_token_indices"] = True
    if a.prefetch_route_width:
        design["prefetch_route_width"] = True
    if a.cache_math_batches:
        design["cache_math_batches"] = True
    if a.online_tail_mode != "separate":
        design["online_tail_mode"] = a.online_tail_mode
    if a.keep_eval_checkpoints:
        design["retained_checkpoint_every"] = a.eval_every
    if a.archive_steps is not None:
        design["archive_steps"] = sorted(archives | {total_steps})
    if a.resume_every:
        design["resume_every"] = a.resume_every
        design["data_manifest_sha256"] = hashlib.sha256((a.data / "sft-data-manifest.json").read_bytes()).hexdigest()
        for name in ("input_manifest_sha256", "init_checkpoint_sha256", "code_manifest_sha256"):
            if value := os.environ.get(f"SKIPLLM_{name.upper()}"):
                design[name] = value

    mask_rng = np.random.default_rng([a.seed, 1777, rank])
    recovery = None
    resumed = None
    if a.resume_every:
        signature = hashlib.sha256(json.dumps([design, a.chunk, a.eval_every, a.eval_batch],
                                              sort_keys=True).encode()).hexdigest()
        recovery = SFTRecovery(a.out, signature, rank, world, device)
        resumed = recovery.restore(raw_model, opt, mask_rng)

    best_score = math.inf
    best_step = 0
    start_step = 1
    if resumed:
        best_score = resumed["best_score"] if resumed["best_score"] is not None else math.inf
        best_step = resumed["best_step"]
        start_step = resumed["step"] + 1
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        if resumed:
            curve = a.out / "curve.jsonl"
            if curve.is_file():
                lines = curve.read_text().splitlines(keepends=True)
                retained = []
                for line in lines:
                    if not line.endswith("\n") or json.loads(line)["step"] >= start_step:
                        break
                    retained.append(line)
                temporary = curve.with_suffix(".tmp")
                temporary.write_text("".join(retained))
                temporary.replace(curve)
            print(f"[{a.mode}] Resuming at step {start_step}/{total_steps}", flush=True)
        elif not benchmark or a.benchmark_eval:
            val0 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
            write_json(a.out / "subval-step-0.json", val0)
            print(f"[{a.mode}] step 0 subval:", json.dumps(val0), flush=True)
    if world > 1:
        dist.barrier()

    replay_schedule = build_replay_schedule(manifest, total_steps, design["fineweb_rows_per_step"], a.seed)
    replay_schedule = replay_schedule.reshape(total_steps, a.replay_micro_per_step, world, a.batch_fineweb)

    def math_batch(index):
        g_micro = math_microbatches[index]
        rank_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
        batch = collate_math_with_prompt_mask(
            rank_slice, a.context, device, pad_to_multiple=a.math_pad_to_multiple,
            with_token_indices=a.precompute_token_indices,
        )
        return batch, sum(ex["full_ids"].numel() - ex["prompt_len"] for ex in rank_slice)

    if a.cache_math_batches:
        cache_started = time.monotonic()
        math_cache = [math_batch(i) for i in range(len(math_microbatches))]
        torch.cuda.synchronize(device)
        cache_build_seconds = time.monotonic() - cache_started
        cache_bytes = sum(
            tensor.numel() * tensor.element_size()
            for batch, _ in math_cache
            for tensor in (*batch[:3], *(batch[3] if a.precompute_token_indices else ()))
        )
        record = dict(rank=rank, math_cache_batches=len(math_cache),
                      math_cache_bytes=cache_bytes, math_cache_build_seconds=cache_build_seconds)
        print(json.dumps(record) + "\n", end="", flush=True)
    else:
        math_cache = None

    tick = time.monotonic() - (resumed["wall_seconds"] if resumed else 0)
    cum_math_supervised = resumed["math_supervised_tokens"] if resumed else 0
    cum_fw_supervised = resumed["fineweb_supervised_tokens"] if resumed else 0
    timed_input = 0
    timed_supervised = 0
    timed_writer_pairs = 0
    timed_start = None

    for step in range(start_step, total_steps + 1):
        if benchmark and step == a.benchmark_warmup + 1:
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize(device)
            timed_start = time.monotonic()
        lr_now = cosine_lr(step, total_steps, warmup_steps, a.lr, a.lr_min)
        for group in opt.param_groups:
            group["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        base_m = (step - 1) * math_micros
        end_m = base_m + math_micros
        batches = (math_cache[base_m:end_m] if math_cache is not None
                   else [math_batch(index) for index in range(base_m, end_m)])
        local_math_batches = [batch for batch, _ in batches]
        local_math_valid = sum(count for _, count in batches)

        if replay_only:
            global_math_tok = 0
        elif not a.precompute_batch_counts:
            global_math_tok_t = torch.tensor(local_math_valid, device=device, dtype=torch.int64)
            if world > 1:
                dist.all_reduce(global_math_tok_t)
            global_math_tok = int(global_math_tok_t.item())
        else:
            global_math_tok = sum(total for total, _ in batch_counts[base_m : base_m + a.math_micro_per_step])
        cum_math_supervised += global_math_tok

        math_token_scale = math_weight * (world / max(global_math_tok, 1))

        step_math_deep_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_inter_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_short_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_route_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_inter_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_inter_kl_tokens = torch.zeros((), device=device, dtype=torch.long)

        use_router = [bool(step > a.router_mask_warmup and mask_rng.random() < 0.50)
                      for _ in local_math_batches]
        groups = writer_groups[step - 1] if writer_groups is not None else [(m,) for m in range(len(local_math_batches))]
        router_noises = [None] * len(local_math_batches)
        if writer_groups is not None:
            # Preserve the original microbatch order of the router's random draws.
            for micro, online in enumerate(use_router):
                if online:
                    count = batch_counts[base_m + micro][1][rank]
                    router_noises[micro] = torch.randn(count, dtype=torch.float32, device=device)
        for group in groups:
            with student.no_sync() if world > 1 else nullcontext():
                states = (None,)
                if len(group) == 2:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hidden, rotary, positions = raw_model.paired_writer_features(
                            *(local_math_batches[i][0] for i in group))
                    parts = [part.detach().requires_grad_() for part in hidden.chunk(2)]
                    cos, sin = rotary
                    states = tuple((h, (c, s), pos) for h, c, s, pos in
                                   zip(parts, cos.chunk(2), sin.chunk(2), positions.chunk(2), strict=True))
                for micro, writer_state in zip(group, states, strict=True):
                    batch = local_math_batches[micro]
                    inp_m, lbl_m, pmask_m = batch[:3]
                    route_sizes = batch_counts[base_m + micro][1] if a.precompute_batch_counts else None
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
                        use_router_for_interleave=use_router[micro],
                        chunk=a.chunk,
                        training=True,
                        is_math_batch=True,
                        world=world,
                        device=device,
                        route_sizes=route_sizes,
                        writer_features=writer_state,
                        router_noise=router_noises[micro],
                        token_indices=batch[3] if a.precompute_token_indices else None,
                        inter_kl_weight=a.inter_kl_weight,
                    )
                    scaled = tok_loss_sum * math_token_scale
                    if raw_model.is_dynamic:
                        scaled = scaled + (a.route_weight / math_micros) * r_loss
                    scaled.backward()
                    step_math_deep_sum += st["deep_ce_sum"]
                    if raw_model.is_dynamic:
                        step_math_inter_sum += st["inter_ce_sum"]
                        step_math_short_sum += st["short_ce_sum"]
                        step_math_kl_sum += st["short_kl_sum"]
                        step_route_sum += st["route_loss"] / math_micros
                        if a.inter_kl_weight > 0:
                            step_inter_kl_sum += st["inter_kl_sum"]
                            step_inter_kl_tokens += st["inter_kl_tokens"]
                if len(group) == 2:
                    # Free each Reader graph before sending both cotangents through the shared Writer.
                    hidden.backward(torch.cat([part.grad for part in parts]))
                    if timed_start is not None:
                        timed_writer_pairs += 1

        # Only the final replay microbatch synchronizes the DDP gradients.
        replay_count = a.replay_micro_per_step
        fw_local_valid = 0
        fw_ce_sum = None
        for micro, indices in enumerate(replay_schedule[step - 1, :, rank]):
            with student.no_sync() if world > 1 and micro + 1 < replay_count else nullcontext():
                fw_arr = torch.as_tensor(fw_train_rows[indices].astype(np.int64), device=device)
                fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
                fw_pmask = torch.zeros_like(fw_inp, dtype=torch.bool)
                fw_pmask[:, :128] = True
                n_valid = fw_lbl.numel()
                fw_token_indices = None
                fw_active_width = None
                if a.precompute_token_indices:
                    valid = torch.arange(n_valid, device=device)
                    decode = valid.view_as(fw_lbl)[:, 128:].reshape(-1)
                    fw_token_indices = (valid, decode)
                    if fw_lbl.size(0) == 1:
                        prompt_tokens = min(fw_lbl.size(1), 128)
                        fw_active_width = max(1, prompt_tokens + route_slot_count(decode.numel(), a.route_deep_rate))
                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(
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
                    token_indices=fw_token_indices,
                    active_width=fw_active_width,
                )
                route_term = a.route_weight * fw_route if a.seam_only else fw_route
                loss = (1.0 - math_weight) * (fw_loss_sum / n_valid) + route_term
                (loss / replay_count if replay_count > 1 else loss).backward()
                fw_local_valid += n_valid
                fw_ce_sum = fw_st["deep_ce_sum"] if fw_ce_sum is None else fw_ce_sum + fw_st["deep_ce_sum"]
                if a.seam_only and raw_model.is_dynamic:
                    step_route_sum += fw_st["route_loss"] / replay_count
        cum_fw_supervised += fw_local_valid * world
        if timed_start is not None:
            timed_input += fw_local_valid + sum(batch[0].numel() for batch in local_math_batches)
            timed_supervised += local_math_valid + fw_local_valid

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
                    fw_ce_sum,
                    step_inter_kl_sum,
                    step_inter_kl_tokens.float(),
                ]
            )
            if world > 1:
                dist.all_reduce(metrics_vec)
            if rank == 0:
                wall = time.monotonic() - tick
                fw_ce = float(metrics_vec[5].item()) / (fw_local_valid * world)
                row = {
                    "step": step,
                    "total_steps": total_steps,
                    "wall_sec": round(wall, 2),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "math_supervised_tokens": cum_math_supervised,
                    "fineweb_supervised_tokens": cum_fw_supervised,
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                }
                if replay_only:
                    row["preadapt_replay_1024_ce"] = round(fw_ce, 5)
                else:
                    row["fineweb_1024_ce"] = round(fw_ce, 5)
                    row["math_deep_ce"] = round(float(metrics_vec[0].item()) / global_math_tok, 5)
                if raw_model.is_dynamic:
                    row["route_loss"] = round(float(metrics_vec[4].item()) / world, 5)
                    if global_math_tok:
                        row.update(
                            math_inter_ce=round(float(metrics_vec[1].item()) / global_math_tok, 5),
                            math_short_ce=round(float(metrics_vec[2].item()) / global_math_tok, 5),
                            math_short_kl=round(float(metrics_vec[3].item()) / global_math_tok, 5),
                        )
                        if a.inter_kl_weight > 0:
                            skipped_tokens = int(metrics_vec[7].item())
                            row["math_inter_kl_tokens"] = skipped_tokens
                            row["math_inter_kl"] = round(float(metrics_vec[6].item()) / max(1, skipped_tokens), 5)
                        if a.mode == MULTI_MODE and a.seam_only:
                            row.pop("math_inter_ce")
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{a.mode}] {json.dumps(row)}", flush=True)

        if not benchmark and (step % a.eval_every == 0 or step in archives or step == total_steps):
            if rank == 0:
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{step}.json", val)
                print(f"[{a.mode}] step {step} subval: {json.dumps(val)}", flush=True)
                sel_score = (
                    0.5 * val["subval_inter_ce"] + 0.5 * val["subval_deep_ce"]
                    if raw_model.is_dynamic
                    else val["subval_deep_ce"]
                )
                is_best = sel_score <= best_score
                is_final = step == total_steps
                if is_best:
                    best_score = sel_score
                    best_step = step
                if a.archive_steps is None:
                    save_eval_weights(a.out, raw_model, step, val, design, best=is_best, final=is_final,
                                      keep_step=a.keep_eval_checkpoints)
                elif step in archives or is_final:
                    archive_weights(a.out, raw_model, step, val, design, final=is_final)
                if is_final:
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

        if recovery is not None and step % a.resume_every == 0 and step != total_steps:
            recovery.save(raw_model, opt, mask_rng, {
                "step": step, "best_step": best_step, "best_score": best_score if math.isfinite(best_score) else None,
                "math_supervised_tokens": cum_math_supervised, "fineweb_supervised_tokens": cum_fw_supervised,
                "wall_seconds": time.monotonic() - tick,
            })
            if rank == 0:
                print(f"[{a.mode}] Published recovery step {step}", flush=True)
        if step == a.stop_after_step:
            break

    if benchmark:
        torch.cuda.synchronize(device)
        duration = torch.tensor(time.monotonic() - timed_start, device=device, dtype=torch.float64)
        counts = torch.tensor([timed_input, timed_supervised], device=device)
        peaks = torch.tensor(
            [torch.cuda.max_memory_reserved(device), torch.cuda.max_memory_allocated(device)], device=device
        )
        if a.prefetch_route_width:
            record = dict(rank=rank, prefetched_route_widths=raw_model.prefetched_route_widths)
            print(json.dumps(record) + "\n", end="", flush=True)
        if world > 1:
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            dist.all_reduce(counts)
            dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
        if rank == 0:
            sample = torch.cat([p.detach().flatten()[::4093] for p in raw_model.parameters()])
            digest = hashlib.sha256(sample.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            elapsed = float(duration)
            input_tokens, supervised_tokens = counts.tolist()
            reserved, allocated = peaks.tolist()
            summary = dict(timed_steps=total_steps - a.benchmark_warmup, seconds=elapsed,
                           input_tokens=input_tokens, supervised_tokens=supervised_tokens,
                           writer_pairs=timed_writer_pairs,
                           input_tokens_per_second=input_tokens / elapsed,
                           supervised_tokens_per_second=supervised_tokens / elapsed,
                           max_reserved_gib=reserved / 2**30, max_allocated_gib=allocated / 2**30,
                           sampled_weights_sha256=digest)
            write_json(a.out / "benchmark.json", summary)
            print(json.dumps(summary), flush=True)
            if a.benchmark_eval:
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{total_steps}.json", val)
                print(f"[{a.mode}] step {total_steps} subval: {json.dumps(val)}", flush=True)

    if a.online_tail_mode != "separate":
        print(json.dumps(dict(rank=rank, online_tail_mode=a.online_tail_mode,
                              online_tail_batches=raw_model.online_tail_batches,
                              online_tail_split_projections=raw_model.online_tail_split_projections)), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    for owner, name, original in reversed(original_convs):
        setattr(owner, name, original)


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
            "--inter-kl-weight",
            str(a.inter_kl_weight),
            "--gsm8k-weight",
            str(a.gsm8k_weight),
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
        if a.seam_only:
            cmd.append("--seam-only")
        if a.seam_with_math:
            cmd.append("--seam-with-math")
        if a.archive_steps is not None:
            cmd.extend(["--archive-steps", *map(str, a.archive_steps)])
        if a.resume_every:
            cmd.extend(["--resume-every", str(a.resume_every)])
        if a.stop_after_step is not None:
            cmd.extend(["--stop-after-step", str(a.stop_after_step)])
        if a.init_checkpoint is not None:
            cmd.extend(["--init-checkpoint", str(a.init_checkpoint)])
        if a.warmup_steps is not None:
            cmd.extend(["--warmup-steps", str(a.warmup_steps)])
        if a.replay_micro_per_step != 1:
            cmd.extend(["--replay-micro-per-step", str(a.replay_micro_per_step)])
        if a.bf16_zero:
            cmd.append("--bf16-zero")
        if a.fla_conv_backward:
            cmd.append("--fla-conv-backward")
        if not a.vocab_checkpoint:
            cmd.append("--no-vocab-checkpoint")
        if a.joint_vocab:
            cmd.append("--joint-vocab")
        if a.reuse_oracle_kl:
            cmd.append("--reuse-oracle-kl")
        if a.precompute_batch_counts:
            cmd.append("--precompute-batch-counts")
        if a.precompute_token_indices:
            cmd.append("--precompute-token-indices")
        if a.prefetch_route_width:
            cmd.append("--prefetch-route-width")
        if a.online_tail_mode != "separate":
            cmd.extend(("--online-tail-mode", a.online_tail_mode))
        if a.cache_math_batches:
            cmd.append("--cache-math-batches")
        if a.pair_equal_writer:
            cmd.append("--pair-equal-writer")
        if a.gemm_table is not None:
            cmd.extend(["--gemm-table", str(a.gemm_table)])
        if a.checkpoint_long_middle_only:
            cmd.append("--checkpoint-long-middle-only")
        if a.long_middle_checkpoint:
            cmd.extend(["--long-middle-checkpoint", a.long_middle_checkpoint])
        if a.mode == MULTI_MODE:
            cmd.extend(("--multiskip-checkpoint-threshold", str(a.multiskip_checkpoint_threshold)))
        if a.multiskip_calibration is not None:
            cmd.extend(("--multiskip-calibration", str(a.multiskip_calibration)))
        if a.benchmark_warmup is not None:
            cmd.extend(["--benchmark-warmup", str(a.benchmark_warmup)])
        if a.benchmark_eval:
            cmd.append("--benchmark-eval")
        if a.keep_eval_checkpoints:
            cmd.append("--keep-eval-checkpoints")
        print(f"[launch {a.mode}] Reserved GPUs indices={indices} uuids={uuids}", flush=True)
        subprocess.run(cmd, env=env, check=True)
    finally:
        for lease in leases:
            lease.close()


def add_worker_args(p):
    p.add_argument("--mode", choices=ALL_MODES, required=True)
    p.add_argument("--multiskip-calibration", type=Path, help="Use the sealed clean sub-val ID list for nested quotas")
    p.add_argument("--multiskip-checkpoint-threshold", type=int, default=640,
                   help="Recompute Writer and Middle above this sequence length in the nested arm")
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
    p.add_argument("--seam-only", action="store_true", help="Freeze through the seam and train on replay only")
    p.add_argument("--seam-with-math", action="store_true", help="Use the math and replay mixture with --seam-only")
    p.add_argument("--archive-steps", nargs="*", type=int, help="Write atomic BF16 archives at these steps and final")
    p.add_argument("--resume-every", type=int, default=0, help="Rotate a sharded recovery checkpoint at this interval")
    p.add_argument("--stop-after-step", type=int, help="Exit after this recovery checkpoint for a restart check")
    p.add_argument("--init-checkpoint", type=Path, help="Load student weights before creating a fresh optimizer")
    p.add_argument("--bf16-zero", action="store_true", help="BF16 replicas and sharded FP32 AdamW")
    p.add_argument("--fla-conv-backward", action="store_true",
                   help="Keep PyTorch Conv1d forward and use FLA's linear convolution backward")
    p.add_argument("--vocab-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--joint-vocab", action="store_true", help="Project three paths once per supervised chunk")
    p.add_argument("--reuse-oracle-kl", action="store_true", help="Reuse training KL to select interleaved tokens")
    p.add_argument("--precompute-batch-counts", action="store_true", help="Get math label counts from the shared schedule")
    p.add_argument("--precompute-token-indices", action="store_true",
                   help="Select supervised and decode positions before training forwards")
    p.add_argument("--prefetch-route-width", action="store_true",
                   help="Read online route width before deep and short Reader forwards")
    p.add_argument("--online-tail-mode", choices=("separate", "packed", "split-projections"), default="separate",
                   help="Batch the three Tail paths during online routing, optionally preserving GEMM shapes")
    p.add_argument("--cache-math-batches", action="store_true",
                   help="Prepare the assigned math microbatches on the local GPU once at startup")
    p.add_argument("--pair-equal-writer", action="store_true", help="Share Writer passes for equal math microbatches")
    p.add_argument("--gemm-table", type=Path, help="Load a validated ROCm TunableOp table")
    p.add_argument("--checkpoint-long-middle-only", action="store_true",
                   help="Recompute only the optional Middle above the long-sequence threshold")
    p.add_argument("--long-middle-checkpoint", choices=("deep-only", "none"),
                   help="Recompute only the full-depth middle, or keep both middle paths in memory")
    p.add_argument("--benchmark-warmup", type=int, help="Time updates after this warmup, without checkpoint exports")
    p.add_argument("--benchmark-eval", action="store_true", help="Evaluate before and after the timed updates")
    p.add_argument("--batch-math", type=int, default=2)
    p.add_argument("--math-micro-per-step", type=int, default=5)
    p.add_argument("--math-pad-to-multiple", type=int, default=64,
                   help="Round up math training microbatches to this many positions")
    p.add_argument("--batch-fineweb", type=int, default=1)
    p.add_argument("--replay-micro-per-step", type=int, default=1)
    p.add_argument("--math-weight", type=float, default=0.80)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--lr-min", type=float, default=5e-6)
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--inter-weight", type=float, default=0.50)
    p.add_argument("--deep-weight", type=float, default=0.35)
    p.add_argument("--short-weight", type=float, default=0.15)
    p.add_argument("--inter-kl-weight", type=float, default=0.0, help="Distill skipped math positions from the full path")
    p.add_argument("--gsm8k-weight", type=int, default=1, help="Draw this many GSM8K traces per question per epoch")
    p.add_argument("--route-weight", type=float, default=0.05)
    p.add_argument("--route-deep-rate", type=float, default=0.30)
    p.add_argument("--router-mask-warmup", type=int, default=200)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--keep-eval-checkpoints", action="store_true", help="Save the weights at every sub-val evaluation")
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

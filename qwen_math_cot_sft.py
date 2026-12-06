"""Symmetric 3-arm Math CoT + 20% long-context replay for Qwen3.5-0.8B."""

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

FLA_RUNTIME = Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0")
if FLA_RUNTIME.is_dir() and str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import (
    Student,
    adamw_decay_groups,
    average_ranks,
    configure_delta_kernel,
    grouped_log_probs,
    write_json,
)
from qwen_math_cot_rollout import reserve_cards
from teacher_rollouts import digest, numeric_stats


IM_END_ID = 248046
PAD_ID = 248044


class NativeStudent(nn.Module):
    """Thin wrapper giving native 24L Qwen3.5-0.8B the same training interface as Student."""

    def __init__(self, text_model):
        super().__init__()
        self.text = text_model
        self.route = None

    @property
    def embed_weight(self):
        return self.text.embed_tokens.weight

    def forward(self, ids, *, dual=False):
        out = self.text(input_ids=ids, use_cache=False).last_hidden_state
        return out, None, None


def enable_long_seq_reader_checkpointing(reader_lm, threshold_len=640):
    orig_read = reader_lm.read

    def _ckpt_read(h, bank, position, mask, *, short=False, packed=None):
        if not reader_lm.training or h.shape[1] <= threshold_len or packed is not None:
            return orig_read(h, bank, position, mask, short=short, packed=packed)
        if not short:
            for blk in reader_lm.middle:
                h = checkpoint(blk, h, bank, position, mask, None, use_reentrant=False)
        for blk in reader_lm.tail:
            h = checkpoint(blk, h, bank, position, mask, None, use_reentrant=False)
        return reader_lm.norm(h)

    reader_lm.read = _ckpt_read


def embed_weight_of(raw_model):
    return raw_model.embed_weight if isinstance(raw_model, NativeStudent) else raw_model.reader.embed.weight


def ce_only_terms(h_part, weight, gold_part):
    logits = F.linear(h_part, weight).float()
    return F.cross_entropy(logits, gold_part, reduction="none")


def deep_ce_and_targets(h_part, weight, gold_part):
    logits = F.linear(h_part, weight).float()
    return deep_ce_targets_from_logits(logits, gold_part)


def deep_ce_targets_from_logits(logits, gold_part):
    ce = F.cross_entropy(logits, gold_part, reduction="none")
    with torch.no_grad():
        top_ids = logits.topk(64, sorted=False).indices
        target_logp, _ = grouped_log_probs(logits, top_ids)
    return ce, top_ids, target_logp


def short_kl_terms(h_part, weight, top_ids, target_logp, gold_part):
    logits = F.linear(h_part, weight).float()
    return short_kl_from_logits(logits, top_ids, target_logp, gold_part)


def short_kl_from_logits(logits, top_ids, target_logp, gold_part):
    logp, total = grouped_log_probs(logits, top_ids)
    ce = total - logits.gather(1, gold_part[:, None]).squeeze(1)
    kl = (target_logp.exp() * (target_logp - logp)).sum(-1).clamp_min(0.0)
    return ce, kl


def gather_1d_float(vec, world, device, *, sizes=None):
    if world == 1:
        return vec
    if sizes is None:
        local_n = torch.tensor([vec.numel()], device=device, dtype=torch.int64)
        counts = [torch.zeros_like(local_n) for _ in range(world)]
        dist.all_gather(counts, local_n)
        sizes = [int(c.item()) for c in counts]
    elif len(sizes) != world or sizes[dist.get_rank()] != vec.numel():
        raise ValueError("Scheduled routing label counts do not match this batch")
    max_n = max(sizes)
    if max_n == 0:
        return vec
    padded = torch.zeros((max_n,), device=device, dtype=torch.float32)
    padded[: vec.numel()] = vec
    gathered = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(gathered, padded)
    return torch.cat([g[:sz] for g, sz in zip(gathered, sizes, strict=True)], dim=0)


def soft_route_loss(scores_valid, delta_kl, deep_rate, world, device, *, sizes=None):
    scores_f = scores_valid.flatten().float()
    delta_f = delta_kl.detach().flatten().float()
    global_delta = gather_1d_float(delta_f, world, device, sizes=sizes)
    if not global_delta.numel() or not scores_f.numel():
        return scores_f.sum() * 0.
    with torch.no_grad():
        tau = torch.quantile(global_delta, 1.0 - deep_rate)
        weights = (delta_f - tau).abs()
        mean_w = (global_delta - tau).abs().mean().clamp_min(1e-6)
        labels = (delta_f > tau).float()
    bce = F.binary_cross_entropy_with_logits(scores_f, labels, reduction="none")
    return (bce * weights).mean() / mean_w


def encode_cot_trace(tokenizer, messages, completion):
    prompt_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    tail = tokenizer.decode(prompt_ids[-12:], skip_special_tokens=False)
    if "<think>\n\n</think>\n\n" not in tail:
        raise ValueError(f"Missing non-thinking assistant prefix in {tail!r}")
    return prompt_ids, tokenizer.encode(completion, add_special_tokens=False) + [IM_END_ID]


def prepare_data(args):
    from qwen_math_cot_v2 import read_jsonl

    plan = json.loads((args.sft_split_dir / "sft-split-plan.json").read_text())
    top2_path = args.sft_split_dir / "train-sft-top2.jsonl"
    subval_path = args.sft_split_dir / "subval-300.jsonl"
    if digest(top2_path) != plan["sha256"]["train-sft-top2.jsonl"]:
        raise ValueError("train-sft-top2.jsonl SHA256 mismatch")
    if digest(subval_path) != plan["sha256"]["subval-300.jsonl"]:
        raise ValueError("subval-300.jsonl SHA256 mismatch")

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.convert_tokens_to_ids("<|im_end|>") != IM_END_ID or tok.convert_tokens_to_ids("<|endoftext|>") != PAD_ID:
        raise ValueError("Unexpected Qwen3.5 special token IDs")

    max_full_len = args.context + 1  # input_ids = full[:-1], target_ids = full[1:] -> length <= context

    def encode_math_rows(rows):
        encoded = []
        over_limit = 0
        prompt_lens, resp_lens, total_lens = [], [], []
        for r in rows:
            p_ids, r_ids = encode_cot_trace(tok, r["messages"], r["completion"])
            full = p_ids + r_ids
            if len(full) > max_full_len:
                over_limit += 1
                continue
            prompt_lens.append(len(p_ids))
            resp_lens.append(len(r_ids))
            total_lens.append(len(full) - 1)
            encoded.append(
                {
                    "id": r["id"],
                    "dataset": r["dataset"],
                    "category": r["category"],
                    "level": r.get("level"),
                    "sample": r["sample"],
                    "prompt_len": len(p_ids),
                    "resp_len": len(r_ids),
                    "full_ids": torch.tensor(full, dtype=torch.int32),
                }
            )
        return encoded, over_limit, {
            "prompt_tokens": numeric_stats(prompt_lens),
            "resp_tokens": {**numeric_stats(resp_lens), "sum": int(sum(resp_lens)), "mean": round(sum(resp_lens) / len(resp_lens), 2)},
            "seq_tokens": numeric_stats(total_lens),
        }

    train_encoded, train_over, train_stats = encode_math_rows(read_jsonl(top2_path))
    subval_encoded, subval_over, subval_stats = encode_math_rows(read_jsonl(subval_path))

    by_qid = defaultdict(list)
    for item in train_encoded:
        by_qid[item["id"]].append(item)
    train_groups = [sorted(v, key=lambda x: (x["resp_len"], x["sample"])) for _, v in sorted(by_qid.items())]

    args.out.mkdir(parents=True, exist_ok=True)
    math_train_file = args.out / "math-train-grouped.pt"
    math_subval_file = args.out / "math-subval-300.pt"
    fw_train_file = args.out / "fineweb-train-1024.u32"
    fw_dev_file = args.out / "fineweb-dev-1024.u32"
    row_width = args.context + 1
    replay_meta = {}
    if args.replay_bank:
        replay_meta = json.loads((args.replay_bank / "sft-data-manifest.json").read_text())
        if replay_meta["context"] != args.context or replay_meta["row_width"] != row_width:
            raise ValueError("Replay bank context does not match SFT context")
        for path, count_field in ((fw_train_file, "fineweb_train_rows"), (fw_dev_file, "fineweb_dev_rows")):
            source = args.replay_bank / path.name
            if digest(source) != replay_meta["sha256"][path.name]:
                raise ValueError(f"Replay bank SHA256 mismatch for {source}")
            if source.stat().st_size != replay_meta[count_field] * row_width * np.dtype("<u4").itemsize:
                raise ValueError(f"Replay bank shape mismatch for {source}")
            if source.resolve() != path.resolve():
                shutil.copyfile(source, path)
        train_replay_rows = replay_meta["fineweb_train_rows"]
        dev_replay_rows = replay_meta["fineweb_dev_rows"]
    else:
        fw_train, fw_dev = prepare_fineweb_rows(args, tok, row_width)
        np.stack(fw_train, axis=0).tofile(fw_train_file)
        np.stack(fw_dev, axis=0).tofile(fw_dev_file)
        train_replay_rows, dev_replay_rows = len(fw_train), len(fw_dev)

    torch.save(train_groups, math_train_file)
    torch.save(subval_encoded, math_subval_file)
    meta = {
        "context": args.context,
        "row_width": row_width,
        "train_questions": len(train_groups),
        "train_traces_total": len(train_encoded),
        "train_dropped_over_context": train_over,
        "subval_questions": len(subval_encoded),
        "subval_dropped_over_context": subval_over,
        "fineweb_train_rows": train_replay_rows,
        "fineweb_dev_rows": dev_replay_rows,
        "train_token_stats": train_stats,
        "subval_token_stats": subval_stats,
        "sha256": {
            math_train_file.name: digest(math_train_file),
            math_subval_file.name: digest(math_subval_file),
            fw_train_file.name: digest(fw_train_file),
            fw_dev_file.name: digest(fw_dev_file),
        },
    }
    if "replay_sources" in replay_meta:
        meta["replay_sources"] = replay_meta["replay_sources"]
        meta["replay_bank_meta_sha256"] = digest(args.replay_bank / "sft-data-manifest.json")
        if "replay_fineweb_period" in replay_meta:
            meta["replay_fineweb_period"] = replay_meta["replay_fineweb_period"]
    write_json(args.out / "sft-data-manifest.json", meta)
    print(json.dumps(meta, indent=2), flush=True)


def prepare_fineweb_rows(args, tok, row_width):
    import pyarrow.parquet as pq

    # FineWeb-Edu document hash buckets: train >=2, dev ==0.
    fw_manifest = json.loads((args.fineweb / "manifest.json").read_text())
    fw_train, fw_dev = [], []
    for shard in fw_manifest["files"]:
        pq_path = args.fineweb / "data" / Path(shard["name"]).name
        if not pq_path.is_file():
            continue
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=512, columns=["text"]):
            need_train = len(fw_train) < args.fineweb_train_rows
            need_dev = len(fw_dev) < args.fineweb_dev_rows
            if not need_train and not need_dev:
                break
            cand_texts, cand_splits = [], []
            for raw_text in batch.column(0).to_pylist():
                text = (raw_text or "").strip()
                if len(text) < 3200:
                    continue
                h0 = hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()[0]
                sp = "dev" if h0 == 0 else "test" if h0 == 1 else "train"
                if sp == "train" and len(fw_train) + len(cand_texts) < args.fineweb_train_rows + 512:
                    cand_texts.append(text)
                    cand_splits.append("train")
                elif sp == "dev" and len(fw_dev) < args.fineweb_dev_rows:
                    cand_texts.append(text)
                    cand_splits.append("dev")
            if not cand_texts:
                continue
            tok_batch = tok(cand_texts, add_special_tokens=False, truncation=True, max_length=row_width)["input_ids"]
            for ids, sp in zip(tok_batch, cand_splits, strict=True):
                if len(ids) < row_width:
                    continue
                arr = np.asarray(ids[:row_width], dtype="<u4")
                if sp == "train" and len(fw_train) < args.fineweb_train_rows:
                    fw_train.append(arr)
                elif sp == "dev" and len(fw_dev) < args.fineweb_dev_rows:
                    fw_dev.append(arr)
        if len(fw_train) >= args.fineweb_train_rows and len(fw_dev) >= args.fineweb_dev_rows:
            break

    if len(fw_train) < args.fineweb_train_rows or len(fw_dev) < args.fineweb_dev_rows:
        raise RuntimeError(f"Collected FineWeb rows train={len(fw_train)} dev={len(fw_dev)}, fewer than requested")
    return fw_train, fw_dev


def build_replay_schedule(manifest, steps, global_batch, seed):
    """Use the same replay rows on every arm for a given batch schedule."""
    rng = np.random.default_rng([seed, 909])
    total_rows = manifest["fineweb_train_rows"]
    schedules = np.empty((steps, global_batch), dtype=np.int64)
    sources = manifest.get("replay_sources")
    if sources is None:
        perm = rng.permutation(total_rows)
        cursor = 0
        for step in range(steps):
            if cursor + global_batch > len(perm):
                perm = rng.permutation(total_rows)
                cursor = 0
            schedules[step] = perm[cursor:cursor + global_batch]
            cursor += global_batch
        return schedules

    math_rows, web_rows = sources["finemath-4plus"], sources["fineweb-edu"]
    if min(math_rows, web_rows) < 1 or math_rows + web_rows != total_rows:
        raise ValueError("Replay source row counts do not match the bank")
    flat = schedules.reshape(-1)
    slots = np.arange(flat.size)
    # Rotate the FineWeb slot across groups. Legacy banks use one in four.
    period = manifest.get("replay_fineweb_period", 4)
    if period < 2:
        raise ValueError("The FineWeb period must leave at least one slot for FineMath")
    use_web = (slots % period) == (slots // period % period)
    for mask, offset, size in ((~use_web, 0, math_rows), (use_web, math_rows, web_rows)):
        count = int(mask.sum())
        if count:
            selected = np.concatenate([rng.permutation(size) for _ in range((count + size - 1) // size)])
            flat[mask] = offset + selected[:count]
    return schedules


def collate_math_examples(examples, context, device):
    max_seq = max(int(ex["full_ids"].numel()) - 1 for ex in examples)
    padded_len = min(context, ((max_seq + 63) // 64) * 64)
    bsz = len(examples)
    inputs = torch.full((bsz, padded_len), PAD_ID, dtype=torch.int64)
    labels = torch.full((bsz, padded_len), -100, dtype=torch.int64)
    for idx, ex in enumerate(examples):
        full = ex["full_ids"].to(torch.int64)
        seq_len = full.numel() - 1
        p_len = ex["prompt_len"]
        inputs[idx, :seq_len] = full[:-1]
        # Target positions p_len-1 .. seq_len-1 predict full[p_len .. seq_len] = completion + <|im_end|>
        labels[idx, p_len - 1 : seq_len] = full[p_len:]
    return inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)


def build_epoch_schedule(train_groups, epochs, global_micro, math_micro_per_step, seed):
    """Build deterministic list of global math microbatches across epochs (1 trace per solved question per epoch)."""
    math_per_step = global_micro * math_micro_per_step
    all_microbatches = []
    choice_rng = random.Random(seed + 71)
    # Pre-draw balanced per-question permutation so 2-trace questions use both traces across 2 epochs
    perms = []
    for grp in train_groups:
        if len(grp) == 1:
            perms.append([0] * epochs)
        else:
            order = list(range(len(grp)))
            choice_rng.shuffle(order)
            perms.append([order[e % len(grp)] for e in range(epochs)])

    for ep in range(epochs):
        selected = [grp[perms[q_idx][ep]] for q_idx, grp in enumerate(train_groups)]
        ep_rng = np.random.default_rng([seed, ep, 101])
        perm = ep_rng.permutation(len(selected))
        usable = (len(perm) // math_per_step) * math_per_step
        selected = [selected[i] for i in perm[:usable]]

        # Length-bucket inside pools of 16 microbatches so ranks share tight sequence lengths
        pool_size = 16 * global_micro
        ep_micros = []
        for start in range(0, usable, pool_size):
            pool = selected[start : start + pool_size]
            pool.sort(key=lambda x: int(x["full_ids"].numel()), reverse=True)
            for m_start in range(0, len(pool), global_micro):
                ep_micros.append(pool[m_start : m_start + global_micro])
        micro_perm = np.random.default_rng([seed, ep, 211]).permutation(len(ep_micros))
        all_microbatches.extend(ep_micros[i] for i in micro_perm)
    return all_microbatches


def forward_loss_on_batch(
    student,
    raw_model,
    inputs,
    labels,
    *,
    arm,
    short_weight,
    route_deep_rate,
    chunk,
    training,
    is_math_batch,
    world,
    device,
):
    valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
    gold_valid = labels.reshape(-1).index_select(0, valid_idx)
    n_valid = int(gold_valid.numel())
    weight = embed_weight_of(raw_model)
    dual = arm == "dynamic"

    with torch.autocast("cuda", dtype=torch.bfloat16):
        if training and inputs.shape[1] > 640 and isinstance(raw_model, NativeStudent):
            raw_model.text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            try:
                deep, short, scores = student(inputs, dual=dual)
            finally:
                raw_model.text.gradient_checkpointing_disable()
        else:
            deep, short, scores = student(inputs, dual=dual)
        deep_valid = deep.reshape(-1, deep.shape[-1]).index_select(0, valid_idx)

        ce_deep_parts = []
        ce_short_parts = []
        kl_short_parts = []

        if dual:
            short_valid = short.reshape(-1, short.shape[-1]).index_select(0, valid_idx)
            for offset in range(0, n_valid, chunk):
                sl = slice(offset, offset + chunk)
                if training:
                    ce_d, top_ids, target_logp = checkpoint(
                        deep_ce_and_targets, deep_valid[sl], weight, gold_valid[sl], use_reentrant=False)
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
                    ce_s, kl_s = short_kl_terms(short_valid[sl], weight, top_ids, target_logp, gold_valid[sl])
                ce_deep_parts.append(ce_d)
                ce_short_parts.append(ce_s)
                kl_short_parts.append(kl_s)

            ce_deep_vec = torch.cat(ce_deep_parts, dim=0)
            ce_short_vec = torch.cat(ce_short_parts, dim=0)
            kl_short_vec = torch.cat(kl_short_parts, dim=0)
            token_loss_vec = ce_deep_vec + short_weight * (0.5 * ce_short_vec + 0.5 * kl_short_vec)

            scores_valid = scores.reshape(-1).index_select(0, valid_idx)
            if is_math_batch:
                r_loss = soft_route_loss(
                    scores_valid,
                    kl_short_vec,
                    route_deep_rate,
                    world if training else 1,
                    device,
                )
            else:
                r_loss = 0.0 * scores_valid.sum()

            stats = {
                "deep_ce_sum": ce_deep_vec.detach().sum(),
                "short_ce_sum": ce_short_vec.detach().sum(),
                "short_kl_sum": kl_short_vec.detach().sum(),
                "route_loss": r_loss.detach(),
                "n_valid": n_valid,
                "scores_valid": scores_valid.detach(),
                "delta_kl": kl_short_vec.detach(),
                "delta_ce": (ce_short_vec - ce_deep_vec).detach(),
            }
            return token_loss_vec.sum(), r_loss, stats

        for offset in range(0, n_valid, chunk):
            sl = slice(offset, offset + chunk)
            if training:
                ce_d = checkpoint(ce_only_terms, deep_valid[sl], weight, gold_valid[sl], use_reentrant=False)
            else:
                ce_d = ce_only_terms(deep_valid[sl], weight, gold_valid[sl])
            ce_deep_parts.append(ce_d)
        ce_deep_vec = torch.cat(ce_deep_parts, dim=0)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if scores is not None:
            zero = 0.0 * scores.sum()
        stats = {
            "deep_ce_sum": ce_deep_vec.detach().sum(),
            "n_valid": n_valid,
        }
        return ce_deep_vec.sum() + zero, zero, stats


@torch.inference_mode()
def evaluate_subval(raw_model, subval_examples, fw_dev_rows, a, device):
    raw_model.eval()
    deep_ce_sum = 0.0
    short_ce_sum = 0.0
    short_kl_sum = 0.0
    total_math_toks = 0
    pred_scores, gain_kl, gain_ce = [], [], []

    for start in range(0, len(subval_examples), a.eval_batch):
        ex_batch = subval_examples[start : start + a.eval_batch]
        inputs, labels = collate_math_examples(ex_batch, a.context, device)
        _, _, st = forward_loss_on_batch(
            raw_model,
            raw_model,
            inputs,
            labels,
            arm=a.arm,
            short_weight=0.15,
            route_deep_rate=a.route_deep_rate,
            chunk=a.chunk,
            training=False,
            is_math_batch=True,
            world=1,
            device=device,
        )
        n_v = st["n_valid"]
        total_math_toks += n_v
        deep_ce_sum += float(st["deep_ce_sum"].item())
        if a.arm == "dynamic":
            short_ce_sum += float(st["short_ce_sum"].item())
            short_kl_sum += float(st["short_kl_sum"].item())
            pred_scores.append(st["scores_valid"].float().cpu().numpy())
            gain_kl.append(st["delta_kl"].float().cpu().numpy())
            gain_ce.append(st["delta_ce"].float().cpu().numpy())

    fw_ce_sum = 0.0
    fw_toks = 0
    n_fw_eval = min(32, len(fw_dev_rows))
    for idx in range(n_fw_eval):
        row = torch.as_tensor(fw_dev_rows[idx : idx + 1].astype(np.int64), device=device)
        inputs, labels = row[:, :-1], row[:, 1:]
        _, _, st = forward_loss_on_batch(
            raw_model,
            raw_model,
            inputs,
            labels,
            arm=a.arm,
            short_weight=0.15,
            route_deep_rate=a.route_deep_rate,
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
    if a.arm == "dynamic":
        s_arr = np.concatenate(pred_scores)
        kl_arr = np.concatenate(gain_kl)
        ce_arr = np.concatenate(gain_ce)
        rs, rkl, rce = average_ranks(s_arr), average_ranks(kl_arr), average_ranks(ce_arr)
        sp_kl = float(np.corrcoef(rs, rkl)[0, 1]) if rs.std() > 0 and rkl.std() > 0 else None
        sp_ce = float(np.corrcoef(rs, rce)[0, 1]) if rs.std() > 0 and rce.std() > 0 else None
        out.update(
            subval_short_ce=round(short_ce_sum / total_math_toks, 6),
            subval_short_kl=round(short_kl_sum / total_math_toks, 6),
            subval_route_spearman_kl=round(sp_kl, 5) if sp_kl is not None else None,
            subval_route_spearman_ce=round(sp_ce, 5) if sp_ce is not None else None,
        )
    raw_model.train()
    return out


def cosine_lr(step, total_steps, warmup_steps, lr_max, lr_min):
    if step <= warmup_steps:
        return lr_max * (step / max(warmup_steps, 1))
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(path, raw_model, step, subval, design):
    tmp = path.with_suffix(".tmp")
    torch.save({"model": raw_model.state_dict(), "step": step, "subval": subval, "design": design}, tmp)
    tmp.replace(path)


def run_worker(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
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
    warmup_steps = max(20, round(0.05 * total_steps))

    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.model,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    text_backbone = source.model.language_model
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk Gated DeltaNet kernel, got {kernel}")

    init_sha = None
    if a.arm in ("dynamic", "static18"):
        if a.init_weights is None:
            raise ValueError(f"--init-weights required for arm={a.arm}")
        raw_model = Student(text_backbone, a.arm, route_writer_grad=(a.arm == "dynamic"))
        ckpt = torch.load(a.init_weights, map_location="cpu", weights_only=True, mmap=True)
        if ckpt["design"]["arm"] != a.arm:
            raise ValueError(f"Checkpoint arm {ckpt['design']['arm']} != {a.arm}")
        raw_model.load_state_dict(ckpt["model"])
        enable_long_seq_reader_checkpointing(raw_model.reader)
        init_sha = digest(a.init_weights)
        del ckpt
        del source
    else:
        raw_model = NativeStudent(text_backbone)
        del source

    raw_model = raw_model.requires_grad_(True).to(device=device, dtype=torch.float32).train()
    opt = torch.optim.AdamW(
        adamw_decay_groups(raw_model.parameters(), a.weight_decay),
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=True,
    )

    student = raw_model
    if world > 1:
        student = DistributedDataParallel(
            raw_model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )

    design = {
        "arm": a.arm,
        "base_model": str(a.model.resolve()),
        "init_weights": str(a.init_weights.resolve()) if a.init_weights is not None else None,
        "init_weights_sha256": init_sha,
        "sft_data": str(a.data.resolve()),
        "context": a.context,
        "epochs": a.epochs,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "world": world,
        "batch_math": a.batch_math,
        "math_micro_per_step": a.math_micro_per_step,
        "batch_fineweb": a.batch_fineweb,
        "math_questions_per_step": global_math_micro * a.math_micro_per_step,
        "fineweb_rows_per_step": world * a.batch_fineweb,
        "math_loss_weight": a.math_weight,
        "fineweb_loss_weight": round(1.0 - a.math_weight, 6),
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "weight_decay": a.weight_decay,
        "weight_decay_min_ndim": 2,
        "short_weight_start": a.short_start if a.arm == "dynamic" else 0.0,
        "short_weight_end": a.short_end if a.arm == "dynamic" else 0.0,
        "route_weight": a.route_weight if a.arm == "dynamic" else 0.0,
        "route_deep_rate": a.route_deep_rate if a.arm == "dynamic" else None,
        "gdn_kernel": kernel,
        "params": sum(p.numel() for p in raw_model.parameters()),
        "device": torch.cuda.get_device_name(device),
        "seed": a.seed,
    }

    best_ce = math.inf
    best_step = 0
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        val0 = evaluate_subval(raw_model, subval_examples, fw_dev_rows, a, device)
        write_json(a.out / "subval-step-0.json", val0)
        print(f"[{a.arm}] step 0 subval:", json.dumps(val0), flush=True)
    if world > 1:
        dist.barrier()

    replay_schedule = build_replay_schedule(manifest, total_steps, world * a.batch_fineweb, a.seed)

    tick = time.monotonic()
    cum_math_supervised = 0
    cum_fw_supervised = 0

    for step in range(1, total_steps + 1):
        lr_now = cosine_lr(step, total_steps, warmup_steps, a.lr, a.lr_min)
        for group in opt.param_groups:
            group["lr"] = lr_now
        short_w = (
            a.short_start + (a.short_end - a.short_start) * ((step - 1) / max(total_steps - 1, 1))
            if a.arm == "dynamic"
            else 0.0
        )
        opt.zero_grad(set_to_none=True)

        # Prepare this step's math microbatches on local rank & count global valid math tokens
        local_math_batches = []
        local_math_valid = 0
        base_m = (step - 1) * a.math_micro_per_step
        for m in range(a.math_micro_per_step):
            g_micro = math_microbatches[base_m + m]
            rank_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
            inp_m, lbl_m = collate_math_examples(rank_slice, a.context, device)
            local_math_valid += int((lbl_m != -100).sum().item())
            local_math_batches.append((inp_m, lbl_m))

        global_math_tok_t = torch.tensor(local_math_valid, device=device, dtype=torch.int64)
        if world > 1:
            dist.all_reduce(global_math_tok_t)
        global_math_tok = int(global_math_tok_t.item())
        cum_math_supervised += global_math_tok

        # Scale so DDP average across `world` ranks yields exact `math_weight * (global_sum / global_math_tok)`
        math_token_scale = a.math_weight * (world / max(global_math_tok, 1))

        step_math_deep_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_short_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_route_sum = torch.zeros((), device=device, dtype=torch.float32)

        for m, (inp_m, lbl_m) in enumerate(local_math_batches):
            with student.no_sync() if world > 1 else nullcontext():
                tok_loss_sum, r_loss, st = forward_loss_on_batch(
                    student,
                    raw_model,
                    inp_m,
                    lbl_m,
                    arm=a.arm,
                    short_weight=short_w,
                    route_deep_rate=a.route_deep_rate,
                    chunk=a.chunk,
                    training=True,
                    is_math_batch=True,
                    world=world,
                    device=device,
                )
                scaled = tok_loss_sum * math_token_scale
                if a.arm == "dynamic":
                    scaled = scaled + (a.route_weight / a.math_micro_per_step) * r_loss
                scaled.backward()

            step_math_deep_sum += st["deep_ce_sum"]
            if a.arm == "dynamic":
                step_math_short_sum += st["short_ce_sum"]
                step_math_kl_sum += st["short_kl_sum"]
                step_route_sum += st["route_loss"] / a.math_micro_per_step

        # The final microbatch synchronizes gradients across DDP.
        fw_indices = replay_schedule[step - 1, rank * a.batch_fineweb : (rank + 1) * a.batch_fineweb]
        fw_arr = torch.as_tensor(fw_train_rows[fw_indices].astype(np.int64), device=device)
        fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
        fw_local_valid = int(fw_lbl.numel())
        cum_fw_supervised += fw_local_valid * world

        fw_weight = 1.0 - a.math_weight
        fw_loss_sum, fw_zero_route, fw_st = forward_loss_on_batch(
            student,
            raw_model,
            fw_inp,
            fw_lbl,
            arm=a.arm,
            short_weight=short_w,
            route_deep_rate=a.route_deep_rate,
            chunk=a.chunk,
            training=True,
            is_math_batch=False,
            world=world,
            device=device,
        )
        (fw_weight * (fw_loss_sum / fw_local_valid) + fw_zero_route).backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(f"Non-finite gradient norm at step {step} on {a.arm}")
        opt.step()

        if step == 1 or step % a.log_every == 0 or step == total_steps:
            metrics_vec = torch.stack(
                [
                    step_math_deep_sum,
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
                fw_ce = float(metrics_vec[4].item()) / (fw_local_valid * world)
                row = {
                    "step": step,
                    "total_steps": total_steps,
                    "wall_sec": round(wall, 2),
                    "lr": round(lr_now, 8),
                    "short_weight": round(short_w, 5),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "math_deep_ce": round(m_deep, 5),
                    "fineweb_1024_ce": round(fw_ce, 5),
                    "math_supervised_tokens": cum_math_supervised,
                    "fineweb_supervised_tokens": cum_fw_supervised,
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                }
                if a.arm == "dynamic":
                    row.update(
                        math_short_ce=round(float(metrics_vec[1].item()) / global_math_tok, 5),
                        math_short_kl=round(float(metrics_vec[2].item()) / global_math_tok, 5),
                        route_loss=round(float(metrics_vec[3].item()) / world, 5),
                    )
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{a.arm}] {json.dumps(row)}", flush=True)

        if step % a.eval_every == 0 or step == total_steps:
            if rank == 0:
                val = evaluate_subval(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{step}.json", val)
                print(f"[{a.arm}] step {step} subval: {json.dumps(val)}", flush=True)
                if val["subval_deep_ce"] <= best_ce:
                    best_ce = val["subval_deep_ce"]
                    best_step = step
                    save_checkpoint(a.out / "best.pt", raw_model, step, val, design)
                if step == total_steps:
                    save_checkpoint(a.out / "final.pt", raw_model, step, val, design)
                    write_json(
                        a.out / "done.json",
                        {
                            "arm": a.arm,
                            "total_steps": total_steps,
                            "best_step": best_step,
                            "best_subval_deep_ce": best_ce,
                            "final_subval": val,
                            "wall_seconds": round(time.monotonic() - tick, 2),
                            "math_supervised_tokens": cum_math_supervised,
                            "fineweb_supervised_tokens": cum_fw_supervised,
                        },
                    )
            if world > 1:
                dist.barrier()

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
            "--arm",
            a.arm,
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
            "--short-start",
            str(a.short_start),
            "--short-end",
            str(a.short_end),
            "--route-weight",
            str(a.route_weight),
            "--route-deep-rate",
            str(a.route_deep_rate),
            "--chunk",
            str(a.chunk),
            "--eval-every",
            str(a.eval_every),
            "--log-every",
            str(a.log_every),
            "--seed",
            str(a.seed),
        ]
        if a.init_weights is not None:
            cmd.extend(["--init-weights", str(a.init_weights)])
        if a.max_steps is not None:
            cmd.extend(["--max-steps", str(a.max_steps)])
        print(f"[launch {a.arm}] Reserved GPUs indices={indices} uuids={uuids}", flush=True)
        subprocess.run(cmd, env=env, check=True)
    finally:
        for lease in leases:
            lease.close()


def add_worker_args(p):
    p.add_argument("--arm", choices=("dynamic", "static18", "native24"), required=True)
    p.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    p.add_argument("--init-weights", type=Path)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--batch-math", type=int, default=2)
    p.add_argument("--math-micro-per-step", type=int, default=2)
    p.add_argument("--batch-fineweb", type=int, default=1)
    p.add_argument("--math-weight", type=float, default=0.80)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--lr-min", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--short-start", type=float, default=0.20)
    p.add_argument("--short-end", type=float, default=0.10)
    p.add_argument("--route-weight", type=float, default=0.05)
    p.add_argument("--route-deep-rate", type=float, default=0.30)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--seed", type=int, default=3417)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare-data")
    prep.add_argument("--sft-split-dir", type=Path, required=True)
    prep.add_argument("--fineweb", type=Path, default=Path("/data/zhuoxu/datasets/fineweb-edu-score-4-dedup"))
    prep.add_argument("--replay-bank", type=Path)
    prep.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--context", type=int, default=1024)
    prep.add_argument("--fineweb-train-rows", type=int, default=4096)
    prep.add_argument("--fineweb-dev-rows", type=int, default=64)
    prep.set_defaults(run=prepare_data)

    ln = sub.add_parser("launch")
    add_worker_args(ln)
    ln.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    ln.set_defaults(run=run_launch)

    wk = sub.add_parser("worker")
    add_worker_args(wk)
    wk.set_defaults(run=run_worker)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

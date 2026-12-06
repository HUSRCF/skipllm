"""Scheme 3A: 0.8B dyn15_24 vs static18 FineMath-4plus (80%) + FineWeb-Edu (20%) seam pre-adaptation + v2 SFT."""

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
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import (
    FP32MasterAdamW,
    adamw_decay_groups,
    average_ranks,
    clip_bf16_grad_norm,
    configure_delta_kernel,
    load_text_teacher,
    write_json,
)
from qwen_math_cot_rollout import reserve_cards
from qwen_math_cot_sft import PAD_ID, build_epoch_schedule, ce_only_terms, cosine_lr, save_checkpoint
from qwen_math_cot_v3_expand import Holdouts
from qwen_native_skip import NativeSkipLM
from qwen_native_skip_sft import (
    ALL_MODES,
    collate_math_with_prompt_mask,
    evaluate_subval_native,
    forward_loss_native_skip,
)
from teacher_rollouts import digest


def prepare_preadapt_data(a):
    """Build holdout-decontaminated single-document 1025-token memmaps for FineMath-4plus & FineWeb-Edu."""
    holdouts = Holdouts(a.math_cot_root, a.sft_splits_dir)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    row_width = a.context + 1
    min_doc_tokens = a.min_doc_tokens

    fm_train, fm_dev = [], []
    finemath_docs_excluded = 0
    finemath_windows_excluded = 0
    fineweb_docs_excluded = 0
    short_docs = 0
    total_docs_seen = 0

    fm_files = sorted(a.finemath_dir.glob("train-*.parquet"))
    if not fm_files:
        raise FileNotFoundError(f"No train-*.parquet found in {a.finemath_dir}")

    for pq_file in fm_files:
        pf = pq.ParquetFile(pq_file)
        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
            texts = batch.column(0).to_pylist()
            clean_texts, splits = [], []
            for raw in texts:
                total_docs_seen += 1
                txt = (raw or "").strip()
                if len(txt) < 600:
                    short_docs += 1
                    continue
                h0 = hashlib.blake2b(txt.encode("utf-8"), digest_size=16).digest()[0]
                sp = "dev" if h0 == 0 else "test" if h0 == 1 else "train"
                if sp == "test":
                    continue
                if holdouts.overlap(txt) is not None:
                    finemath_docs_excluded += 1
                    continue
                clean_texts.append(txt)
                splits.append(sp)
            if not clean_texts:
                continue
            enc_batch = tok(clean_texts, add_special_tokens=False)["input_ids"]
            cand_windows, cand_meta = [], []
            for ids, sp in zip(enc_batch, splits, strict=True):
                n = len(ids)
                if n < min_doc_tokens:
                    short_docs += 1
                    continue
                if sp == "dev":
                    if n >= row_width and len(fm_dev) < a.finemath_dev_rows:
                        cand_windows.append(ids[:row_width])
                        cand_meta.append(("dev", row_width))
                    continue

                # Contiguous non-overlapping single-document 1025-token windows
                pos = 0
                while pos + row_width <= n:
                    cand_windows.append(ids[pos : pos + row_width])
                    cand_meta.append(("train_full", row_width))
                    pos += a.context
                # Capture substantial document tail (>= min_doc_tokens) right-padded with PAD_ID (no cross-doc concat!)
                rem = n - pos
                if rem >= min_doc_tokens:
                    cand_windows.append(ids[pos:n])
                    cand_meta.append(("train_tail", rem))

            if cand_windows:
                decoded_windows = tok.batch_decode(cand_windows, skip_special_tokens=False)
                for w_ids, w_txt, (w_kind, w_len) in zip(cand_windows, decoded_windows, cand_meta, strict=True):
                    if holdouts.overlap(w_txt) is not None:
                        finemath_windows_excluded += 1
                        continue
                    if w_kind == "dev":
                        if len(fm_dev) < a.finemath_dev_rows:
                            fm_dev.append(np.asarray(w_ids, dtype="<u4"))
                    elif w_kind == "train_full":
                        fm_train.append(np.asarray(w_ids, dtype="<u4"))
                    else:
                        arr = np.full((row_width,), PAD_ID, dtype="<u4")
                        arr[:w_len] = np.asarray(w_ids, dtype="<u4")
                        fm_train.append(arr)
            if len(fm_train) >= a.finemath_max_rows and len(fm_dev) >= a.finemath_dev_rows:
                break
        if len(fm_train) >= a.finemath_max_rows and len(fm_dev) >= a.finemath_dev_rows:
            break

    # Extract genuine >=1025-token single-document FineWeb-Edu rows
    fw_manifest = json.loads((a.fineweb_dir / "manifest.json").read_text())
    fw_train, fw_dev = [], []
    for shard in fw_manifest["files"]:
        pq_path = a.fineweb_dir / "data" / Path(shard["name"]).name
        if not pq_path.is_file():
            continue
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=1024, columns=["text"]):
            need_tr = len(fw_train) < a.fineweb_train_rows
            need_dv = len(fw_dev) < a.fineweb_dev_rows
            if not need_tr and not need_dv:
                break
            c_texts, c_splits = [], []
            for raw in batch.column(0).to_pylist():
                txt = (raw or "").strip()
                if len(txt) < 3200:
                    continue
                h0 = hashlib.blake2b(txt.encode("utf-8"), digest_size=16).digest()[0]
                sp = "dev" if h0 == 0 else "test" if h0 == 1 else "train"
                if sp not in ("train", "dev"):
                    continue
                if holdouts.overlap(txt) is not None:
                    fineweb_docs_excluded += 1
                    continue
                if sp == "train" and need_tr:
                    c_texts.append(txt)
                    c_splits.append("train")
                elif sp == "dev" and need_dv:
                    c_texts.append(txt)
                    c_splits.append("dev")
            if not c_texts:
                continue
            tok_b = tok(c_texts, add_special_tokens=False, truncation=True, max_length=row_width)["input_ids"]
            for ids, sp in zip(tok_b, c_splits, strict=True):
                if len(ids) < row_width:
                    continue
                arr = np.asarray(ids[:row_width], dtype="<u4")
                if sp == "train" and len(fw_train) < a.fineweb_train_rows:
                    fw_train.append(arr)
                elif sp == "dev" and len(fw_dev) < a.fineweb_dev_rows:
                    fw_dev.append(arr)
        if len(fw_train) >= a.fineweb_train_rows and len(fw_dev) >= a.fineweb_dev_rows:
            break

    a.out.mkdir(parents=True, exist_ok=True)
    fm_tr_arr = np.stack(fm_train, axis=0)
    fm_dv_arr = np.stack(fm_dev, axis=0)
    fw_tr_arr = np.stack(fw_train, axis=0)
    fw_dv_arr = np.stack(fw_dev, axis=0)

    fm_valid_tokens = int((fm_tr_arr[:, 1:] != PAD_ID).sum())
    files = {
        "finemath-train-1024.u32": fm_tr_arr,
        "finemath-dev-1024.u32": fm_dv_arr,
        "fineweb-train-1024.u32": fw_tr_arr,
        "fineweb-dev-1024.u32": fw_dv_arr,
    }
    shas = {}
    for fname, arr in files.items():
        fpath = a.out / fname
        arr.tofile(fpath)
        shas[fname] = digest(fpath)

    manifest = {
        "context": a.context,
        "row_width": row_width,
        "min_doc_tokens": min_doc_tokens,
        "finemath_docs_scanned": total_docs_seen,
        "finemath_docs_holdout_excluded": finemath_docs_excluded,
        "finemath_windows_holdout_excluded": finemath_windows_excluded,
        "fineweb_docs_holdout_excluded": fineweb_docs_excluded,
        "finemath_docs_short_skipped": short_docs,
        "finemath_train_rows": len(fm_train),
        "finemath_train_valid_tokens": fm_valid_tokens,
        "finemath_dev_rows": len(fm_dev),
        "fineweb_train_rows": len(fw_train),
        "fineweb_train_valid_tokens": len(fw_train) * a.context,
        "fineweb_dev_rows": len(fw_dev),
        "protected_panels": holdouts.panels,
        "sha256": shas,
    }
    write_json(a.out / "preadapt-manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def rows_to_batch(u32_rows, prefix_len, device):
    arr = torch.as_tensor(u32_rows.astype(np.int64), device=device)
    inputs = arr[:, :-1]
    labels = arr[:, 1:].clone()
    labels[labels == PAD_ID] = -100
    prompt_mask = torch.zeros_like(inputs, dtype=torch.bool)
    prompt_mask[:, :prefix_len] = True
    return inputs, labels, prompt_mask


@torch.inference_mode()
def evaluate_preadapt_dev(raw_model, fm_dev_rows, fw_dev_rows, a, device):
    raw_model.eval()
    fm_deep_sum = 0.0
    fm_short_sum = 0.0
    fm_inter_sum = 0.0
    fm_toks = 0
    pred_scores, gain_kl = [], []

    n_fm = min(64, len(fm_dev_rows))
    for start in range(0, n_fm, a.eval_batch):
        inputs, labels, pmask = rows_to_batch(fm_dev_rows[start : start + a.eval_batch], a.prefix_deep_tokens, device)
        _, _, st = forward_loss_native_skip(
            raw_model,
            raw_model,
            inputs,
            labels,
            pmask,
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
        fm_toks += st["n_valid"]
        fm_deep_sum += float(st["deep_ce_sum"].item())
        if raw_model.is_dynamic:
            fm_short_sum += float(st["short_ce_sum"].item())
            fm_inter_sum += float(st["inter_ce_sum"].item())
            pred_scores.append(st["scores_dec"].float().cpu().numpy())
            gain_kl.append(st["delta_kl_dec"].float().cpu().numpy())

    fw_deep_sum = 0.0
    fw_toks = 0
    n_fw = min(32, len(fw_dev_rows))
    for start in range(0, n_fw, a.eval_batch):
        inputs, labels, pmask = rows_to_batch(fw_dev_rows[start : start + a.eval_batch], a.prefix_deep_tokens, device)
        _, _, st = forward_loss_native_skip(
            raw_model,
            raw_model,
            inputs,
            labels,
            pmask,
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
        fw_deep_sum += float(st["deep_ce_sum"].item())
        fw_toks += st["n_valid"]

    out = {
        "finemath_dev_tokens": fm_toks,
        "finemath_deep_ce": round(fm_deep_sum / max(fm_toks, 1), 6),
        "fineweb_deep_ce": round(fw_deep_sum / max(fw_toks, 1), 6),
    }
    if raw_model.is_dynamic:
        s_arr = np.concatenate(pred_scores)
        kl_arr = np.concatenate(gain_kl)
        rs, rkl = average_ranks(s_arr), average_ranks(kl_arr)
        sp_kl = float(np.corrcoef(rs, rkl)[0, 1]) if rs.std() > 0 and rkl.std() > 0 else None
        out.update(
            finemath_inter_ce=round(fm_inter_sum / max(fm_toks, 1), 6),
            finemath_short_ce=round(fm_short_sum / max(fm_toks, 1), 6),
            finemath_route_spearman_kl=round(sp_kl, 5) if sp_kl is not None else None,
        )
    raw_model.train()
    return out


def run_preadapt_worker(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    manifest = json.loads((a.preadapt_data / "preadapt-manifest.json").read_text())
    row_w = manifest["row_width"]
    fm_train = np.memmap(
        a.preadapt_data / "finemath-train-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["finemath_train_rows"], row_w),
    )
    fm_dev = np.memmap(
        a.preadapt_data / "finemath-dev-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["finemath_dev_rows"], row_w),
    )
    fw_train = np.memmap(
        a.preadapt_data / "fineweb-train-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_train_rows"], row_w),
    )
    fw_dev = np.memmap(
        a.preadapt_data / "fineweb-dev-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_dev_rows"], row_w),
    )

    use_bf16_zero = bool(world >= 2 and not a.fp32_ddp and not a.seam_only)
    if use_bf16_zero:
        text_backbone = load_text_teacher(a.model)
    else:
        source = Qwen3_5ForConditionalGeneration.from_pretrained(
            a.model,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        text_backbone = source.model.language_model
        del source
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk kernel, got {kernel}")

    ckpt_thresh = (
        float("inf")
        if a.seam_only
        else (0 if not use_bf16_zero else (float("inf") if a.mode.startswith("dyn") else 512))
    )
    raw_model = NativeSkipLM(
        text_backbone,
        mode=a.mode,
        route_writer_grad=not a.seam_only,
        long_seq_ckpt_threshold=ckpt_thresh,
    )
    if a.seam_only:
        raw_model.checkpoint_middle_threshold = float("inf")
    elif use_bf16_zero and raw_model.is_dynamic:
        raw_model.checkpoint_middle_threshold = 0
    raw_model.reuse_oracle_kl = True
    raw_model.checkpoint_vocab = True

    param_dtype = torch.bfloat16 if use_bf16_zero else torch.float32
    raw_model = raw_model.to(device=device, dtype=param_dtype).train()
    if a.seam_only:
        if not raw_model.is_dynamic:
            raise ValueError("--seam-only requires a dynamic NativeSkipLM mode")
        raw_model.freeze_for_seam()
    else:
        raw_model.requires_grad_(True)

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    groups = adamw_decay_groups(trainable_params, a.weight_decay)
    if use_bf16_zero:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(
            groups,
            optimizer_class=FP32MasterAdamW,
            parameters_as_bucket_view=True,
            lr=a.lr,
            betas=(0.9, 0.95),
        )
    else:
        opt = torch.optim.AdamW(
            groups,
            lr=a.lr,
            betas=(0.9, 0.95),
            fused=True,
        )
    student = (
        DistributedDataParallel(
            raw_model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world > 1
        else raw_model
    )

    warmup_steps = max(20, min(300, round(0.03 * a.steps)))
    design = {
        "stage": "scheme_3a_finemath_preadapt",
        "mode": a.mode,
        "is_dynamic": raw_model.is_dynamic,
        "base_model": str(a.model.resolve()),
        "preadapt_data": str(a.preadapt_data.resolve()),
        "context": a.context,
        "steps": a.steps,
        "warmup_steps": warmup_steps,
        "world": world,
        "batch_per_gpu": a.batch_per_gpu,
        "finemath_micro_per_step": a.finemath_micro_per_step,
        "fineweb_micro_per_step": 1,
        "finemath_loss_weight": 0.80,
        "fineweb_loss_weight": 0.20,
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "route_deep_rate": a.route_deep_rate if raw_model.is_dynamic else None,
        "prefix_deep_tokens": a.prefix_deep_tokens,
        "seed": a.seed,
    }

    best_score = math.inf
    best_step = 0
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        val0 = evaluate_preadapt_dev(raw_model, fm_dev, fw_dev, a, device)
        write_json(a.out / "dev-step-0.json", val0)
        print(f"[preadapt {a.mode}] step 0 dev: {json.dumps(val0)}", flush=True)
    if world > 1:
        dist.barrier()

    fm_rng = np.random.default_rng([a.seed, 101])
    fw_rng = np.random.default_rng([a.seed, 202])
    mask_rng = np.random.default_rng([a.seed, 303])
    fm_perm = fm_rng.permutation(len(fm_train))
    fw_perm = fw_rng.permutation(len(fw_train))
    fm_cursor = 0
    fw_cursor = 0
    global_micro_rows = world * a.batch_per_gpu

    tick = time.monotonic()
    cum_fm_tokens = 0
    cum_fw_tokens = 0

    for step in range(1, a.steps + 1):
        lr_now = cosine_lr(step, a.steps, warmup_steps, a.lr, a.lr_min)
        for group in opt.param_groups:
            group["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        # Gather FineMath microbatches for this step
        local_fm_batches = []
        local_fm_valid = 0
        for _ in range(a.finemath_micro_per_step):
            if fm_cursor + global_micro_rows > len(fm_perm):
                fm_perm = fm_rng.permutation(len(fm_train))
                fm_cursor = 0
            sl_idx = fm_perm[fm_cursor + rank * a.batch_per_gpu : fm_cursor + (rank + 1) * a.batch_per_gpu]
            fm_cursor += global_micro_rows
            inp, lbl, pmask = rows_to_batch(fm_train[sl_idx], a.prefix_deep_tokens, device)
            local_fm_valid += int((lbl != -100).sum().item())
            local_fm_batches.append((inp, lbl, pmask))

        g_fm_tok_t = torch.tensor(local_fm_valid, device=device, dtype=torch.int64)
        if world > 1:
            dist.all_reduce(g_fm_tok_t)
        global_fm_tok = int(g_fm_tok_t.item())
        cum_fm_tokens += global_fm_tok
        fm_scale = 0.80 * (world / max(global_fm_tok, 1))

        step_fm_deep = torch.zeros((), device=device, dtype=torch.float32)
        step_fm_inter = torch.zeros((), device=device, dtype=torch.float32)
        step_fm_short = torch.zeros((), device=device, dtype=torch.float32)
        step_route = torch.zeros((), device=device, dtype=torch.float32)

        for inp, lbl, pmask in local_fm_batches:
            use_router_mask = bool(step > a.router_mask_warmup and mask_rng.random() < 0.50)
            with student.no_sync() if world > 1 else nullcontext():
                tok_loss_sum, r_loss, st = forward_loss_native_skip(
                    student,
                    raw_model,
                    inp,
                    lbl,
                    pmask,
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
                )
                scaled = tok_loss_sum * fm_scale
                if raw_model.is_dynamic:
                    scaled = scaled + (a.route_weight / a.finemath_micro_per_step) * r_loss
                scaled.backward()

            step_fm_deep += st["deep_ce_sum"]
            if raw_model.is_dynamic:
                step_fm_inter += st["inter_ce_sum"]
                step_fm_short += st["short_ce_sum"]
                step_route += st["route_loss"] / a.finemath_micro_per_step

        # Final synchronized microbatch: 20% FineWeb-Edu
        if fw_cursor + global_micro_rows > len(fw_perm):
            fw_perm = fw_rng.permutation(len(fw_train))
            fw_cursor = 0
        fw_idx = fw_perm[fw_cursor + rank * a.batch_per_gpu : fw_cursor + (rank + 1) * a.batch_per_gpu]
        fw_cursor += global_micro_rows
        fw_inp, fw_lbl, fw_pmask = rows_to_batch(fw_train[fw_idx], a.prefix_deep_tokens, device)
        fw_local_valid = int((fw_lbl != -100).sum().item())
        cum_fw_tokens += fw_local_valid * world

        fw_loss_sum, fw_zero_r, fw_st = forward_loss_native_skip(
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
        (0.20 * (fw_loss_sum / max(fw_local_valid, 1)) + fw_zero_r).backward()

        grad_norm = (
            clip_bf16_grad_norm(trainable_params, 1.0)
            if use_bf16_zero
            else torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        )
        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(f"Non-finite grad_norm at preadapt step {step} on {a.mode}")
        opt.step()

        if step == 1 or step % a.log_every == 0 or step == a.steps:
            m_vec = torch.stack([step_fm_deep, step_fm_inter, step_fm_short, step_route, fw_st["deep_ce_sum"]])
            if world > 1:
                dist.all_reduce(m_vec)
            if rank == 0:
                wall = time.monotonic() - tick
                tot_toks = cum_fm_tokens + cum_fw_tokens
                row = {
                    "step": step,
                    "total_steps": a.steps,
                    "wall_sec": round(wall, 2),
                    "tok_per_sec": round(tot_toks / max(wall, 1e-3), 1),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "finemath_deep_ce": round(float(m_vec[0].item()) / max(global_fm_tok, 1), 5),
                    "fineweb_deep_ce": round(float(m_vec[4].item()) / max(fw_local_valid * world, 1), 5),
                    "finemath_tokens": cum_fm_tokens,
                    "fineweb_tokens": cum_fw_tokens,
                    "total_tokens": tot_toks,
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                }
                if raw_model.is_dynamic:
                    row.update(
                        finemath_inter_ce=round(float(m_vec[1].item()) / max(global_fm_tok, 1), 5),
                        finemath_short_ce=round(float(m_vec[2].item()) / max(global_fm_tok, 1), 5),
                        route_loss=round(float(m_vec[3].item()) / world, 5),
                    )
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[preadapt {a.mode}] {json.dumps(row)}", flush=True)

        if step % a.eval_every == 0 or step == a.steps:
            if rank == 0:
                val = evaluate_preadapt_dev(raw_model, fm_dev, fw_dev, a, device)
                write_json(a.out / f"dev-step-{step}.json", val)
                print(f"[preadapt {a.mode}] step {step} dev: {json.dumps(val)}", flush=True)
                sc = (
                    0.5 * val["finemath_inter_ce"] + 0.5 * val["finemath_deep_ce"]
                    if raw_model.is_dynamic
                    else val["finemath_deep_ce"]
                )
                if sc <= best_score:
                    best_score = sc
                    best_step = step
                    save_checkpoint(a.out / "best.pt", raw_model, step, val, design)
                if step % 2500 == 0:
                    save_checkpoint(a.out / f"ckpt-step-{step}.pt", raw_model, step, val, design)
                if step == a.steps:
                    save_checkpoint(a.out / "final.pt", raw_model, step, val, design)
                    write_json(
                        a.out / "done.json",
                        {
                            "mode": a.mode,
                            "steps": a.steps,
                            "best_step": best_step,
                            "best_score": round(best_score, 6),
                            "final_dev": val,
                            "wall_seconds": round(time.monotonic() - tick, 2),
                            "finemath_tokens": cum_fm_tokens,
                            "fineweb_tokens": cum_fw_tokens,
                            "total_tokens": cum_fm_tokens + cum_fw_tokens,
                        },
                    )
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_sft_from_preadapt_worker(a):
    """Run exact 2-epoch registered-v2 SFT starting from pre-adapted NativeSkipLM weights on `world` GPUs."""
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    manifest = json.loads((a.sft_data / "sft-data-manifest.json").read_text())
    train_groups = torch.load(a.sft_data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    subval_examples = torch.load(a.sft_data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    row_w = manifest["row_width"]
    fw_train_rows = np.memmap(
        a.sft_data / "fineweb-train-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_train_rows"], row_w),
    )
    fw_dev_rows = np.memmap(
        a.sft_data / "fineweb-dev-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_dev_rows"], row_w),
    )

    # Match exact 30 math questions/step (`world=2, batch_math=3, math_micro_per_step=5` -> 30 questions/step = 1,052 steps!)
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
    raw_model = NativeSkipLM(
        text_backbone,
        mode=a.mode,
        route_writer_grad=True,
        long_seq_ckpt_threshold=512,
    )
    raw_model.reuse_oracle_kl = True
    raw_model.checkpoint_vocab = True
    del source

    init_ckpt = torch.load(a.init_ckpt, map_location="cpu", weights_only=True, mmap=True)
    raw_model.load_state_dict(init_ckpt["model"])
    init_sha = digest(a.init_ckpt)
    del init_ckpt

    raw_model = raw_model.requires_grad_(True).to(device=device, dtype=torch.float32).train()
    opt = torch.optim.AdamW(
        adamw_decay_groups(raw_model.parameters(), a.weight_decay),
        lr=a.lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    student = (
        DistributedDataParallel(
            raw_model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world > 1
        else raw_model
    )

    design = {
        "scheme": "scheme_3a_preadapted_v2_sft",
        "mode": a.mode,
        "is_dynamic": raw_model.is_dynamic,
        "short_depth": raw_model.short_depth,
        "full_depth": raw_model.full_depth,
        "init_ckpt": str(a.init_ckpt.resolve()),
        "init_ckpt_sha256": init_sha,
        "total_steps": total_steps,
        "world": world,
        "batch_math": a.batch_math,
        "math_micro_per_step": a.math_micro_per_step,
        "math_questions_per_step": global_math_micro * a.math_micro_per_step,
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "route_deep_rate": a.route_deep_rate if raw_model.is_dynamic else None,
        "gdn_kernel": kernel,
        "seed": a.seed,
    }

    best_score = math.inf
    best_step = 0
    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        val0 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
        write_json(a.out / "subval-step-0.json", val0)
        print(f"[preadapt-sft {a.mode}] step 0 subval: {json.dumps(val0)}", flush=True)
    if world > 1:
        dist.barrier()

    fw_rng = np.random.default_rng([a.seed, 909])
    fw_perm = fw_rng.permutation(len(fw_train_rows))
    fw_cursor = 0
    fw_stride = world * a.batch_fineweb
    mask_rng = np.random.default_rng([a.seed, 1777, rank])

    tick = time.monotonic()
    cum_math_tok = 0
    cum_fw_tok = 0

    for step in range(1, total_steps + 1):
        lr_now = cosine_lr(step, total_steps, warmup_steps, a.lr, a.lr_min)
        for group in opt.param_groups:
            group["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        local_batches = []
        local_valid = 0
        base_m = (step - 1) * a.math_micro_per_step
        for m in range(a.math_micro_per_step):
            g_micro = math_microbatches[base_m + m]
            r_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
            inp_m, lbl_m, pmask_m = collate_math_with_prompt_mask(r_slice, a.context, device)
            local_valid += int((lbl_m != -100).sum().item())
            local_batches.append((inp_m, lbl_m, pmask_m))

        g_tok_t = torch.tensor(local_valid, device=device, dtype=torch.int64)
        if world > 1:
            dist.all_reduce(g_tok_t)
        g_math_tok = int(g_tok_t.item())
        cum_math_tok += g_math_tok
        m_scale = 0.80 * (world / max(g_math_tok, 1))

        step_deep = torch.zeros((), device=device, dtype=torch.float32)
        step_inter = torch.zeros((), device=device, dtype=torch.float32)
        step_short = torch.zeros((), device=device, dtype=torch.float32)
        step_route = torch.zeros((), device=device, dtype=torch.float32)

        for inp_m, lbl_m, pmask_m in local_batches:
            # Router is already warm from 0.3B FineMath pre-adaptation -> 50/50 mix from step 1!
            use_router_mask = bool(mask_rng.random() < 0.50)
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
                )
                scaled = tok_loss_sum * m_scale
                if raw_model.is_dynamic:
                    scaled = scaled + (a.route_weight / a.math_micro_per_step) * r_loss
                scaled.backward()
            step_deep += st["deep_ce_sum"]
            if raw_model.is_dynamic:
                step_inter += st["inter_ce_sum"]
                step_short += st["short_ce_sum"]
                step_route += st["route_loss"] / a.math_micro_per_step

        if fw_cursor + fw_stride > len(fw_perm):
            fw_perm = fw_rng.permutation(len(fw_train_rows))
            fw_cursor = 0
        fw_idx = fw_perm[fw_cursor + rank * a.batch_fineweb : fw_cursor + (rank + 1) * a.batch_fineweb]
        fw_cursor += fw_stride
        fw_arr = torch.as_tensor(fw_train_rows[fw_idx].astype(np.int64), device=device)
        fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
        fw_pmask = torch.zeros_like(fw_inp, dtype=torch.bool)
        fw_pmask[:, :128] = True
        fw_local_valid = int(fw_lbl.numel())
        cum_fw_tok += fw_local_valid * world

        fw_loss_sum, fw_zero_r, fw_st = forward_loss_native_skip(
            student,
            raw_model,
            fw_inp,
            fw_lbl,
            fw_pmask,
            inter_weight=a.inter_weight,
            deep_weight=a.deep_weight,
            short_weight=a.short_weight,
            route_deep_rate=a.route_deep_rate,
            use_router_for_interleave=True,
            chunk=a.chunk,
            training=True,
            is_math_batch=False,
            world=world,
            device=device,
        )
        (0.20 * (fw_loss_sum / fw_local_valid) + fw_zero_r).backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(f"Non-finite grad_norm at SFT step {step} on {a.mode}")
        opt.step()

        if step == 1 or step % a.log_every == 0 or step == total_steps:
            m_vec = torch.stack([step_deep, step_inter, step_short, step_route, fw_st["deep_ce_sum"]])
            if world > 1:
                dist.all_reduce(m_vec)
            if rank == 0:
                row = {
                    "step": step,
                    "total_steps": total_steps,
                    "wall_sec": round(time.monotonic() - tick, 2),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "math_deep_ce": round(float(m_vec[0].item()) / g_math_tok, 5),
                    "fineweb_1024_ce": round(float(m_vec[4].item()) / (fw_local_valid * world), 5),
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                }
                if raw_model.is_dynamic:
                    row.update(
                        math_inter_ce=round(float(m_vec[1].item()) / g_math_tok, 5),
                        math_short_ce=round(float(m_vec[2].item()) / g_math_tok, 5),
                        route_loss=round(float(m_vec[3].item()) / world, 5),
                    )
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[preadapt-sft {a.mode}] {json.dumps(row)}", flush=True)

        if step % a.eval_every == 0 or step == total_steps:
            if rank == 0:
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{step}.json", val)
                print(f"[preadapt-sft {a.mode}] step {step} subval: {json.dumps(val)}", flush=True)
                sel = (
                    0.5 * val["subval_inter_ce"] + 0.5 * val["subval_deep_ce"]
                    if raw_model.is_dynamic
                    else val["subval_deep_ce"]
                )
                if sel <= best_score:
                    best_score = sel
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
                            "math_supervised_tokens": cum_math_tok,
                            "fineweb_supervised_tokens": cum_fw_tok,
                        },
                    )
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_pipeline(a):
    """Reserve `devices` (e.g. 2 GPUs), run FineMath pre-adaptation, then chain directly into registered-v2 SFT."""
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
        preadapt_out = a.out_root / "preadapt" / a.arm_name
        sft_out = a.out_root / "sft-v2" / a.arm_name

        if not (preadapt_out / "done.json").is_file():
            cmd_pre = [
                str(torchrun_bin),
                "--standalone",
                f"--nproc_per_node={len(indices)}",
                str(Path(__file__).resolve()),
                "preadapt-worker",
                "--mode",
                a.mode,
                "--model",
                str(a.model),
                "--preadapt-data",
                str(a.preadapt_data),
                "--out",
                str(preadapt_out),
                "--steps",
                str(a.preadapt_steps),
                "--batch-per-gpu",
                str(a.batch_per_gpu),
                "--finemath-micro-per-step",
                str(a.finemath_micro_per_step),
                "--lr",
                str(a.preadapt_lr),
                "--lr-min",
                str(a.preadapt_lr_min),
                "--route-deep-rate",
                str(a.route_deep_rate),
                "--eval-every",
                str(a.preadapt_eval_every),
                "--log-every",
                str(a.preadapt_log_every),
                "--seed",
                str(a.seed),
            ]
            if a.fp32_ddp:
                cmd_pre.append("--fp32-ddp")
            if a.seam_only:
                cmd_pre.append("--seam-only")
            print(f"[pipeline {a.arm_name}] Stage 1 Pre-Adapt on GPUs {indices} ({uuids})", flush=True)
            subprocess.run(cmd_pre, env=env, check=True)

        if not (sft_out / "done.json").is_file():
            cmd_sft = [
                str(torchrun_bin),
                "--standalone",
                f"--nproc_per_node={len(indices)}",
                str(Path(__file__).resolve()),
                "sft-worker",
                "--mode",
                a.mode,
                "--model",
                str(a.model),
                "--init-ckpt",
                str(preadapt_out / "final.pt"),
                "--sft-data",
                str(a.sft_data),
                "--out",
                str(sft_out),
                "--batch-math",
                str(a.sft_batch_math),
                "--math-micro-per-step",
                str(a.sft_math_micro_per_step),
                "--lr",
                str(a.sft_lr),
                "--lr-min",
                str(a.sft_lr_min),
                "--route-deep-rate",
                str(a.route_deep_rate),
                "--eval-every",
                str(a.sft_eval_every),
                "--log-every",
                str(a.sft_log_every),
                "--seed",
                str(a.seed),
            ]
            if a.sft_max_steps is not None:
                cmd_sft.extend(["--max-steps", str(a.sft_max_steps)])
            print(f"[pipeline {a.arm_name}] Stage 2 v2-SFT on GPUs {indices} ({uuids})", flush=True)
            subprocess.run(cmd_sft, env=env, check=True)
    finally:
        for ls in leases:
            ls.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pd = sub.add_parser("prepare-data")
    pd.add_argument(
        "--finemath-dir",
        type=Path,
        default=Path("/data/zhuoxu/datasets/skipllm-math-cot/sources/v3-expansion/finemath-4plus"),
    )
    pd.add_argument("--fineweb-dir", type=Path, default=Path("/data/zhuoxu/datasets/fineweb-edu-score-4-dedup"))
    pd.add_argument("--math-cot-root", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot"))
    pd.add_argument(
        "--sft-splits-dir",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/splits"),
    )
    pd.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    pd.add_argument("--context", type=int, default=1024)
    pd.add_argument("--min-doc-tokens", type=int, default=256)
    pd.add_argument("--finemath-max-rows", type=int, default=300000)
    pd.add_argument("--finemath-dev-rows", type=int, default=256)
    pd.add_argument("--fineweb-train-rows", type=int, default=65536)
    pd.add_argument("--fineweb-dev-rows", type=int, default=128)
    pd.add_argument(
        "--out",
        type=Path,
        default=Path("/data/zhuoxu/datasets/skipllm-08b-finemath-preadapt-t1024"),
    )
    pd.set_defaults(run=prepare_preadapt_data)

    pw = sub.add_parser("preadapt-worker")
    pw.add_argument("--mode", choices=ALL_MODES, required=True)
    pw.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    pw.add_argument("--preadapt-data", type=Path, required=True)
    pw.add_argument("--out", type=Path, required=True)
    pw.add_argument("--context", type=int, default=1024)
    pw.add_argument("--steps", type=int, default=8000)
    pw.add_argument("--batch-per-gpu", type=int, default=4)
    pw.add_argument("--finemath-micro-per-step", type=int, default=4)
    pw.add_argument("--fp32-ddp", action="store_true")
    pw.add_argument("--seam-only", action="store_true")
    pw.add_argument("--prefix-deep-tokens", type=int, default=128)
    pw.add_argument("--lr", type=float, default=8e-5)
    pw.add_argument("--lr-min", type=float, default=1e-5)
    pw.add_argument("--weight-decay", type=float, default=0.01)
    pw.add_argument("--inter-weight", type=float, default=0.50)
    pw.add_argument("--deep-weight", type=float, default=0.35)
    pw.add_argument("--short-weight", type=float, default=0.15)
    pw.add_argument("--route-weight", type=float, default=0.05)
    pw.add_argument("--route-deep-rate", type=float, default=0.30)
    pw.add_argument("--router-mask-warmup", type=int, default=400)
    pw.add_argument("--chunk", type=int, default=256)
    pw.add_argument("--eval-batch", type=int, default=4)
    pw.add_argument("--eval-every", type=int, default=1000)
    pw.add_argument("--log-every", type=int, default=100)
    pw.add_argument("--seed", type=int, default=3417)
    pw.set_defaults(run=run_preadapt_worker)

    sw = sub.add_parser("sft-worker")
    sw.add_argument("--mode", choices=ALL_MODES, required=True)
    sw.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    sw.add_argument("--init-ckpt", type=Path, required=True)
    sw.add_argument(
        "--sft-data",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/tokenized"),
    )
    sw.add_argument("--out", type=Path, required=True)
    sw.add_argument("--context", type=int, default=1024)
    sw.add_argument("--epochs", type=int, default=2)
    sw.add_argument("--max-steps", type=int)
    sw.add_argument("--batch-math", type=int, default=3)
    sw.add_argument("--math-micro-per-step", type=int, default=5)
    sw.add_argument("--batch-fineweb", type=int, default=1)
    sw.add_argument("--lr", type=float, default=5e-5)
    sw.add_argument("--lr-min", type=float, default=5e-6)
    sw.add_argument("--weight-decay", type=float, default=0.01)
    sw.add_argument("--inter-weight", type=float, default=0.50)
    sw.add_argument("--deep-weight", type=float, default=0.35)
    sw.add_argument("--short-weight", type=float, default=0.15)
    sw.add_argument("--route-weight", type=float, default=0.05)
    sw.add_argument("--route-deep-rate", type=float, default=0.30)
    sw.add_argument("--chunk", type=int, default=256)
    sw.add_argument("--eval-batch", type=int, default=4)
    sw.add_argument("--eval-every", type=int, default=200)
    sw.add_argument("--log-every", type=int, default=25)
    sw.add_argument("--seed", type=int, default=3417)
    sw.set_defaults(run=run_sft_from_preadapt_worker)

    pl = sub.add_parser("pipeline")
    pl.add_argument("--arm-name", required=True)
    pl.add_argument("--mode", choices=ALL_MODES, required=True)
    pl.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    pl.add_argument(
        "--preadapt-data",
        type=Path,
        default=Path("/data/zhuoxu/datasets/skipllm-08b-finemath-preadapt-t1024"),
    )
    pl.add_argument(
        "--sft-data",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/tokenized"),
    )
    pl.add_argument(
        "--out-root",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-08b-finemath-preadapt"),
    )
    pl.add_argument("--preadapt-steps", type=int, default=8000)
    pl.add_argument("--batch-per-gpu", type=int, default=4)
    pl.add_argument("--finemath-micro-per-step", type=int, default=4)
    pl.add_argument("--fp32-ddp", action="store_true")
    pl.add_argument("--seam-only", action="store_true")
    pl.add_argument("--preadapt-lr", type=float, default=8e-5)
    pl.add_argument("--preadapt-lr-min", type=float, default=1e-5)
    pl.add_argument("--preadapt-eval-every", type=int, default=1000)
    pl.add_argument("--preadapt-log-every", type=int, default=100)
    pl.add_argument("--sft-batch-math", type=int, default=3)
    pl.add_argument("--sft-math-micro-per-step", type=int, default=5)
    pl.add_argument("--sft-lr", type=float, default=5e-5)
    pl.add_argument("--sft-lr-min", type=float, default=5e-6)
    pl.add_argument("--sft-eval-every", type=int, default=200)
    pl.add_argument("--sft-log-every", type=int, default=25)
    pl.add_argument("--sft-max-steps", type=int)
    pl.add_argument("--route-deep-rate", type=float, default=0.30)
    pl.add_argument("--seed", type=int, default=3417)
    pl.add_argument("--devices", type=int, nargs="+", required=True)
    pl.set_defaults(run=run_pipeline)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

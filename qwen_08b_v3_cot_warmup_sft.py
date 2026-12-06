"""0.8B registered-v3 Two-Stage SFT: 300-step In-Distribution CoT Seam Warmup (freeze embed+L1-21) -> 2-epoch Full SFT."""

import argparse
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
from torch.nn.parallel import DistributedDataParallel
from transformers import Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import (
    FP32MasterAdamW,
    adamw_decay_groups,
    clip_bf16_grad_norm,
    configure_delta_kernel,
    configure_fla_convolution,
    load_text_teacher,
    stock_forward_fla_backward,
    write_json,
)
from qwen_math_cot_rollout import reserve_cards
from qwen_math_cot_sft import (
    build_epoch_schedule,
    build_replay_schedule,
    cosine_lr,
    save_checkpoint,
)
from qwen_native_skip import NativeSkipLM, route_slot_count
from qwen_native_skip_sft import (
    collate_math_with_prompt_mask,
    evaluate_subval_native,
    forward_loss_native_skip,
    scheduled_math_counts,
)


def run_worker(a):
    if a.fla_conv_backward and not a.bf16_zero:
        raise ValueError("--fla-conv-backward requires BF16 model weights (--bf16-zero)")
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
    # Stage 1 schedule (separate seed offset so Stage 2 sees exact identical 2-epoch schedule as baseline arm)
    s1_microbatches = build_epoch_schedule(
        train_groups,
        1,
        global_math_micro,
        a.math_micro_per_step,
        a.seed + 500,
    )[: a.seam_warmup_steps * a.math_micro_per_step]
    s1_counts = scheduled_math_counts(s1_microbatches, a.batch_math)
    s1_replay = build_replay_schedule(manifest, a.seam_warmup_steps, world * a.batch_fineweb, a.seed + 500)

    # Stage 2 schedule (exact match to baseline dyn15_24 arm)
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
    math_microbatches = math_microbatches[: total_steps * a.math_micro_per_step]
    batch_counts = scheduled_math_counts(math_microbatches, a.batch_math)
    replay_schedule = build_replay_schedule(manifest, total_steps, world * a.batch_fineweb, a.seed)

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
        route_writer_grad=False,
        long_seq_ckpt_threshold=640,
    )
    dtype = torch.bfloat16 if a.bf16_zero else torch.float32
    raw_model = raw_model.to(device=device, dtype=dtype).train()
    original_convs = (
        configure_fla_convolution(raw_model, implementation=stock_forward_fla_backward)
        if a.fla_conv_backward
        else ()
    )
    raw_model.checkpoint_vocab = False
    raw_model.reuse_oracle_kl = True
    raw_model.prefetch_route_width = True
    raw_model.checkpoint_middle_threshold = float("inf")
    raw_model.long_seq_ckpt_threshold = float("inf")

    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        val0 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
        write_json(a.out / "subval-step-0.json", val0)
        print(f"[{a.mode} cot-warmup] step 0 subval: {json.dumps(val0)}", flush=True)
    if world > 1:
        dist.barrier()

    def build_math_cache(micro_list):
        cache = []
        for idx in range(len(micro_list)):
            g_micro = micro_list[idx]
            rank_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
            batch = collate_math_with_prompt_mask(
                rank_slice,
                a.context,
                device,
                pad_to_multiple=64,
                with_token_indices=True,
            )
            cache.append((batch, sum(ex["full_ids"].numel() - ex["prompt_len"] for ex in rank_slice)))
        return cache

    # ==================== STAGE 1: Frozen embed + L1-21 CoT Seam Warmup ====================
    raw_model.freeze_for_seam()

    s1_trainable = [p for p in raw_model.parameters() if p.requires_grad]
    # Use fused AdamW for tiny Stage 1 parameter subset (Tail L22-24 + norm + route)
    s1_opt = torch.optim.AdamW(
        adamw_decay_groups(s1_trainable, a.weight_decay),
        lr=a.seam_lr,
        betas=(0.9, 0.95),
        fused=(dtype == torch.float32),
    )
    s1_student = (
        DistributedDataParallel(
            raw_model,
            device_ids=[local],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world > 1
        else raw_model
    )
    s1_cache = build_math_cache(s1_microbatches)
    s1_mask_rng = np.random.default_rng([a.seed + 500, 1777, rank])
    s1_warmup = max(15, round(0.10 * a.seam_warmup_steps))
    s1_tick = time.monotonic()

    for step in range(1, a.seam_warmup_steps + 1):
        lr_now = cosine_lr(step, a.seam_warmup_steps, s1_warmup, a.seam_lr, a.lr)
        for group in s1_opt.param_groups:
            group["lr"] = lr_now
        s1_opt.zero_grad(set_to_none=True)

        base_m = (step - 1) * a.math_micro_per_step
        batches = s1_cache[base_m : base_m + a.math_micro_per_step]
        local_math_batches, _ = zip(*batches, strict=True)
        global_math_tok = sum(total for total, _ in s1_counts[base_m : base_m + a.math_micro_per_step])
        math_token_scale = a.math_weight * (world / max(global_math_tok, 1))

        for micro, batch in enumerate(local_math_batches):
            inp_m, lbl_m, pmask_m, tidx_m = batch
            use_r = bool(step > 100 and s1_mask_rng.random() < 0.50)
            with s1_student.no_sync() if world > 1 else nullcontext():
                tok_loss_sum, r_loss, _ = forward_loss_native_skip(
                    s1_student,
                    raw_model,
                    inp_m,
                    lbl_m,
                    pmask_m,
                    inter_weight=a.inter_weight,
                    deep_weight=a.deep_weight,
                    short_weight=a.short_weight,
                    route_deep_rate=a.route_deep_rate,
                    use_router_for_interleave=use_r,
                    chunk=a.chunk,
                    training=True,
                    is_math_batch=True,
                    world=world,
                    device=device,
                    route_sizes=s1_counts[base_m + micro][1],
                    token_indices=tidx_m,
                )
                (tok_loss_sum * math_token_scale + (a.route_weight / a.math_micro_per_step) * r_loss).backward()

        fw_indices = s1_replay[step - 1, rank * a.batch_fineweb : (rank + 1) * a.batch_fineweb]
        fw_arr = torch.as_tensor(fw_train_rows[fw_indices].astype(np.int64), device=device)
        fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
        fw_pmask = torch.zeros_like(fw_inp, dtype=torch.bool)
        fw_pmask[:, :128] = True
        fw_local_valid = int(fw_lbl.numel())
        valid = torch.arange(fw_local_valid, device=device)
        decode = valid.view_as(fw_lbl)[:, 128:].reshape(-1)
        fw_active_width = (
            max(1, 128 + route_slot_count(decode.numel(), a.route_deep_rate)) if fw_lbl.size(0) == 1 else None
        )
        fw_loss_sum, fw_zero_route, _ = forward_loss_native_skip(
            s1_student,
            raw_model,
            fw_inp,
            fw_lbl,
            fw_pmask,
            inter_weight=a.inter_weight,
            deep_weight=a.deep_weight,
            short_weight=a.short_weight,
            route_deep_rate=a.route_deep_rate,
            use_router_for_interleave=bool(step > 100),
            chunk=a.chunk,
            training=True,
            is_math_batch=False,
            world=world,
            device=device,
            token_indices=(valid, decode),
            active_width=fw_active_width,
        )
        ((1.0 - a.math_weight) * (fw_loss_sum / fw_local_valid) + fw_zero_route).backward()
        if dtype == torch.bfloat16:
            clip_bf16_grad_norm(s1_trainable, 1.0)
        else:
            torch.nn.utils.clip_grad_norm_(s1_trainable, 1.0)
        s1_opt.step()

    del s1_cache, s1_student, s1_opt
    torch.cuda.empty_cache()

    if rank == 0:
        val_s1 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
        val_s1["seam_warmup_seconds"] = round(time.monotonic() - s1_tick, 2)
        write_json(a.out / "subval-after-stage1-warmup.json", val_s1)
        print(f"[{a.mode} cot-warmup] after {a.seam_warmup_steps}-step Stage 1: {json.dumps(val_s1)}", flush=True)
    if world > 1:
        dist.barrier()

    # ==================== STAGE 2: Full-Param 2-Epoch Interleaved SFT ====================
    raw_model.requires_grad_(True)
    raw_model.seam_only = False
    raw_model.route_writer_grad = True
    raw_model.checkpoint_middle_threshold = 640

    groups = adamw_decay_groups(raw_model.parameters(), a.weight_decay)
    optimizer_options = dict(lr=a.lr, betas=(0.9, 0.95))
    if a.bf16_zero and world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(
            groups,
            optimizer_class=FP32MasterAdamW,
            parameters_as_bucket_view=True,
            **optimizer_options,
        )
    elif a.bf16_zero:
        opt = FP32MasterAdamW(groups, **optimizer_options)
    else:
        opt = torch.optim.AdamW(groups, fused=True, **optimizer_options)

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

    warmup_steps = max(20, round(0.05 * total_steps))
    design = {
        "scheme": "scheme_a_native_skip_cot_seam_warmup",
        "mode": a.mode,
        "is_dynamic": True,
        "short_depth": raw_model.short_depth,
        "full_depth": raw_model.full_depth,
        "base_model": str(a.model.resolve()),
        "sft_data": str(a.data.resolve()),
        "seam_warmup_steps": a.seam_warmup_steps,
        "seam_lr": a.seam_lr,
        "epochs": a.epochs,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "world": world,
        "batch_math": a.batch_math,
        "math_micro_per_step": a.math_micro_per_step,
        "math_questions_per_step": global_math_micro * a.math_micro_per_step,
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "route_deep_rate": a.route_deep_rate,
        "bf16_zero": a.bf16_zero,
        "fla_conv_backward": a.fla_conv_backward,
        "seed": a.seed,
    }
    if rank == 0:
        write_json(a.out / "design.json", design)
    if world > 1:
        dist.barrier()

    math_cache = build_math_cache(math_microbatches)
    mask_rng = np.random.default_rng([a.seed, 1777, rank])
    best_score = math.inf
    best_step = 0
    cum_math_supervised = 0
    cum_fw_supervised = 0
    tick = time.monotonic()

    for step in range(1, total_steps + 1):
        lr_now = cosine_lr(step, total_steps, warmup_steps, a.lr, a.lr_min)
        for group in opt.param_groups:
            group["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        base_m = (step - 1) * a.math_micro_per_step
        batches = math_cache[base_m : base_m + a.math_micro_per_step]
        local_math_batches, _ = zip(*batches, strict=True)
        global_math_tok = sum(total for total, _ in batch_counts[base_m : base_m + a.math_micro_per_step])
        cum_math_supervised += global_math_tok
        math_token_scale = a.math_weight * (world / max(global_math_tok, 1))

        step_math_deep_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_inter_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_short_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_route_sum = torch.zeros((), device=device, dtype=torch.float32)

        for micro, batch in enumerate(local_math_batches):
            inp_m, lbl_m, pmask_m, tidx_m = batch
            # Router + Tail already warmed up in Stage 1 -> 50/50 online routing from step 1
            use_r = bool(mask_rng.random() < 0.50)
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
                    use_router_for_interleave=use_r,
                    chunk=a.chunk,
                    training=True,
                    is_math_batch=True,
                    world=world,
                    device=device,
                    route_sizes=batch_counts[base_m + micro][1],
                    token_indices=tidx_m,
                )
                (tok_loss_sum * math_token_scale + (a.route_weight / a.math_micro_per_step) * r_loss).backward()
            step_math_deep_sum += st["deep_ce_sum"]
            step_math_inter_sum += st["inter_ce_sum"]
            step_math_short_sum += st["short_ce_sum"]
            step_math_kl_sum += st["short_kl_sum"]
            step_route_sum += st["route_loss"] / a.math_micro_per_step

        fw_indices = replay_schedule[step - 1, rank * a.batch_fineweb : (rank + 1) * a.batch_fineweb]
        fw_arr = torch.as_tensor(fw_train_rows[fw_indices].astype(np.int64), device=device)
        fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
        fw_pmask = torch.zeros_like(fw_inp, dtype=torch.bool)
        fw_pmask[:, :128] = True
        fw_local_valid = int(fw_lbl.numel())
        valid = torch.arange(fw_local_valid, device=device)
        decode = valid.view_as(fw_lbl)[:, 128:].reshape(-1)
        fw_active_width = (
            max(1, 128 + route_slot_count(decode.numel(), a.route_deep_rate)) if fw_lbl.size(0) == 1 else None
        )
        cum_fw_supervised += fw_local_valid * world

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
            use_router_for_interleave=True,
            chunk=a.chunk,
            training=True,
            is_math_batch=False,
            world=world,
            device=device,
            token_indices=(valid, decode),
            active_width=fw_active_width,
        )
        ((1.0 - a.math_weight) * (fw_loss_sum / fw_local_valid) + fw_zero_route).backward()

        grad_norm = (
            clip_bf16_grad_norm(student.parameters(), 1.0)
            if a.bf16_zero
            else torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        )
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
                row = {
                    "step": step,
                    "total_steps": total_steps,
                    "wall_sec": round(time.monotonic() - tick, 2),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "math_deep_ce": round(float(metrics_vec[0].item()) / global_math_tok, 5),
                    "math_inter_ce": round(float(metrics_vec[1].item()) / global_math_tok, 5),
                    "math_short_ce": round(float(metrics_vec[2].item()) / global_math_tok, 5),
                    "math_short_kl": round(float(metrics_vec[3].item()) / global_math_tok, 5),
                    "route_loss": round(float(metrics_vec[4].item()) / world, 5),
                    "fineweb_1024_ce": round(float(metrics_vec[5].item()) / (fw_local_valid * world), 5),
                    "math_supervised_tokens": cum_math_supervised,
                    "fineweb_supervised_tokens": cum_fw_supervised,
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                }
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{a.mode} cot-warmup] {json.dumps(row)}", flush=True)

        if step % a.eval_every == 0 or step == total_steps:
            if rank == 0:
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                write_json(a.out / f"subval-step-{step}.json", val)
                print(f"[{a.mode} cot-warmup] step {step} subval: {json.dumps(val)}", flush=True)
                sel_score = 0.5 * val["subval_inter_ce"] + 0.5 * val["subval_deep_ce"]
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
                            "seam_warmup_steps": a.seam_warmup_steps,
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
            "--nnodes=1",
            f"--nproc_per_node={len(indices)}",
            "--rdzv_backend=c10d",
            f"--rdzv_endpoint=127.0.0.1:{29510 + int(indices[0])}",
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
            "--seam-warmup-steps",
            str(a.seam_warmup_steps),
            "--seam-lr",
            str(a.seam_lr),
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
        if a.fla_conv_backward:
            cmd.append("--fla-conv-backward")
        print(f"[launch cot-warmup {a.mode}] Reserved GPUs indices={indices} uuids={uuids}", flush=True)
        subprocess.run(cmd, env=env, check=True)
    finally:
        for lease in leases:
            lease.close()


def add_args(p):
    p.add_argument("--mode", default="dyn15_24")
    p.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    p.add_argument(
        "--data",
        type=Path,
        default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v3/train-tokenized-9b"),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--seam-warmup-steps", type=int, default=300)
    p.add_argument("--seam-lr", type=float, default=1.2e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int)
    p.add_argument("--bf16-zero", action="store_true")
    p.add_argument("--fla-conv-backward", action="store_true")
    p.add_argument("--batch-math", type=int, default=4)
    p.add_argument("--math-micro-per-step", type=int, default=4)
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
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=3417)


def run_launch_baseline(a):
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
        sft_script = Path(__file__).resolve().with_name("qwen_native_skip_sft.py")
        cmd = [
            str(torchrun_bin),
            "--nnodes=1",
            f"--nproc_per_node={len(indices)}",
            "--rdzv_backend=c10d",
            f"--rdzv_endpoint=127.0.0.1:{29520 + int(indices[0])}",
            str(sft_script),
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
            "--chunk",
            str(a.chunk),
            "--eval-every",
            str(a.eval_every),
            "--log-every",
            str(a.log_every),
            "--seed",
            str(a.seed),
            "--bf16-zero",
            "--fla-conv-backward",
            "--no-vocab-checkpoint",
            "--precompute-batch-counts",
            "--precompute-token-indices",
            "--cache-math-batches",
        ]
        if a.max_steps is not None:
            cmd.extend(["--max-steps", str(a.max_steps)])
        print(f"[launch baseline {a.mode}] Reserved GPUs indices={indices} uuids={uuids}", flush=True)
        subprocess.run(cmd, env=env, check=True)
    finally:
        for lease in leases:
            lease.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    ln = sub.add_parser("launch")
    add_args(ln)
    ln.add_argument("--devices", type=int, nargs="+", default=[4, 5, 6, 7])
    ln.set_defaults(run=run_launch)

    lb = sub.add_parser("launch-baseline")
    add_args(lb)
    lb.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3])
    lb.set_defaults(run=run_launch_baseline)

    wk = sub.add_parser("worker")
    add_args(wk)
    wk.set_defaults(run=run_worker)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

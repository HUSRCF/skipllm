"""200-step symmetric GSM8K-Polish fine-tuning (50% GSM8K/train + 50% non-GSM8K v3, lr=1e-5)."""

from __future__ import annotations

import argparse
import json
import os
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
from torch.optim.adamw import adamw

from native_reader_qwen35_pilot import (
    FP32MasterAdamW,
    adamw_decay_groups,
    clip_bf16_grad_norm,
    configure_delta_kernel,
    configure_fla_convolution,
    load_fp32_master_state_dict,
    load_text_teacher,
    stock_forward_fla_backward,
    write_json,
)
from qwen_math_cot_sft import (
    build_replay_schedule,
    cosine_lr,
    deep_ce_and_targets,
    save_checkpoint,
)
from qwen_native_skip import NativeSkipLM, route_slot_count
from qwen_native_skip_sft import (
    ALL_MODES,
    collate_math_with_prompt_mask,
    evaluate_subval_native,
    forward_loss_native_skip,
    scheduled_math_counts,
)


class CPUOffloadFP32MasterAdamW(torch.optim.Optimizer):
    """Exact FP32 master-weight AdamW with CPU-resident states and 64 MiB chunked pinned BF16 PCIe staging."""

    def __init__(self, params, lr, betas, weight_decay=0.01, eps=1e-8, stage_mb: int = 64):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps))
        self._cap_elems = (stage_mb * (1 << 20)) // 2  # BF16 elements in 64 MiB
        self._gpu_stage: torch.Tensor | None = None
        self._cpu_stage: torch.Tensor | None = None

    def load_state_dict(self, state_dict: dict) -> None:
        load_fp32_master_state_dict(self, state_dict, offload_cpu=True)

    def _stages(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._gpu_stage is None or self._gpu_stage.device != device:
            self._gpu_stage = torch.empty((self._cap_elems,), device=device, dtype=torch.bfloat16)
        if self._cpu_stage is None:
            self._cpu_stage = torch.empty((self._cap_elems,), device="cpu", dtype=torch.bfloat16, pin_memory=True)
        return self._gpu_stage, self._cpu_stage

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            replicas = [p for p in group["params"] if p.grad is not None]
            if not replicas:
                continue
            gpu_stage, cpu_stage = self._stages(replicas[0].device)
            cap = self._cap_elems
            states = [self.state[p] for p in replicas]
            for p, state in zip(replicas, states, strict=True):
                if not state:
                    m = torch.empty(p.shape, device="cpu", dtype=torch.float32)
                    flat_p = p.detach().contiguous().view(-1)
                    flat_m = m.view(-1)
                    for start in range(0, flat_p.numel(), cap):
                        sl = flat_p[start : start + cap]
                        n = sl.numel()
                        gpu_stage[:n].copy_(sl)
                        cpu_stage[:n].copy_(gpu_stage[:n], non_blocking=False)
                        flat_m[start : start + n].copy_(cpu_stage[:n])
                    state.update(
                        master=m,
                        exp_avg=torch.zeros_like(m, dtype=torch.float32),
                        exp_avg_sq=torch.zeros_like(m, dtype=torch.float32),
                        step=torch.zeros((), device="cpu", dtype=torch.float32),
                    )
                if "grad_buf" not in state:
                    state["grad_buf"] = torch.empty(p.shape, device="cpu", dtype=torch.float32)

            # Chunked BF16 D2H transfer via 64 MiB pinned staging buffer (zero multi-GB temporary GPU/CPU allocs)
            pending: list[tuple[torch.Tensor, torch.Tensor]] = []
            pending_elems = 0

            def flush_d2h() -> None:
                nonlocal pending, pending_elems
                if not pending:
                    return
                off = 0
                for g_flat, _ in pending:
                    n = g_flat.numel()
                    gpu_stage[off : off + n].copy_(g_flat)
                    off += n
                cpu_stage[:pending_elems].copy_(gpu_stage[:pending_elems], non_blocking=False)
                off = 0
                for _, dst_flat in pending:
                    n = dst_flat.numel()
                    dst_flat.copy_(cpu_stage[off : off + n])
                    off += n
                pending = []
                pending_elems = 0

            cpu_grads = []
            for p, state in zip(replicas, states, strict=True):
                g_buf = state["grad_buf"]
                g_flat = p.grad.detach().contiguous().view(-1)
                dst_flat = g_buf.view(-1)
                if g_flat.numel() > cap:
                    flush_d2h()
                    for start in range(0, g_flat.numel(), cap):
                        sl = g_flat[start : start + cap]
                        n = sl.numel()
                        gpu_stage[:n].copy_(sl)
                        cpu_stage[:n].copy_(gpu_stage[:n], non_blocking=False)
                        dst_flat[start : start + n].copy_(cpu_stage[:n])
                else:
                    if pending_elems + g_flat.numel() > cap:
                        flush_d2h()
                    pending.append((g_flat, dst_flat))
                    pending_elems += g_flat.numel()
                cpu_grads.append(g_buf)
            flush_d2h()

            masters = [s["master"] for s in states]
            adamw(
                masters,
                cpu_grads,
                [s["exp_avg"] for s in states],
                [s["exp_avg_sq"] for s in states],
                [],
                [s["step"] for s in states],
                foreach=True,
                fused=False,
                amsgrad=False,
                beta1=group["betas"][0],
                beta2=group["betas"][1],
                lr=group["lr"],
                weight_decay=group["weight_decay"],
                eps=group["eps"],
                maximize=False,
            )

            # Chunked BF16 H2D transfer of updated weights via 64 MiB pinned staging buffer
            h2d_pending: list[tuple[torch.Tensor, torch.Tensor]] = []
            h2d_elems = 0

            def flush_h2d() -> None:
                nonlocal h2d_pending, h2d_elems
                if not h2d_pending:
                    return
                off = 0
                for m_flat, _ in h2d_pending:
                    n = m_flat.numel()
                    cpu_stage[off : off + n].copy_(m_flat)
                    off += n
                gpu_stage[:h2d_elems].copy_(cpu_stage[:h2d_elems], non_blocking=False)
                off = 0
                for _, p_flat in h2d_pending:
                    n = p_flat.numel()
                    p_flat.copy_(gpu_stage[off : off + n])
                    off += n
                h2d_pending = []
                h2d_elems = 0

            for p, m in zip(replicas, masters, strict=True):
                p_flat = p.view(-1)
                m_flat = m.view(-1)
                if m_flat.numel() > cap:
                    flush_h2d()
                    for start in range(0, m_flat.numel(), cap):
                        sl = m_flat[start : start + cap]
                        n = sl.numel()
                        cpu_stage[:n].copy_(sl)
                        gpu_stage[:n].copy_(cpu_stage[:n], non_blocking=False)
                        p_flat[start : start + n].copy_(gpu_stage[:n])
                else:
                    if h2d_elems + m_flat.numel() > cap:
                        flush_h2d()
                    h2d_pending.append((m_flat, p_flat))
                    h2d_elems += m_flat.numel()
            flush_h2d()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return loss


@torch.no_grad()
def sync_gradients_avg(params: list[torch.nn.Parameter], world: int, bucket_cap_mb: int = 64) -> None:
    """Synchronize and average BF16 gradients across ranks in FP32 using a single bounded 64 MiB buffer."""
    if world <= 1:
        return
    cap_elems = (bucket_cap_mb * (1 << 20)) // 4
    buf = torch.empty((cap_elems,), device=params[0].device, dtype=torch.float32)
    chunk: list[torch.Tensor] = []
    chunk_elems = 0

    def flush() -> None:
        nonlocal chunk, chunk_elems
        if not chunk:
            return
        view = buf[:chunk_elems]
        offset = 0
        for g in chunk:
            n = g.numel()
            view[offset : offset + n].copy_(g)
            offset += n
        dist.all_reduce(view, op=dist.ReduceOp.SUM)
        view.mul_(1.0 / world)
        offset = 0
        for g in chunk:
            n = g.numel()
            g.copy_(view[offset : offset + n])
            offset += n
        chunk = []
        chunk_elems = 0

    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        elif not p.grad.is_contiguous():
            p.grad = p.grad.contiguous()
        flat_g = p.grad.view(-1)
        if flat_g.numel() > cap_elems:
            flush()
            for start in range(0, flat_g.numel(), cap_elems):
                sl = flat_g[start : start + cap_elems]
                view = buf[: sl.numel()]
                view.copy_(sl)
                dist.all_reduce(view, op=dist.ReduceOp.SUM)
                view.mul_(1.0 / world)
                sl.copy_(view)
        else:
            if chunk_elems + flat_g.numel() > cap_elems:
                flush()
            chunk.append(flat_g)
            chunk_elems += flat_g.numel()
    flush()


@torch.inference_mode()
def evaluate_gsm8k_subval_quantiles(raw_model: NativeSkipLM, gsm8k_examples: list[dict], a: argparse.Namespace, device: torch.device) -> dict:
    """Teacher-forced router quantiles and CE on the 134 held-out sub-val GSM8K items."""
    raw_model.eval()
    deep_ce_sum = 0.0
    total_toks = 0
    scores_list = []
    for idx in range(0, len(gsm8k_examples), a.eval_batch):
        batch_ex = gsm8k_examples[idx : idx + a.eval_batch]
        inputs, labels, prompt_mask = collate_math_with_prompt_mask(batch_ex, a.context, device, pad_to_multiple=64)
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
        total_toks += st["n_valid"]
        deep_ce_sum += float(st["deep_ce_sum"].item())
        if raw_model.is_dynamic:
            scores_list.append(st["scores_dec"].float().cpu().numpy())
    out = {
        "gsm8k_subval_tokens": total_toks,
        "gsm8k_subval_deep_ce": round(deep_ce_sum / max(total_toks, 1), 6),
    }
    if raw_model.is_dynamic and scores_list:
        s_arr = np.concatenate(scores_list)
        rates = {
            "d28_0": 0.280,
            "d30_0": 0.300,
            "d31_5": 0.315,
            "d32_08_isolat": (23.85 - 20.0) / 12.0 if raw_model.full_depth == 32 else 0.300,
            "d32_8": 0.328,
            "d33_33_isolayer": 1.0 / 3.0,
        }
        out["gsm8k_subval_decode_tokens"] = int(s_arr.size)
        out["gsm8k_subval_tau_grid"] = {
            k: round(float(np.quantile(s_arr, 1.0 - r)), 6) for k, r in rates.items()
        }
    raw_model.train()
    return out


def run_worker(a: argparse.Namespace) -> None:
    torch.set_num_threads(4 if a.cpu_offload_opt else 1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    manifest = json.loads((a.data / "sft-data-manifest.json").read_text())
    subval_examples = torch.load(a.data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    gsm8k_subval_examples = torch.load(a.data / "math-subval-gsm8k-134.pt", map_location="cpu", weights_only=False)
    step_questions = torch.load(a.data / "polish-200steps-64q.pt", map_location="cpu", weights_only=False)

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

    total_steps = min(a.steps, len(step_questions))
    global_math_micro = world * a.batch_math
    if not a.calib_only:
        if global_math_micro * a.math_micro_per_step != 64:
            raise ValueError(f"Expected 64 questions/step, got {global_math_micro} * {a.math_micro_per_step}")
        math_microbatches = []
        for s in range(total_steps):
            q64 = step_questions[s]
            for m in range(a.math_micro_per_step):
                math_microbatches.append(q64[m * global_math_micro : (m + 1) * global_math_micro])
        batch_counts = scheduled_math_counts(math_microbatches, a.batch_math)
        replay_schedule = build_replay_schedule(
            manifest, total_steps, world * a.batch_fineweb * a.replay_micro_per_step, a.seed
        ).reshape(total_steps, a.replay_micro_per_step, world, a.batch_fineweb)
    else:
        math_microbatches, batch_counts, replay_schedule = [], [], None

    text_backbone = load_text_teacher(a.model)
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk kernel, got {kernel}")

    raw_model = NativeSkipLM(
        text_backbone,
        mode=a.mode,
        route_writer_grad=True,
        long_seq_ckpt_threshold=a.ckpt_seq_len,
    )
    init_blob = torch.load(a.init_checkpoint, map_location="cpu", mmap=True, weights_only=True)
    raw_model.load_state_dict(init_blob["model"], strict=True)
    del init_blob

    raw_model.requires_grad_(True)
    raw_model = raw_model.to(device=device, dtype=torch.bfloat16).train()
    if a.fla_conv_backward:
        configure_fla_convolution(raw_model, implementation=stock_forward_fla_backward)
    raw_model.checkpoint_vocab = True
    raw_model.checkpoint_middle = True
    raw_model.joint_vocab = False
    raw_model.reuse_oracle_kl = False
    raw_model.prefetch_route_width = False

    if a.calib_only:
        if rank == 0:
            a.out.mkdir(parents=True, exist_ok=True)
            val0 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
            g0 = evaluate_gsm8k_subval_quantiles(raw_model, gsm8k_subval_examples, a, device)
            combined = {**val0, **g0}
            write_json(a.out / "calib-quantiles.json", combined)
            print(json.dumps(combined, indent=2), flush=True)
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        return

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    opt_cls = CPUOffloadFP32MasterAdamW if a.cpu_offload_opt else FP32MasterAdamW
    groups = adamw_decay_groups(trainable_params, a.weight_decay)
    optimizer_options = dict(lr=a.lr, betas=(0.9, 0.95))
    if world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(
            groups, optimizer_class=opt_cls, parameters_as_bucket_view=True, **optimizer_options,
        )
    else:
        opt = opt_cls(groups, **optimizer_options)
    student = raw_model

    design = {
        "scheme": "gsm8k_polish_symmetric_200steps",
        "mode": a.mode,
        "is_dynamic": raw_model.is_dynamic,
        "short_depth": raw_model.short_depth,
        "full_depth": raw_model.full_depth,
        "base_model": str(a.model.resolve()),
        "init_checkpoint": str(a.init_checkpoint.resolve()),
        "polish_data": str(a.data.resolve()),
        "total_steps": total_steps,
        "warmup_steps": a.warmup_steps,
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "weight_decay": a.weight_decay,
        "weight_decay_min_ndim": 2,
        "gsm8k_fraction": 0.5,
        "non_gsm8k_v3_fraction": 0.5,
        "math_loss_weight": a.math_weight,
        "fineweb_loss_weight": round(1.0 - a.math_weight, 6),
        "cpu_offload_opt": a.cpu_offload_opt,
        "seed": a.seed,
    }

    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        val0 = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
        g0 = evaluate_gsm8k_subval_quantiles(raw_model, gsm8k_subval_examples, a, device)
        write_json(a.out / "subval-step-0.json", {**val0, **g0})
        print(f"[{a.mode} polish] step 0: {json.dumps({**val0, **g0})}", flush=True)
        torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()

    mask_rng = np.random.default_rng([a.seed, 2026])
    tick = time.monotonic()

    for step in range(1, total_steps + 1):
        lr_now = cosine_lr(step, total_steps, a.warmup_steps, a.lr, a.lr_min)
        for group in opt.param_groups:
            group["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        base_m = (step - 1) * a.math_micro_per_step
        global_math_tok = sum(total for total, _ in batch_counts[base_m : base_m + a.math_micro_per_step])
        global_dec_tok = sum(sum(per_r) for _, per_r in batch_counts[base_m : base_m + a.math_micro_per_step])
        math_token_scale = a.math_weight * (world / max(global_math_tok, 1))

        step_math_deep_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_inter_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_math_short_sum = torch.zeros((), device=device, dtype=torch.float32)
        step_route_sum = torch.zeros((), device=device, dtype=torch.float32)

        for micro in range(a.math_micro_per_step):
            g_micro = math_microbatches[base_m + micro]
            route_sizes_m = batch_counts[base_m + micro][1]
            rank_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
            inp_m, lbl_m, pmask_m, tidx_m = collate_math_with_prompt_mask(
                rank_slice, a.context, device, pad_to_multiple=64, with_token_indices=True
            )
            use_r = bool(mask_rng.random() < 0.50)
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
                route_sizes=route_sizes_m,
                token_indices=tidx_m,
            )
            scaled = tok_loss_sum * math_token_scale
            if raw_model.is_dynamic:
                dec_scale_m = (route_sizes_m[rank] * world) / max(global_dec_tok, 1)
                scaled = scaled + (a.route_weight * dec_scale_m) * r_loss
            scaled.backward()
            step_math_deep_sum += st["deep_ce_sum"]
            if raw_model.is_dynamic:
                step_math_inter_sum += st["inter_ce_sum"]
                step_math_short_sum += st["short_ce_sum"]
                step_route_sum += st["route_loss"] * (route_sizes_m[rank] / max(global_dec_tok, 1))

        fw_ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        fw_tok_local = 0
        for r_micro in range(a.replay_micro_per_step):
            fw_indices = replay_schedule[step - 1, r_micro, rank]
            fw_arr = torch.as_tensor(fw_train_rows[fw_indices].astype(np.int64), device=device)
            fw_inp, fw_lbl = fw_arr[:, :-1], fw_arr[:, 1:]
            fw_pmask = torch.zeros_like(fw_inp, dtype=torch.bool)
            fw_pmask[:, :128] = True
            n_valid = int(fw_lbl.numel())
            fw_tok_local += n_valid
            valid = torch.arange(n_valid, device=device)
            decode = valid.view_as(fw_lbl)[:, 128:].reshape(-1)
            fw_active_width = (
                max(1, 128 + route_slot_count(decode.numel(), a.route_deep_rate)) if fw_lbl.size(0) == 1 else None
            )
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
                use_router_for_interleave=True,
                chunk=a.chunk,
                training=True,
                is_math_batch=False,
                world=world,
                device=device,
                token_indices=(valid, decode),
                active_width=fw_active_width,
            )
            (
                (1.0 - a.math_weight) * (fw_loss_sum / (n_valid * a.replay_micro_per_step))
                + (fw_route / a.replay_micro_per_step)
            ).backward()
            fw_ce_sum += fw_st["deep_ce_sum"]

        sync_gradients_avg(trainable_params, world)
        grad_norm = clip_bf16_grad_norm(trainable_params, 1.0)
        if not torch.isfinite(grad_norm).item():
            raise FloatingPointError(f"Non-finite grad_norm at step {step} on {a.mode}")
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step == 1 or step % 25 == 0 or step == total_steps:
            mvec = torch.stack([step_math_deep_sum, step_math_inter_sum, step_math_short_sum, step_route_sum, fw_ce_sum])
            if world > 1:
                dist.all_reduce(mvec)
            if rank == 0:
                row = {
                    "step": step,
                    "wall_sec": round(time.monotonic() - tick, 2),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()), 4),
                    "memory_gib": round(torch.cuda.max_memory_reserved() / (2**30), 2),
                    "math_deep_ce": round(float(mvec[0].item()) / global_math_tok, 5),
                    "fineweb_1024_ce": round(float(mvec[4].item()) / max(fw_tok_local * world, 1), 5),
                }
                if raw_model.is_dynamic:
                    row.update(
                        math_inter_ce=round(float(mvec[1].item()) / global_math_tok, 5),
                        math_short_ce=round(float(mvec[2].item()) / global_math_tok, 5),
                        route_loss=round(float(mvec[3].item()), 5),
                    )
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{a.mode} polish] {json.dumps(row)}", flush=True)

        if step in (100, total_steps):
            if rank == 0:
                torch.cuda.empty_cache()
                val = evaluate_subval_native(raw_model, subval_examples, fw_dev_rows, a, device)
                g_val = evaluate_gsm8k_subval_quantiles(raw_model, gsm8k_subval_examples, a, device)
                combined = {**val, **g_val}
                write_json(a.out / f"subval-step-{step}.json", combined)
                print(f"[{a.mode} polish] step {step} subval: {json.dumps(combined)}", flush=True)
                if step == total_steps:
                    save_checkpoint(a.out / "final.pt", raw_model, step, combined, design)
                torch.cuda.empty_cache()
            if world > 1:
                dist.barrier()

    if world > 1:
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=ALL_MODES, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--init-checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lr-min", type=float, default=2e-6)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-math", type=int, default=1)
    p.add_argument("--math-micro-per-step", type=int, default=16)
    p.add_argument("--batch-fineweb", type=int, default=1)
    p.add_argument("--replay-micro-per-step", type=int, default=1)
    p.add_argument("--math-weight", type=float, default=0.80)
    p.add_argument("--inter-weight", type=float, default=0.50)
    p.add_argument("--deep-weight", type=float, default=0.35)
    p.add_argument("--short-weight", type=float, default=0.15)
    p.add_argument("--route-weight", type=float, default=0.05)
    p.add_argument("--route-deep-rate", type=float, default=0.30)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--ckpt-seq-len", type=int, default=0)
    p.add_argument("--fla-conv-backward", action="store_true")
    p.add_argument("--cpu-offload-opt", action="store_true")
    p.add_argument("--calib-only", action="store_true")
    p.add_argument("--seed", type=int, default=20261204)
    return p.parse_args()


if __name__ == "__main__":
    run_worker(parse_args())

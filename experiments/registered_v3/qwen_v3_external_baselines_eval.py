"""Calibrate on subval and score the public pilot and test with the v3 grader.

Paired accuracy differences use candidate minus reference, aligned by ID.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]
FLA_RUNTIME = REPO / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
if FLA_RUNTIME.is_dir() and str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from native_reader_gpu_availability import gpu_uuids, reserve_idle
from native_reader_qwen35_pilot import write_json
from qwen_math_cot_eval import STOP_SET, paired_accuracy_comparison
from qwen_math_cot_v2 import read_jsonl
from qwen_native_skip import run_layer_range
from qwen_native_skip_sft import collate_math_with_prompt_mask
from qwen_v3_external_baselines import load_baseline_ckpt
from qwen_v3_priority1_audit import (
    _score_single_item,
    _worker_init,
    build_slice_defs,
    load_arm_raw_rows,
)
from teacher_rollouts import digest, write_jsonl



@torch.inference_mode()
def calibrate_on_subval(a: argparse.Namespace) -> None:
    """Lock all dynamic inference thresholds strictly on `math-subval-300.pt`."""
    if os.environ.get("_QWEN_EXT_CAL_ISOLATED") != "1":
        uuids = gpu_uuids(a.devices)
        chosen_uuid, lease = None, None
        deadline = time.monotonic() + 600.0
        while time.monotonic() < deadline:
            for uuid in uuids:
                res = reserve_idle((uuid,))
                if res is not None:
                    chosen_uuid, lease = res
                    break
            if lease is not None:
                break
            time.sleep(5.0)
        if lease is None:
            raise RuntimeError(f"No idle RTX 4090 became available among {a.devices} within 600s")
        try:
            prev_pp = os.environ.get("PYTHONPATH", "")
            pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=chosen_uuid,
                OMP_NUM_THREADS="1",
                PYTHONPATH=pp,
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                _QWEN_EXT_CAL_ISOLATED="1",
            )
            subprocess.run([sys.executable, "-u", *sys.argv], env=env, check=True)
        finally:
            lease.close()
        return

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model, mode, design = load_baseline_ckpt(a.model, a.ckpt, device)
    subval_path = a.sft_data / "math-subval-300.pt"
    subval_examples = torch.load(subval_path, map_location="cpu", weights_only=False)

    cal: dict = {
        "mode": mode,
        "family": model.family,
        "checkpoint": str(a.ckpt.resolve()),
        "checkpoint_sha256": digest(a.ckpt),
        "subval_path": str(subval_path.resolve()),
        "subval_sha256": digest(subval_path),
        "target_deep_rate": a.target_deep_rate,
        "short_depth": model.short_depth,
        "full_depth": model.full_depth,
        "policies": {},
    }

    if model.family == "hardtrunc":
        cal["policies"]["fixed"] = {
            "policy": "fixed",
            "expected_layers": float(model.keep_depth),
        }
    elif model.family == "randdepth":
        post_scores = []
        ent_scores = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for off in range(0, len(subval_examples), 4):
                batch_ex = subval_examples[off : off + 4]
                ids, labels, prompt_mask, _ = collate_math_with_prompt_mask(
                    batch_ex, 1024, device, pad_to_multiple=64, with_token_indices=True
                )
                decode_mask = (labels != -100) & (~prompt_mask)
                dec_idx = decode_mask.reshape(-1).nonzero(as_tuple=True)[0]
                if dec_idx.numel() == 0:
                    continue
                h_w, pos_emb, pos_ids = model.forward_writer_only(ids)
                w_dec = h_w.reshape(-1, h_w.shape[-1]).index_select(0, dec_idx)
                sc_post = model.route(w_dec).squeeze(-1).float().cpu().numpy()
                post_scores.append(sc_post)

                # Teacher-forced full-prefill shallow-Tail entropy on decode positions
                h_mid = run_layer_range(model.middle, h_w, pos_emb, pos_ids, cache=None, grad_ckpt=False)
                h_short_in = torch.where(prompt_mask.unsqueeze(-1), h_mid, h_w)
                h_short = model.norm(run_layer_range(model.tail, h_short_in, pos_emb, pos_ids, cache=None, grad_ckpt=False))
                s_dec = h_short.reshape(-1, h_short.shape[-1]).index_select(0, dec_idx)
                ent_parts = []
                for c_off in range(0, int(s_dec.size(0)), 256):
                    logits = model.logits(s_dec[c_off : c_off + 256]).float()
                    logp = F.log_softmax(logits, dim=-1)
                    ent = -(logp.exp() * logp).sum(dim=-1)
                    ent_parts.append(ent.cpu().numpy())
                ent_scores.append(np.concatenate(ent_parts))

        post_np = np.concatenate(post_scores)
        ent_np = np.concatenate(ent_scores)
        q = 1.0 - a.target_deep_rate
        tau_post = float(np.quantile(post_np, q))
        tau_ent = float(np.quantile(ent_np, q))
        span = float(model.full_depth - model.short_depth)
        r_post = float((post_np > tau_post).mean())
        r_ent = float((ent_np > tau_ent).mean())

        cal["subval_decode_tokens"] = int(len(post_np))
        cal["policies"] = {
            "full": {"policy": "full", "expected_subval_layers": float(model.full_depth)},
            "random": {
                "policy": "random",
                "deep_prob": a.target_deep_rate,
                "expected_subval_layers": round(model.short_depth + span * a.target_deep_rate, 4),
            },
            "entropy": {
                "policy": "entropy",
                "threshold": tau_ent,
                "subval_realized_deep_rate": round(r_ent, 5),
                "expected_subval_layers": round(model.short_depth + span * r_ent, 4),
            },
            "postrouter": {
                "policy": "postrouter",
                "threshold": tau_post,
                "subval_realized_deep_rate": round(r_post, 5),
                "expected_subval_layers": round(model.short_depth + span * r_post, 4),
            },
        }
    elif model.family == "layerskip":
        e0, e1, e2 = model.exits  # (15, 18, 24)
        target_layers = float(e0) + a.target_deep_rate * float(e2 - e0)  # 17.70L for 0.30
        c15_all, c18_all = [], []
        dec_lengths = []
        for ex in subval_examples:
            n_dec = max(0, int(ex["full_ids"].numel()) - int(ex["prompt_len"]) - 1)
            dec_lengths.append(n_dec)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            for off in range(0, len(subval_examples), 4):
                batch_ex = subval_examples[off : off + 4]
                ids, labels, prompt_mask, _ = collate_math_with_prompt_mask(
                    batch_ex, 1024, device, pad_to_multiple=64, with_token_indices=True
                )
                decode_mask = (labels != -100) & (~prompt_mask)
                dec_idx = decode_mask.reshape(-1).nonzero(as_tuple=True)[0]
                if dec_idx.numel() == 0:
                    continue
                outs = model.forward_multi_exit(ids, prompt_mask=prompt_mask, layer_keep_mask=None)
                for depth, bucket in ((e0, c15_all), (e1, c18_all)):
                    h_dec = outs[depth].reshape(-1, outs[depth].shape[-1]).index_select(0, dec_idx)
                    parts = []
                    for c_off in range(0, int(h_dec.size(0)), 256):
                        logits = model.logits(h_dec[c_off : c_off + 256]).float()
                        conf = F.softmax(logits, dim=-1).max(dim=-1).values
                        parts.append(conf.cpu().numpy())
                    bucket.append(np.concatenate(parts))

        c15_np = np.concatenate(c15_all)
        c18_np = np.concatenate(c18_all)
        # Exact target expected depth 17.70L: p15 = 17/30 (0.5667), p18 = 6/30 (0.2000), p24 = 7/30 (0.2333)
        p15_target = 17.0 / 30.0
        p18_cond_target = 6.0 / 13.0
        tau_15 = float(np.quantile(c15_np, 1.0 - p15_target))
        rem = c15_np < tau_15
        tau_18 = float(np.quantile(c18_np[rem], 1.0 - p18_cond_target)) if rem.any() else 1.0
        used_conf = np.where(c15_np >= tau_15, e0, np.where(c18_np >= tau_18, e1, e2))
        mean_conf_layers = float(used_conf.mean())

        # Monotonic SkipDecode cutoffs (c24_to_18 = k, c18_to_15 = 2*k) matching target_layers on sub-val lengths
        best_k, best_diff, best_mono_layers = 1, 1e9, float(e0)
        total_dec_steps = max(1, sum(dec_lengths))
        for k in range(1, 192):
            c1, c2 = k, 2 * k
            layer_sum = 0
            for L in dec_lengths:
                n24 = min(L, c1)
                n18 = max(0, min(L, c2) - c1)
                n15 = max(0, L - c2)
                layer_sum += n24 * e2 + n18 * e1 + n15 * e0
            mean_l = layer_sum / total_dec_steps
            diff = abs(mean_l - target_layers)
            if mean_l <= float(e1) + 1e-6 and diff < best_diff:
                best_diff = diff
                best_k = k
                best_mono_layers = mean_l

        cal["subval_decode_tokens"] = int(len(c15_np))
        cal["policies"] = {
            "full": {"policy": "full", "expected_subval_layers": float(e2)},
            "exit18": {"policy": "exit18", "expected_subval_layers": float(e1)},
            "monotonic": {
                "policy": "monotonic",
                "monotonic_cutoffs": [best_k, 2 * best_k],
                "expected_subval_layers": round(best_mono_layers, 4),
            },
            "confidence": {
                "policy": "confidence",
                "conf_thresholds": [tau_15, tau_18],
                "expected_subval_layers": round(mean_conf_layers, 4),
            },
        }

    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, cal)
    print(json.dumps(cal, indent=2), flush=True)


@torch.inference_mode()
def greedy_decode_single(
    model: torch.nn.Module,
    policy_cfg: dict,
    prompt_ids: list[int],
    question_id: str,
    max_new_tokens: int,
    device: torch.device,
) -> dict:
    prompt = torch.tensor([prompt_ids], dtype=torch.int64, device=device)
    cache = model.make_cache()
    p_len = len(prompt_ids)
    emitted: list[int] = []
    step_layers: list[int] = []
    policy = policy_cfg["policy"]

    # Deterministic per-question RNG for `random` policy so results are 100% reproducible across shard sizes
    q_seed = int.from_bytes(hashlib.sha256(f"3417:{question_id}".encode()).digest()[:8], "little")
    q_rng = np.random.default_rng(q_seed)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model.prefill_and_first_token(prompt, cache)
        token = logits[:, -1].argmax(-1, keepdim=True)
        tid = int(token.item())
        emitted.append(tid)
        if tid not in STOP_SET:
            for step_idx in range(1, max_new_tokens):
                global_pos = p_len - 1 + step_idx
                if model.family == "hardtrunc":
                    logits, used_l, _ = model.decode_step(token, cache, global_pos)
                elif model.family == "randdepth":
                    logits, used_l, _ = model.decode_step(
                        token,
                        cache,
                        global_pos,
                        policy=policy,
                        threshold=policy_cfg.get("threshold"),
                        rng=q_rng,
                        deep_prob=float(policy_cfg.get("deep_prob", 0.30)),
                    )
                elif model.family == "layerskip":
                    mono = tuple(policy_cfg["monotonic_cutoffs"]) if "monotonic_cutoffs" in policy_cfg else None
                    conf = tuple(policy_cfg["conf_thresholds"]) if "conf_thresholds" in policy_cfg else None
                    logits, used_l, _ = model.decode_step(
                        token,
                        cache,
                        global_pos,
                        policy=policy,
                        decode_step_idx=step_idx - 1,
                        monotonic_cutoffs=mono,
                        conf_thresholds=conf,
                    )
                else:
                    raise ValueError(model.family)
                token = logits[:, -1].argmax(-1, keepdim=True)
                tid = int(token.item())
                emitted.append(tid)
                step_layers.append(int(used_l))
                if tid in STOP_SET:
                    break

    finish_reason = "eos" if emitted[-1] in STOP_SET else "length"
    content_ids = emitted[:-1] if finish_reason == "eos" else emitted
    return {
        "content_ids": content_ids,
        "emitted_tokens": len(emitted),
        "finish_reason": finish_reason,
        "step_layers": step_layers,
    }


def run_shard_worker(a: argparse.Namespace) -> None:
    cal = json.loads(a.calibration.read_text())
    if digest(a.ckpt) != cal["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA256 differs from locked calibration.json")
    policy_cfg = cal["policies"][a.policy]

    plan = json.loads((a.registry / "plan.json").read_text())
    prompt_file = a.registry / f"{a.partition}-prompts.jsonl"
    if digest(prompt_file) != plan["sha256"][prompt_file.name]:
        raise ValueError(f"{prompt_file.name} SHA256 mismatch")
    all_prompts = read_jsonl(prompt_file)
    shard_prompts = all_prompts[a.shard_index :: a.num_shards]

    shard_dir = a.out / f"shard-{a.shard_index}-of-{a.num_shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    raw_file = shard_dir / "raw.jsonl"
    if raw_file.is_file():
        existing = read_jsonl(raw_file)
        if [r["id"] for r in existing] == [r["id"] for r in shard_prompts]:
            return

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model, _, _ = load_baseline_ckpt(a.model, a.ckpt, device)

    rows = []
    for r in shard_prompts:
        pids = tok.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        res = greedy_decode_single(model, policy_cfg, pids, r["id"], a.max_tokens, device)
        text = tok.decode(res["content_ids"], skip_special_tokens=False)
        rows.append(
            {
                "id": r["id"],
                "dataset": r["dataset"],
                "level": r.get("level"),
                "qwen_reserved_263": bool(r.get("qwen_reserved_263")),
                "completion": text,
                "emitted_tokens": res["emitted_tokens"],
                "finish_reason": res["finish_reason"],
                "step_layers": res["step_layers"],
            }
        )
    write_jsonl(raw_file, rows)


def dispatch_and_score_panel(a: argparse.Namespace) -> None:
    """Dispatch `num_shards` across available idle RTX 4090s, then run unified grading + paired v3 comparison."""
    cal = json.loads(a.calibration.read_text())
    if digest(a.ckpt) != cal["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA256 differs from locked calibration.json")
    if a.policy not in cal["policies"]:
        raise ValueError(f"Policy {a.policy} not found in {list(cal['policies'])}")

    plan = json.loads((a.registry / "plan.json").read_text())
    prompt_file = a.registry / f"{a.partition}-prompts.jsonl"
    key_file = a.registry / f"{a.partition}-key.jsonl"
    if digest(prompt_file) != plan["sha256"][prompt_file.name] or digest(key_file) != plan["sha256"][key_file.name]:
        raise ValueError("Registry prompt/key SHA256 mismatch")

    a.out.mkdir(parents=True, exist_ok=True)
    uuids = gpu_uuids(a.devices)
    pending = deque(range(a.num_shards))
    running: list[tuple[int, subprocess.Popen, object, object]] = []
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)

    while pending or running:
        still_running = []
        for s_idx, proc, lease, log_f in running:
            ret = proc.poll()
            if ret is None:
                still_running.append((s_idx, proc, lease, log_f))
            else:
                log_f.close()
                lease.close()
                if ret != 0:
                    for _, p2, l2, f2 in still_running:
                        p2.terminate()
                        f2.close()
                        l2.close()
                    raise RuntimeError(f"Shard {s_idx} failed with exit code {ret}")
        running = still_running

        if not pending:
            if running:
                time.sleep(2.0)
            continue

        launched_any = False
        for idx, uuid in zip(a.devices, uuids, strict=True):
            if not pending:
                break
            res = reserve_idle((uuid,))
            if res is None:
                continue
            _, lease = res
            s_idx = pending.popleft()
            s_dir = a.out / f"shard-{s_idx}-of-{a.num_shards}"
            s_dir.mkdir(parents=True, exist_ok=True)
            log_f = (s_dir / "worker.log").open("w", encoding="utf-8")
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=uuid,
                OMP_NUM_THREADS="1",
                PYTHONPATH=pp,
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "shard-worker",
                "--model",
                str(a.model),
                "--ckpt",
                str(a.ckpt),
                "--calibration",
                str(a.calibration),
                "--policy",
                a.policy,
                "--registry",
                str(a.registry),
                "--partition",
                a.partition,
                "--out",
                str(a.out),
                "--num-shards",
                str(a.num_shards),
                "--shard-index",
                str(s_idx),
                "--max-tokens",
                str(a.max_tokens),
            ]
            proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            running.append((s_idx, proc, lease, log_f))
            launched_any = True
        if not launched_any and running:
            time.sleep(2.0)
        elif not launched_any and pending:
            time.sleep(5.0)

    # Merge shards in canonical prompt order and score with unified post-audit grader
    prompts = read_jsonl(prompt_file)
    keys = {r["id"]: r["answer"] for r in read_jsonl(key_file)}
    by_id: dict[str, dict] = {}
    for s_idx in range(a.num_shards):
        for r in read_jsonl(a.out / f"shard-{s_idx}-of-{a.num_shards}/raw.jsonl"):
            by_id[r["id"]] = r
    if len(by_id) != len(prompts):
        raise RuntimeError(f"Expected {len(prompts)} merged rows, got {len(by_id)}")

    ordered_raw = [by_id[p["id"]] for p in prompts]
    write_jsonl(a.out / "raw.jsonl", ordered_raw)

    tasks = []
    for p, r in zip(prompts, ordered_raw, strict=True):
        q_text = p["messages"][0]["content"].rsplit("\nSolution:", 1)[0]
        tasks.append((p["id"], "unscored", r["finish_reason"], r["completion"], str(keys[p["id"]]), q_text))

    with mp.Pool(processes=min(16, os.cpu_count() or 8), initializer=_worker_init) as pool:
        scored = pool.map(_score_single_item, tasks)

    status_counts = Counter()
    total_decode_steps = 0
    total_layer_sum = 0
    layer_hist = Counter()
    audit_rows = []
    correct_flags: dict[str, bool] = {}

    for p, r, (qid, status, rule_tag, pred) in zip(prompts, ordered_raw, scored, strict=True):
        assert qid == p["id"]
        is_ok = status == "answer_verified"
        correct_flags[qid] = is_ok
        status_counts[status] += 1
        sl = r["step_layers"]
        total_decode_steps += len(sl)
        total_layer_sum += sum(sl)
        layer_hist.update(sl)
        audit_rows.append(
            {
                "id": qid,
                "dataset": p["dataset"],
                "level": p.get("level"),
                "qwen_reserved_263": bool(p.get("qwen_reserved_263")),
                "correct": is_ok,
                "status": status,
                "rule_tag": rule_tag,
                "pred": pred,
                "gold": str(keys[qid]),
                "emitted_tokens": r["emitted_tokens"],
                "finish_reason": r["finish_reason"],
                "mean_decode_layers": round(sum(sl) / len(sl), 4) if sl else float(cal["full_depth"]),
            }
        )
    write_jsonl(a.out / "audit.jsonl", audit_rows)

    slice_defs = build_slice_defs(a.partition)
    slices_summary = {}
    for s_name, pred_fn in slice_defs.items():
        sub = [row for row, p in zip(audit_rows, prompts, strict=True) if pred_fn(p)]
        if not sub:
            continue
        c = sum(1 for row in sub if row["correct"])
        slices_summary[s_name] = {
            "count": len(sub),
            "correct": c,
            "accuracy": round(c / len(sub), 4),
        }

    mean_layers = (
        total_layer_sum / total_decode_steps
        if total_decode_steps > 0
        else float(cal["policies"][a.policy].get("expected_subval_layers", cal["full_depth"]))
    )

    # Paired item-by-item comparisons against sealed v3 arms!
    paired_vs_v3 = {}
    if a.scale in ("08b", "4b"):
        if a.partition == "test":
            ref_base = REPO / f"results/qwen35-v3-registered-v2-final-test/{a.scale}"
            ref_arms = (
                ("dynamic-online", "static18", "dynamic-full", "native24")
                if a.scale == "08b"
                else ("dynamic-online", "static24", "dynamic-full", "native32")
            )
        elif a.partition == "pilot":
            if a.scale == "08b":
                ref_base = REPO / "results/qwen35-08b-v3-endgame/eval-pilot"
                ref_arms = ("cot-warmup-online-subval", "static18", "cot-warmup-full", "native24")
            else:
                ref_base = REPO / "results/qwen35-4b-v3-seam-20261204t055845z/eval-pilot"
                ref_arms = ("dynamic-online", "static24", "dynamic-full", "native32")
        else:
            ref_base, ref_arms = None, ()

        if ref_base is not None and ref_base.is_dir():
            ordered_ids = [p["id"] for p in prompts]
            if len(set(ordered_ids)) != len(ordered_ids) or set(ordered_ids) != correct_flags.keys():
                raise ValueError("Duplicate or missing candidate IDs")
            with mp.Pool(processes=min(16, os.cpu_count() or 8), initializer=_worker_init) as pool:
                for ref_arm in ref_arms:
                    arm_dir = ref_base / ref_arm
                    if not arm_dir.is_dir():
                        continue
                    ref_raw = load_arm_raw_rows(arm_dir, len(prompts))
                    ref_by_id = {r["id"]: r for r in ref_raw}
                    ref_tasks = [
                        (
                            p["id"],
                            "unscored",
                            ref_by_id[p["id"]]["finish_reason"],
                            ref_by_id[p["id"]].get("completion", ref_by_id[p["id"]].get("text", "")),
                            str(keys[p["id"]]),
                            p["messages"][0]["content"].rsplit("\nSolution:", 1)[0],
                        )
                        for p in prompts
                    ]
                    ref_scored = pool.map(_score_single_item, ref_tasks)
                    ref_flags = {qid: st == "answer_verified" for qid, st, _, _ in ref_scored}
                    if ref_flags.keys() != correct_flags.keys():
                        raise ValueError(f"Reference ID mismatch for {ref_arm}")
                    # The shared helper takes the candidate first (B minus A).
                    paired_vs_v3[f"candidate_minus_{ref_arm}"] = paired_accuracy_comparison(
                        correct_flags, ref_flags, ordered_ids, full_precision=True
                    )

    summary = {
        "scale": a.scale,
        "mode": cal["mode"],
        "family": cal["family"],
        "policy": a.policy,
        "partition": f"registered-v2/{a.partition}",
        "questions": len(prompts),
        "correct": int(status_counts["answer_verified"]),
        "accuracy": round(status_counts["answer_verified"] / len(prompts), 4),
        "decode_steps": total_decode_steps,
        "mean_decode_layers": round(mean_layers, 4),
        "layer_histogram": {str(k): int(v) for k, v in sorted(layer_hist.items())},
        "status_counts": dict(status_counts),
        "mean_emitted_tokens": round(sum(r["emitted_tokens"] for r in ordered_raw) / len(ordered_raw), 2),
        "truncation_rate": round(status_counts["truncated"] / len(prompts), 4),
        "checkpoint": cal["checkpoint"],
        "checkpoint_sha256": cal["checkpoint_sha256"],
        "calibration_policy": cal["policies"][a.policy],
        "slices": slices_summary,
        "paired_vs_v3": paired_vs_v3,
    }
    write_json(a.out / "summary.json", summary)
    print(
        f"[{a.scale} {cal['mode']}:{a.policy} {a.partition}] "
        f"acc={summary['accuracy']*100:.2f}% ({summary['correct']}/{summary['questions']}) "
        f"layers={summary['mean_decode_layers']:.3f}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate-subval")
    c.add_argument("--model", type=Path, required=True)
    c.add_argument("--ckpt", type=Path, required=True)
    c.add_argument("--sft-data", type=Path, required=True)
    c.add_argument("--target-deep-rate", type=float, default=0.30)
    c.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    c.add_argument("--out", type=Path, required=True)

    e = sub.add_parser("eval-panel")
    e.add_argument("--scale", choices=("08b", "4b"), required=True)
    e.add_argument("--model", type=Path, required=True)
    e.add_argument("--ckpt", type=Path, required=True)
    e.add_argument("--calibration", type=Path, required=True)
    e.add_argument("--policy", required=True)
    e.add_argument("--registry", type=Path, required=True)
    e.add_argument("--partition", choices=("pilot", "test"), required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--num-shards", type=int, default=32)
    e.add_argument("--max-tokens", type=int, default=384)
    e.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])

    w = sub.add_parser("shard-worker")
    w.add_argument("--model", type=Path, required=True)
    w.add_argument("--ckpt", type=Path, required=True)
    w.add_argument("--calibration", type=Path, required=True)
    w.add_argument("--policy", required=True)
    w.add_argument("--registry", type=Path, required=True)
    w.add_argument("--partition", choices=("pilot", "test"), required=True)
    w.add_argument("--out", type=Path, required=True)
    w.add_argument("--num-shards", type=int, default=32)
    w.add_argument("--shard-index", type=int, required=True)
    w.add_argument("--max-tokens", type=int, default=384)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "calibrate-subval":
        calibrate_on_subval(args)
    elif args.cmd == "eval-panel":
        dispatch_and_score_panel(args)
    else:
        run_shard_worker(args)


if __name__ == "__main__":
    main()

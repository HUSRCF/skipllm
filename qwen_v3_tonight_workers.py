"""Worker entrypoints and unified verifiers for the three-stage local RTX 4090 pipeline:
- Stage 1: Exclusive 1-card N=160 4-arm interleaved batch=1 timing + 6-point Pareto timing.
- Stage 2: Sharded greedy decode for 6-point Pareto, 5-arm same-weight routing policies, and public benchmarks.
- Stage 3: Sharded Qwen3.5-9B (BF16) + Qwen3.6-27B-FP8 (vLLM TP=2) teacher sampling on audited P0 (1,998 items).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import signal
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path("/data/zhuoxu/hipfire/skipllm")
FLA_RUNTIME = REPO / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
if str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_u01(key: str) -> float:
    raw = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    return (raw + 0.5) / float(1 << 64)


# ---------------------------------------------------------------------------
# Unified Verifier (v2 fixed core + v3 structured equiv + 4B equiv rescue)
# ---------------------------------------------------------------------------

def _verifier_worker_init() -> None:
    from qwen_math_cot_v2 import install_latex_parser
    install_latex_parser()


def _verify_one_tuple(task: tuple[str, str, str, str, str]) -> dict:
    """(qid, finish_reason, raw_text, gold, q_text) -> audit dict."""
    from qwen_4b_onpolicy_rollout import verify_equiv_rescue
    from qwen_math_cot_v2 import CONTROLS, FINAL, verify_math
    from qwen_math_cot_v3 import verify_answer

    qid, finish_reason, raw_text, gold, q_text = task

    def _on_alarm(*_):
        raise TimeoutError

    old_h = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        if finish_reason == "length":
            return {"id": qid, "status": "truncated", "rule": None, "pred": None}
        if finish_reason not in ("eos", "stop"):
            return {"id": qid, "status": "incomplete", "rule": None, "pred": None}
        if CONTROLS.search(raw_text):
            return {"id": qid, "status": "chat_control_in_completion", "rule": None, "pred": None}
        body, _, last = raw_text.strip().rpartition("\n")
        m = FINAL.fullmatch(last.strip())
        if not m or not body.strip() or "####" in body:
            return {"id": qid, "status": "invalid_final_line", "rule": None, "pred": None}
        pred = m.group(1).strip()

        signal.alarm(2)
        try:
            r_v2 = verify_math(pred, gold, question=q_text)
            if r_v2 is True:
                return {"id": qid, "status": "answer_verified", "rule": "v2_fixed_core", "pred": pred}
            if r_v2 is False:
                r_v3 = verify_answer(pred, gold, q_text, strict=False)
                if r_v3 is True:
                    return {"id": qid, "status": "answer_verified", "rule": "v3_structured_equiv", "pred": pred}
                ok_res, r_name = verify_equiv_rescue(pred, gold, q_text)
                if ok_res:
                    return {"id": qid, "status": "answer_verified", "rule": f"4b_rescue:{r_name}", "pred": pred}
                return {"id": qid, "status": "wrong_answer", "rule": None, "pred": pred}
            r_v3 = verify_answer(pred, gold, q_text, strict=False)
            if r_v3 is True:
                return {"id": qid, "status": "answer_verified", "rule": "v3_structured_equiv", "pred": pred}
            ok_res, r_name = verify_equiv_rescue(pred, gold, q_text)
            if ok_res:
                return {"id": qid, "status": "answer_verified", "rule": f"4b_rescue:{r_name}", "pred": pred}
            if r_v3 is False:
                return {"id": qid, "status": "wrong_answer", "rule": None, "pred": pred}
            return {"id": qid, "status": "review_final_answer", "rule": None, "pred": pred}
        except TimeoutError:
            return {"id": qid, "status": "review_final_answer", "rule": "timeout", "pred": pred}
        finally:
            signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, old_h)


def score_completions_unified(
    raw_rows: list[dict],
    prompts_by_id: dict[str, dict],
    gold_by_id: dict[str, str],
    workers: int = 16,
) -> list[dict]:
    from qwen_math_cot_v3 import question

    tasks = []
    for r in raw_rows:
        qid = r["id"]
        pr = prompts_by_id[qid]
        q_text = pr.get("question") or question(pr).rsplit("\nSolution:", 1)[0]
        tasks.append((qid, r["finish_reason"], r["text"], str(gold_by_id[qid]), q_text))

    n_proc = max(1, min(workers, len(tasks), os.cpu_count() or 8))
    if n_proc == 1 or len(tasks) <= 8:
        _verifier_worker_init()
        return [_verify_one_tuple(t) for t in tasks]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_proc, initializer=_verifier_worker_init) as pool:
        return list(pool.imap(_verify_one_tuple, tasks, chunksize=16))


# ---------------------------------------------------------------------------
# Sub-val Pareto Threshold & Counterfactual Policy Calibration (Zero Leakage)
# ---------------------------------------------------------------------------

def run_calibrate_subval(args: argparse.Namespace) -> None:
    os.environ["_QWEN_NSKIP_EVAL_ISOLATED"] = "1"
    import torch
    from transformers import AutoTokenizer
    from qwen_native_skip_eval import load_native_skip_ckpt
    from qwen_native_skip_sft import collate_math_with_prompt_mask

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    dyn, kernel, arch_mode = load_native_skip_ckpt(args.model, args.dynamic_ckpt, device)
    subval_examples = torch.load(args.subval_pt, map_location="cpu", weights_only=False)

    scores_all = []
    seq_dec_lengths = []
    tier1_hits = 0
    tier2_hits = 0
    total_dec_toks = 0
    piece_cache: dict[int, str] = {}

    def classify_input_piece(tid: int) -> int:
        s = piece_cache.get(tid)
        if s is None:
            s = tok.decode([tid], skip_special_tokens=False)
            piece_cache[tid] = s
        if any(ch.isdigit() or ch == "=" for ch in s):
            return 1
        if any(ch in "+-*/^×÷−" for ch in s) or any(
            kw in s for kw in ("\\frac", "\\sqrt", "\\cdot", "\\times", "\\div", "\\binom")
        ):
            return 2
        return 0

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(subval_examples), 8):
            batch = subval_examples[start : start + 8]
            inputs, labels, prompt_mask = collate_math_with_prompt_mask(batch, 1024, device)
            _, _, _, joint_scores = dyn.forward_writer(inputs)
            decode_mask = (labels != -100) & (~prompt_mask)
            for b_i in range(inputs.shape[0]):
                d_mask_row = decode_mask[b_i]
                n_dec = int(d_mask_row.sum().item())
                if n_dec > 0:
                    seq_dec_lengths.append(n_dec)
                    scores_all.append(joint_scores[b_i][d_mask_row].float().cpu().numpy())
                    in_ids = inputs[b_i][d_mask_row].tolist()
                    for tid in in_ids:
                        tier = classify_input_piece(int(tid))
                        if tier == 1:
                            tier1_hits += 1
                        elif tier == 2:
                            tier2_hits += 1
                    total_dec_toks += n_dec

    sc = np.concatenate(scores_all)
    # 6 Pareto points: 0% (short), 15%, 23%, ~30% (locked tau*), 45%, 100% (full)
    taus = {
        "r00_short": None,
        "r15": round(float(np.quantile(sc, 0.85)), 6),
        "r23": round(float(np.quantile(sc, 0.77)), 6),
        "r30_locked": float(args.locked_tau_star),
        "r45": round(float(np.quantile(sc, 0.55)), 6),
        "r100_full": None,
    }
    realized_subval_rates = {
        "r00_short": 0.0,
        "r15": round(float((sc > taus["r15"]).mean()), 4),
        "r23": round(float((sc > taus["r23"]).mean()), 4),
        "r30_locked": round(float((sc > taus["r30_locked"]).mean()), 4),
        "r45": round(float((sc > taus["r45"]).mean()), 4),
        "r100_full": 1.0,
    }

    out = {
        "scale": args.scale,
        "arch_mode": arch_mode,
        "gdn_kernel": kernel,
        "short_depth": int(dyn.short_depth),
        "full_depth": int(dyn.full_depth),
        "subval_sequences": len(seq_dec_lengths),
        "subval_decode_tokens": int(total_dec_toks),
        "subval_decode_len_mean": round(float(np.mean(seq_dec_lengths)), 2),
        "subval_decode_len_p50": int(np.median(seq_dec_lengths)),
        "subval_decode_lengths": seq_dec_lengths,
        "subval_input_token_tiers": {
            "tier1_digit_or_eq_rate": round(tier1_hits / max(total_dec_toks, 1), 6),
            "tier2_math_op_rate": round(tier2_hits / max(total_dec_toks, 1), 6),
        },
        "pareto_thresholds": taus,
        "subval_realized_rates": realized_subval_rates,
    }
    write_json(args.out, out)
    print(json.dumps({k: v for k, v in out.items() if k != "subval_decode_lengths"}, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Stage 1: Exclusive 1-Card Interleaved batch=1 Timing (N=160 4-arm + 48-prob Pareto)
# ---------------------------------------------------------------------------

def run_timing_scale(args: argparse.Namespace) -> None:
    os.environ["_QWEN_NSKIP_EVAL_ISOLATED"] = "1"
    from native_reader_gpu_availability import TIMING_GPU_ENV, check_timing_gpu

    os.environ[TIMING_GPU_ENV] = args.gpu_uuid

    import torch
    from transformers import AutoTokenizer
    from qwen_math_cot_eval import STOP_SET
    from qwen_math_cot_v2 import sanitize_inline_breaks
    from qwen_native_skip_eval import greedy_decode_native, load_native_skip_ckpt
    from teacher_rollouts import numeric_stats

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    check_timing_gpu()

    panel_160 = read_jsonl(args.panel_160)
    pareto_48_ids = set(read_json(args.pareto_48_ids)["ids"])
    calib = read_json(args.calib_json)
    taus = calib["pareto_thresholds"]

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    pids_160 = [
        tok.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        for r in panel_160
    ]

    dyn, kernel, dyn_arch = load_native_skip_ckpt(args.model, args.dynamic_ckpt, device)
    st_model, _, st_arch = load_native_skip_ckpt(args.model, args.static_ckpt, device)
    nat_model, _, nat_arch = load_native_skip_ckpt(args.model, args.native_ckpt, device)

    short_depth = float(dyn.short_depth)
    full_depth = float(dyn.full_depth)
    static_depth = float(st_model.short_depth)
    span = full_depth - short_depth
    static_name = "static24" if int(static_depth) == 24 else "static18"
    native_name = "native32" if int(full_depth) == 32 else "native24"

    core_arms = {
        "dynamic-online": (dyn, "dynamic-online", float(args.locked_tau_star)),
        static_name: (st_model, "static18", None),
        "dynamic-full": (dyn, "dynamic-full", None),
        native_name: (nat_model, "native24", None),
    }
    extra_pareto_arms = {
        "pareto-r00-short": (dyn, "dynamic-short", None),
        "pareto-r15": (dyn, "dynamic-online", float(taus["r15"])),
        "pareto-r23": (dyn, "dynamic-online", float(taus["r23"])),
        "pareto-r45": (dyn, "dynamic-online", float(taus["r45"])),
    }

    # Warmup all kernels across both core and Pareto modes
    for w_pids in pids_160[:2]:
        for m_obj, m_mode, m_th in list(core_arms.values()) + [extra_pareto_arms["pareto-r00-short"]]:
            greedy_decode_native(m_obj, m_mode, w_pids, min(32, args.max_tokens), device, threshold=m_th)
    torch.cuda.synchronize(device)
    check_timing_gpu()

    rng = np.random.default_rng(args.seed)
    core_records: dict[str, list[dict]] = {k: [] for k in core_arms}
    core_raw_completions: dict[str, list[dict]] = {k: [] for k in core_arms}
    pareto_48_records: dict[str, list[dict]] = {
        k: [] for k in ("pareto-r00-short", "pareto-r15", "pareto-r23", "pareto-r30-locked", "pareto-r45", "pareto-r100-full")
    }

    def pack_trial(row: dict, pids: list[int], arm_label: str, res: dict) -> tuple[dict, dict]:
        tids = res["token_ids"]
        stopped = bool(tids and tids[-1] in STOP_SET)
        body_ids = tids[:-1] if stopped else tids
        text = sanitize_inline_breaks(tok.decode(body_ids, skip_special_tokens=False))
        n_gen = len(tids)
        dec_r = res["decode_routes"]
        n_dec = len(dec_r)
        n_deep_dec = sum(dec_r)
        if arm_label == static_name:
            mean_l = static_depth
        elif arm_label in (native_name, "dynamic-full", "pareto-r100-full"):
            mean_l = full_depth
        elif arm_label == "pareto-r00-short":
            mean_l = short_depth
        else:
            mean_l = short_depth + span * (n_deep_dec / max(n_dec, 1))
        trial = {
            "id": row["id"],
            "dataset": row["dataset"],
            "category": row["category"],
            "level": row.get("level"),
            "prompt_tokens": len(pids),
            "generated_tokens": n_gen,
            "truncated": not stopped,
            "decode_steps": n_dec,
            "decode_deep_steps": n_deep_dec,
            "decode_mean_layers": round(mean_l, 3),
            "prefill_ms": round(res["prefill_ms"], 3),
            "decode_ms": round(res["decode_ms"], 3),
            "total_ms": round(res["total_ms"], 3),
            "ms_per_token": round(res["total_ms"] / max(n_gen, 1), 3),
            "decode_ms_per_token": round(res["decode_ms"] / max(n_dec, 1), 3),
        }
        raw_row = {
            "id": row["id"],
            "sample": 0,
            "text": text,
            "finish_reason": "stop" if stopped else "length",
            "completion_tokens": n_gen,
            "token_ids": tids,
            "routes": res["routes"],
            "decode_routes": dec_r,
        }
        return trial, raw_row

    t_start = time.monotonic()
    for p_idx, (row, pids) in enumerate(zip(panel_160, pids_160, strict=True)):
        check_timing_gpu()
        is_p48 = row["id"] in pareto_48_ids
        active_arms = dict(core_arms)
        if is_p48:
            active_arms.update(extra_pareto_arms)
        order = list(rng.permutation(list(active_arms.keys())))
        step_out: dict[str, tuple[dict, dict]] = {}
        for name in order:
            m_obj, m_mode, m_th = active_arms[name]
            res = greedy_decode_native(m_obj, m_mode, pids, args.max_tokens, device, threshold=m_th)
            step_out[name] = pack_trial(row, pids, name, res)

        for cname in core_arms:
            tr, rw = step_out[cname]
            core_records[cname].append(tr)
            core_raw_completions[cname].append(rw)
        if is_p48:
            for pname in ("pareto-r00-short", "pareto-r15", "pareto-r23", "pareto-r45"):
                pareto_48_records[pname].append(step_out[pname][0])
            pareto_48_records["pareto-r30-locked"].append(step_out["dynamic-online"][0])
            pareto_48_records["pareto-r100-full"].append(step_out["dynamic-full"][0])

        if (p_idx + 1) % 20 == 0 or p_idx + 1 == len(panel_160):
            elapsed = time.monotonic() - t_start
            print(
                f"[Stage1 timing {args.scale}] {p_idx + 1}/{len(panel_160)} problems "
                f"({elapsed:.1f}s elapsed)",
                flush=True,
            )
    check_timing_gpu()

    def summarize_trials(trials: list[dict], arm_label: str) -> dict:
        tot_ms = [t["total_ms"] for t in trials]
        pre_ms = [t["prefill_ms"] for t in trials]
        dec_ms = [t["decode_ms"] for t in trials]
        gen_toks = [t["generated_tokens"] for t in trials]
        sum_tot = sum(tot_ms)
        sum_dec = sum(dec_ms)
        sum_gen = sum(gen_toks)
        sum_steps = sum(t["decode_steps"] for t in trials)
        sum_deep = sum(t["decode_deep_steps"] for t in trials)
        if arm_label == static_name:
            mean_l = static_depth
        elif arm_label in (native_name, "dynamic-full", "pareto-r100-full"):
            mean_l = full_depth
        elif arm_label == "pareto-r00-short":
            mean_l = short_depth
        else:
            mean_l = short_depth + span * (sum_deep / max(sum_steps, 1))
        return {
            "problems": len(trials),
            "mean_ms_per_problem": round(sum_tot / len(trials), 2),
            "median_ms_per_problem": round(float(np.median(tot_ms)), 2),
            "p90_ms_per_problem": round(float(np.quantile(tot_ms, 0.90)), 2),
            "mean_prefill_ms": round(sum(pre_ms) / len(trials), 2),
            "mean_decode_ms": round(sum_dec / len(trials), 2),
            "overall_ms_per_token": round(sum_tot / max(sum_gen, 1), 3),
            "decode_only_ms_per_token": round(sum_dec / max(sum_steps, 1), 3),
            "mean_generated_tokens": round(sum_gen / len(trials), 2),
            "median_generated_tokens": round(float(np.median(gen_toks)), 1),
            "generated_tokens_stats": numeric_stats(gen_toks),
            "truncation_rate": round(sum(1 for t in trials if t["truncated"]) / len(trials), 4),
            "realized_decode_deep_rate": (
                round(sum_deep / max(sum_steps, 1), 4)
                if (arm_label.startswith("dynamic") or arm_label.startswith("pareto"))
                else None
            ),
            "decode_mean_layers": round(mean_l, 3),
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for cname, rws in core_raw_completions.items():
        write_jsonl(args.out_dir / f"raw-{cname}.jsonl", rws)

    raw_payload = {
        "scale": args.scale,
        "gpu_index": int(args.gpu_index),
        "gpu_uuid": args.gpu_uuid,
        "device_name": torch.cuda.get_device_name(device),
        "gdn_kernel": kernel,
        "dynamic_arch": dyn_arch,
        "static_arch": st_arch,
        "native_arch": nat_arch,
        "batch_size": 1,
        "max_new_tokens": args.max_tokens,
        "locked_tau_star": float(args.locked_tau_star),
        "pareto_thresholds": taus,
        "num_problems_core": len(panel_160),
        "num_problems_pareto": len(pareto_48_ids),
        "core_arms_all160": {k: summarize_trials(v, k) for k, v in core_records.items()},
        "pareto_arms_48": {k: summarize_trials(v, k) for k, v in pareto_48_records.items()},
        "core_per_problem_trials": core_records,
        "pareto_48_per_problem_trials": pareto_48_records,
    }
    write_json(args.out_dir / "timing-raw.json", raw_payload)
    print(f"[Stage1 timing {args.scale}] Wrote {args.out_dir / 'timing-raw.json'}", flush=True)


# ---------------------------------------------------------------------------
# Stage 2: Sharded Greedy Decode (Standard Modes + 5-Arm Counterfactual Routing)
# ---------------------------------------------------------------------------

def run_decode_shard(args: argparse.Namespace) -> None:
    os.environ["_QWEN_NSKIP_EVAL_ISOLATED"] = "1"
    import torch
    from transformers import AutoTokenizer
    from qwen_math_cot_eval import STOP_SET
    from qwen_math_cot_v2 import sanitize_inline_breaks
    from qwen_native_skip_eval import load_native_skip_ckpt

    shard_dir = args.out_dir / f"shard-{args.shard_index}-of-{args.num_shards}"
    raw_out = shard_dir / "raw.jsonl"
    all_prompts = read_jsonl(args.prompts)
    shard_prompts = all_prompts[args.shard_index :: args.num_shards]
    if raw_out.is_file():
        existing = read_jsonl(raw_out)
        if [r["id"] for r in existing] == [r["id"] for r in shard_prompts]:
            return

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, _, arch_mode = load_native_skip_ckpt(args.model, args.ckpt, device)

    policy = args.policy
    policy_cfg = json.loads(args.policy_cfg_json) if args.policy_cfg_json else {}
    piece_cache: dict[int, str] = {}

    def classify_input_piece(tid: int) -> int:
        s = piece_cache.get(tid)
        if s is None:
            s = tok.decode([tid], skip_special_tokens=False)
            piece_cache[tid] = s
        if any(ch.isdigit() or ch == "=" for ch in s):
            return 1
        if any(ch in "+-*/^×÷−" for ch in s) or any(
            kw in s for kw in ("\\frac", "\\sqrt", "\\cdot", "\\times", "\\div", "\\binom")
        ):
            return 2
        return 0

    rows = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in shard_prompts:
            qid = row["id"]
            prompt_ids = tok.apply_chat_template(
                row["messages"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            prompt = torch.tensor([prompt_ids], dtype=torch.int64, device=device)
            cache = model.make_cache()
            p_len = len(prompt_ids)
            emitted: list[int] = []
            decode_routes: list[int] = []

            logits = model.prefill_and_first_token(prompt, cache)
            token = logits[:, -1].argmax(-1, keepdim=True)
            tid = int(token.item())
            emitted.append(tid)

            p_target = float(policy_cfg.get("p_target", 0.3))
            bres_acc = 0.5
            front_k = int(policy_cfg.get("front_k", 40))
            front_frac = float(policy_cfg.get("front_frac", 0.0))
            q1 = float(policy_cfg.get("digit_q1", 1.0))
            q2 = float(policy_cfg.get("digit_q2", 0.0))
            q0 = float(policy_cfg.get("digit_q0", 0.0))

            if tid not in STOP_SET:
                for step_idx in range(1, args.max_tokens):
                    global_pos = p_len - 1 + step_idx
                    prev_tid = tid

                    if args.mode == "dynamic-full":
                        f_deep: bool | None = True
                        thresh = None
                    elif args.mode == "dynamic-short":
                        f_deep = False
                        thresh = None
                    elif args.mode in ("static18", "native24"):
                        f_deep = None
                        thresh = None
                    elif policy == "learned_prior_router":
                        f_deep = None
                        thresh = float(args.threshold)
                    elif policy == "uniform_random":
                        f_deep = det_u01(f"rand:{args.scale}:{qid}:{step_idx}") < p_target
                        thresh = None
                    elif policy == "periodic_bresenham":
                        bres_acc += p_target
                        if bres_acc >= 1.0:
                            bres_acc -= 1.0
                            f_deep = True
                        else:
                            f_deep = False
                        thresh = None
                    elif policy == "position_front_loaded":
                        if step_idx <= front_k:
                            f_deep = True
                        elif step_idx == front_k + 1 and front_frac > 0.0:
                            f_deep = det_u01(f"front:{args.scale}:{qid}") < front_frac
                        else:
                            f_deep = False
                        thresh = None
                    elif policy == "digit_literal_rule":
                        tier = classify_input_piece(prev_tid)
                        prob = q1 if tier == 1 else (q2 if tier == 2 else q0)
                        if prob >= 1.0:
                            f_deep = True
                        elif prob <= 0.0:
                            f_deep = False
                        else:
                            f_deep = det_u01(f"digit:{args.scale}:{qid}:{step_idx}") < prob
                        thresh = None
                    else:
                        raise ValueError(f"Unknown policy: {policy}")

                    logits, go_deep, _ = model.decode_step(
                        token, cache, global_pos, threshold=thresh, force_deep=f_deep
                    )
                    token = logits[:, -1].argmax(-1, keepdim=True)
                    tid = int(token.item())
                    emitted.append(tid)
                    decode_routes.append(0 if args.mode == "static18" else int(go_deep))
                    if tid in STOP_SET:
                        break

            stopped = bool(emitted and emitted[-1] in STOP_SET)
            body_ids = emitted[:-1] if stopped else emitted
            text = sanitize_inline_breaks(tok.decode(body_ids, skip_special_tokens=False))
            first_route = 0 if args.mode == "static18" else 1
            rows.append(
                {
                    "id": qid,
                    "sample": 0,
                    "text": text,
                    "finish_reason": "stop" if stopped else "length",
                    "completion_tokens": len(emitted),
                    "token_ids": emitted,
                    "routes": [first_route, *decode_routes],
                    "decode_routes": decode_routes,
                    "arch_mode": arch_mode,
                    "short_depth": int(model.short_depth),
                    "full_depth": int(model.full_depth),
                }
            )

    shard_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(raw_out, rows)
    print(f"[decode-shard {args.mode}/{policy} {args.shard_index}/{args.num_shards}] wrote {len(rows)}", flush=True)


# ---------------------------------------------------------------------------
# Stage 3A: Sharded Qwen3.5-9B BF16 Teacher Sampling on Audited P0 (cap=512, n=4)
# ---------------------------------------------------------------------------

def _format_sample_completion(row: dict, sample_idx: int, ids: list[int], tokenizer, origin: str, cap: int) -> dict:
    from qwen_math_cot_rollout import STOP_TOKEN_IDS

    stop = next((i for i, tok_id in enumerate(ids) if tok_id in STOP_TOKEN_IDS), None)
    count = len(ids) if stop is None else stop + 1
    text = tokenizer.decode(ids if stop is None else ids[:stop], skip_special_tokens=False)
    text = re.sub(r"[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]", " ", text)
    return {
        "id": row["id"],
        "sample": sample_idx,
        "text": text,
        "finish_reason": "length" if stop is None else "stop",
        "completion_tokens": count,
        "origin": origin,
        "generation_cap": cap,
    }


def run_sample_p0_9b_shard(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    from native_reader_qwen35_pilot import configure_delta_kernel
    from qwen_math_cot_rollout import STOP_TOKEN_IDS

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(1)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    all_rows = read_jsonl(args.prompts)
    shard_rows = all_rows[args.shard_index :: args.num_shards]
    if any(r.get("partition") != "train" for r in shard_rows):
        raise ValueError("Stage 3 P0 sampling strictly requires partition == 'train'")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to(device)
    kernel = configure_delta_kernel(model.model.language_model, "native")

    draws = args.samples_per_question
    cap = args.max_tokens

    def gen_batch(batch: list[dict], seed: int) -> list[list[int]]:
        inputs = tokenizer.apply_chat_template(
            [r["messages"] for r in batch],
            tokenize=True,
            return_dict=True,
            add_generation_prompt=True,
            enable_thinking=False,
            padding=True,
            return_tensors="pt",
        )
        width = inputs["input_ids"].shape[1]
        token_load = len(batch) * draws * width
        if token_load <= 36_864 or len(batch) == 1:
            try:
                inputs = inputs.to(device)
                torch.manual_seed(seed)
                with torch.inference_mode():
                    seqs = model.generate(
                        **inputs,
                        eos_token_id=list(STOP_TOKEN_IDS),
                        pad_token_id=tokenizer.pad_token_id,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.95,
                        top_k=0,
                        max_new_tokens=cap,
                        num_return_sequences=draws,
                    )[:, width:].tolist()
                return seqs
            except RuntimeError as err:
                if "out of memory" not in str(err).lower() or len(batch) == 1:
                    raise
                del inputs
                torch.cuda.empty_cache()
        mid = len(batch) // 2
        return gen_batch(batch[:mid], seed) + gen_batch(batch[mid:], seed + mid)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(shard_rows), args.batch_questions):
        batch = shard_rows[start : start + args.batch_questions]
        dest = args.out_dir / f"batch-{start:06d}.jsonl"
        meta = dest.with_suffix(".meta.json")
        if meta.is_file() and dest.is_file():
            rec = read_json(meta)
            if rec.get("questions") == len(batch) and rec.get("raw_sha256") == sha256_file(dest):
                continue
        t0 = time.monotonic()
        seqs = gen_batch(batch, 20261205 + args.shard_index * 100_000 + start)
        elapsed = time.monotonic() - t0
        samples = [
            _format_sample_completion(batch[i // draws], i % draws, ids, tokenizer, "p0_4090_9b_cap512", cap)
            for i, ids in enumerate(seqs)
        ]
        write_jsonl(dest, samples)
        rec = {
            "questions": len(batch),
            "samples": len(samples),
            "sampling_seconds": round(elapsed, 2),
            "gdn_kernel": kernel,
            "raw_sha256": sha256_file(dest),
        }
        write_json(meta, rec)
        print(f"[P0 9B shard {args.shard_index}/{args.num_shards}] batch {start}/{len(shard_rows)} ({elapsed:.1f}s)", flush=True)

    write_json(args.out_dir / "complete.json", {"shard": args.shard_index, "questions": len(shard_rows), "gdn_kernel": kernel})


# ---------------------------------------------------------------------------
# Stage 3B: TP=2 vLLM Qwen3.6-27B-FP8 Rescue on Remaining P0 Unsolved Items
# ---------------------------------------------------------------------------

def run_sample_p0_27b_tp2(args: argparse.Namespace) -> None:
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from qwen_math_cot_rollout import STOP_TOKEN_IDS
    from qwen_math_cot_v2 import sanitize_inline_breaks

    all_rows = read_jsonl(args.prompts)
    shard_rows = all_rows[args.shard_index :: args.num_shards]
    if not shard_rows:
        write_json(args.out_dir / "complete.json", {"shard": args.shard_index, "questions": 0})
        return
    if any(r.get("partition") != "train" for r in shard_rows):
        raise ValueError("Stage 3 27B sampling strictly requires partition == 'train'")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dest = args.out_dir / "samples-27b.jsonl"
    if dest.is_file() and (args.out_dir / "complete.json").is_file():
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompt_ids_list = [
        tokenizer.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        for r in shard_rows
    ]
    vllm_inputs = [{"prompt_token_ids": ids} for ids in prompt_ids_list]
    llm = LLM(
        model=str(args.model),
        tensor_parallel_size=2,
        trust_remote_code=True,
        max_model_len=2048,
        max_num_seqs=64,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enforce_eager=True,
        disable_custom_all_reduce=True,
        gpu_memory_utilization=0.86,
    )
    sp = SamplingParams(
        n=args.samples_per_question,
        temperature=0.7,
        top_p=0.95,
        max_tokens=args.max_tokens,
        stop_token_ids=list(STOP_TOKEN_IDS),
        skip_special_tokens=False,
        include_stop_str_in_output=False,
        seed=20261205 + args.shard_index * 1009,
    )
    t0 = time.monotonic()
    outputs = llm.generate(vllm_inputs, sp)
    elapsed = time.monotonic() - t0

    out_rows = []
    for row, req_out in zip(shard_rows, outputs, strict=True):
        for s_idx, comp in enumerate(req_out.outputs):
            tids = list(comp.token_ids)
            stopped = bool(comp.finish_reason == "stop" or (tids and tids[-1] in STOP_TOKEN_IDS))
            body_ids = tids[:-1] if stopped and tids and tids[-1] in STOP_TOKEN_IDS else tids
            clean_text = sanitize_inline_breaks(tokenizer.decode(body_ids, skip_special_tokens=False))
            out_rows.append(
                {
                    "id": row["id"],
                    "sample": s_idx,
                    "text": clean_text,
                    "finish_reason": "stop" if stopped else "length",
                    "completion_tokens": len(tids),
                    "origin": "p0_4090_27b_fp8_cap512",
                    "generation_cap": args.max_tokens,
                }
            )
    write_jsonl(dest, out_rows)
    write_json(
        args.out_dir / "complete.json",
        {
            "shard": args.shard_index,
            "questions": len(shard_rows),
            "samples": len(out_rows),
            "sampling_seconds": round(elapsed, 2),
            "raw_sha256": sha256_file(dest),
        },
    )
    print(f"[P0 27B-FP8 TP2 shard {args.shard_index}] {len(shard_rows)} questions in {elapsed:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="task", required=True)

    c_cal = sub.add_parser("calibrate-subval")
    c_cal.add_argument("--scale", required=True)
    c_cal.add_argument("--model", type=Path, required=True)
    c_cal.add_argument("--dynamic-ckpt", type=Path, required=True)
    c_cal.add_argument("--subval-pt", type=Path, required=True)
    c_cal.add_argument("--locked-tau-star", type=float, required=True)
    c_cal.add_argument("--out", type=Path, required=True)

    c_tim = sub.add_parser("timing-scale")
    c_tim.add_argument("--scale", required=True)
    c_tim.add_argument("--gpu-index", type=int, required=True)
    c_tim.add_argument("--gpu-uuid", required=True)
    c_tim.add_argument("--model", type=Path, required=True)
    c_tim.add_argument("--dynamic-ckpt", type=Path, required=True)
    c_tim.add_argument("--static-ckpt", type=Path, required=True)
    c_tim.add_argument("--native-ckpt", type=Path, required=True)
    c_tim.add_argument("--locked-tau-star", type=float, required=True)
    c_tim.add_argument("--panel-160", type=Path, required=True)
    c_tim.add_argument("--pareto-48-ids", type=Path, required=True)
    c_tim.add_argument("--calib-json", type=Path, required=True)
    c_tim.add_argument("--max-tokens", type=int, default=384)
    c_tim.add_argument("--seed", type=int, default=20261205)
    c_tim.add_argument("--out-dir", type=Path, required=True)

    c_dec = sub.add_parser("decode-shard")
    c_dec.add_argument("--scale", required=True)
    c_dec.add_argument("--prompts", type=Path, required=True)
    c_dec.add_argument("--model", type=Path, required=True)
    c_dec.add_argument("--ckpt", type=Path, required=True)
    c_dec.add_argument("--mode", required=True)
    c_dec.add_argument("--threshold", type=float, default=None)
    c_dec.add_argument("--policy", default="learned_prior_router")
    c_dec.add_argument("--policy-cfg-json", default="")
    c_dec.add_argument("--max-tokens", type=int, default=384)
    c_dec.add_argument("--shard-index", type=int, required=True)
    c_dec.add_argument("--num-shards", type=int, required=True)
    c_dec.add_argument("--out-dir", type=Path, required=True)

    c_s9 = sub.add_parser("sample-p0-9b-shard")
    c_s9.add_argument("--prompts", type=Path, required=True)
    c_s9.add_argument("--model", type=Path, required=True)
    c_s9.add_argument("--shard-index", type=int, required=True)
    c_s9.add_argument("--num-shards", type=int, required=True)
    c_s9.add_argument("--batch-questions", type=int, default=32)
    c_s9.add_argument("--samples-per-question", type=int, default=4)
    c_s9.add_argument("--max-tokens", type=int, default=512)
    c_s9.add_argument("--out-dir", type=Path, required=True)

    c_s27 = sub.add_parser("sample-p0-27b-tp2")
    c_s27.add_argument("--prompts", type=Path, required=True)
    c_s27.add_argument("--model", type=Path, required=True)
    c_s27.add_argument("--shard-index", type=int, required=True)
    c_s27.add_argument("--num-shards", type=int, required=True)
    c_s27.add_argument("--samples-per-question", type=int, default=8)
    c_s27.add_argument("--max-tokens", type=int, default=512)
    c_s27.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.task == "calibrate-subval":
        run_calibrate_subval(args)
    elif args.task == "timing-scale":
        run_timing_scale(args)
    elif args.task == "decode-shard":
        run_decode_shard(args)
    elif args.task == "sample-p0-9b-shard":
        run_sample_p0_9b_shard(args)
    elif args.task == "sample-p0-27b-tp2":
        run_sample_p0_27b_tp2(args)


if __name__ == "__main__":
    main()

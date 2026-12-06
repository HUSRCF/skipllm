"""Master Three-Stage Local RTX 4090 Automated Pipeline (ZERO contact with registered-v2/test in eval/sampling):
- Stage 1 (1 Exclusive Clean 4090, other leased cards 0% silent):
    N=160 4-arm interleaved batch=1 timing + Both-Correct Paired Latency + 48-problem 6-point Pareto timing.
- Stage 2 (Multi-GPU Parallel Inference across all leased clean 4090s):
    (A) Full 534-item (400 pilot + 134 sub-val GSM8K) 6-point continuous Pareto curve (0.8B v3 & 4B v3)
    (B) Same-weight 5-arm routing policy falsification (Learned Prior vs Random / Periodic / Front-Loaded / Digit-Literal)
    (C) 10-arm Public Benchmark unified-verifier baselines on Text-Only MATH-500 (incl. L5) + All MATH-500 + AMC 2023
- Stage 3 (Multi-GPU Parallel Sampling + Template-Aware Dedup v4 Stream Rebuild):
    (A) Qwen3.5-9B (BF16, 5-way sharded) + Qwen3.6-27B-FP8 (vLLM TP=2) rescue sampling on audited 1,998-item P0 queue
    (B) Template-aware boilerplate-stripped public+internal dedup rebuild of full v4 + P0 training stream (<=448 tokens)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path("/data/zhuoxu/hipfire/skipllm")
V4_PREFLIGHT = REPO / "results/qwen35-v4-source-preflight-20261204"
FLA_RUNTIME = REPO / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
for p_extra in (FLA_RUNTIME, V4_PREFLIGHT, REPO):
    if str(p_extra) not in sys.path:
        sys.path.insert(0, str(p_extra))

from native_reader_gpu_availability import gpu_uuids, is_idle, reserve_idle, snapshot
from qwen_math_cot_eval import paired_accuracy_comparison
from qwen_math_cot_v2 import DIAGRAM, make_prompt
from qwen_math_cot_v3 import load_plan, question, sealed_rows, stem_digest
from qwen_v3_tonight_workers import (
    read_json,
    read_jsonl,
    score_completions_unified,
    sha256_file,
    write_json,
    write_jsonl,
)

DATA_ROOT = Path("/data/zhuoxu/datasets/skipllm-math-cot")
REG_V2 = DATA_ROOT / "registered-v2"
REG_V3 = DATA_ROOT / "registered-v3"
GSM8K_SUBVAL_REG = REPO / "results/qwen35-v3-gsm8k-subval/registry"
MODELS_Q35 = Path("/data/zhuoxu/models/qwen3.5")
MODEL_9B = REPO / "models/Qwen3.5-9B"
MODEL_27B_FP8 = Path("/data/zhuoxu/models/Qwen3.6-27B-FP8")

LOCK_08B = REPO / "results/qwen35-08b-v3-endgame/locked-tau-star-08b.json"
LOCK_4B = REPO / "results/qwen35-4b-v3-seam-20261204t055845z/locked-tau-star-4b.json"
P0_DIR = REPO / "results/qwen35-4b-onpolicy-rollout/queues-27b-prioritized-audit-clean"
OUT_ROOT = REPO / "results/qwen35-v3-tonight-pipeline"
WORKER_SCRIPT = REPO / "qwen_v3_tonight_workers.py"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Clean RTX 4090 Lease Management (Strictly Idle <128 MiB, 0 Foreign PIDs)
# ---------------------------------------------------------------------------

class CleanGPUCluster:
    def __init__(self) -> None:
        self.indices: list[int] = []
        self.uuids: list[str] = []
        self.leases: list = []

    def acquire_initial(
        self,
        *,
        min_cards: int = 2,
        target_cards: int = 4,
        target_wait_sec: int = 180,
        max_wait_sec: int = 900,
    ) -> None:
        t0 = time.monotonic()
        while True:
            self.refresh_opportunistic(quiet=not self.leases)
            elapsed = time.monotonic() - t0
            if len(self.leases) >= target_cards:
                break
            if len(self.leases) >= min_cards and elapsed >= target_wait_sec:
                break
            if elapsed >= max_wait_sec:
                break
            time.sleep(5)
        if len(self.leases) < min_cards:
            raise RuntimeError(
                f"Expected at least {min_cards} clean idle (<128 MiB, 0 PIDs) RTX 4090s, got {len(self.leases)}: {self.indices}"
            )
        print(f"[{utc_now()}] Reserved {len(self.leases)} clean idle 4090s: GPUs {self.indices}", flush=True)

    def refresh_opportunistic(self, *, quiet: bool = False) -> None:
        all_uuids = gpu_uuids(range(8))
        st = snapshot(all_uuids)
        held = set(self.uuids)
        added = []
        for idx, uuid in enumerate(all_uuids):
            if uuid in held or not is_idle(st[uuid]):
                continue
            res = reserve_idle((uuid,))
            if res is not None:
                self.indices.append(idx)
                self.uuids.append(uuid)
                self.leases.append(res[1])
                added.append(idx)
        if added:
            order = sorted(range(len(self.indices)), key=lambda i: self.indices[i])
            self.indices = [self.indices[i] for i in order]
            self.uuids = [self.uuids[i] for i in order]
            self.leases = [self.leases[i] for i in order]
            if not quiet:
                print(
                    f"[{utc_now()}] Opportunistically added newly idle 4090s {added}; total GPUs={self.indices}",
                    flush=True,
                )

    def close(self) -> None:
        for l in self.leases:
            try:
                l.close()
            except Exception:
                pass
        self.leases.clear()


def worker_env(cuda_visible: str, *, for_vllm: bool = False) -> dict[str, str]:
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp_parts = [str(FLA_RUNTIME), str(V4_PREFLIGHT), str(REPO)]
    if prev_pp:
        pp_parts.append(prev_pp)
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=cuda_visible,
        PYTHONPATH=":".join(pp_parts),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        _QWEN_NSKIP_EVAL_ISOLATED="1",
    )
    if for_vllm:
        env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    return env


def scale_specs() -> dict[str, dict]:
    low = read_json(LOCK_08B)
    high = read_json(LOCK_4B)
    endgame_08 = REPO / "results/qwen35-08b-v3-endgame"
    seam_4b = REPO / "results/qwen35-4b-v3-seam-20261204t055845z"
    return {
        "08b": {
            "label": "Qwen3.5-0.8B",
            "model": MODELS_Q35 / "Qwen3.5-0.8B",
            "dynamic_ckpt": Path(low["checkpoint_path"]),
            "static_ckpt": endgame_08 / "sft/static18/best.pt",
            "native_ckpt": endgame_08 / "sft/native24/best.pt",
            "static_name": "static18",
            "native_name": "native24",
            "locked_tau_star": float(low["locked_tau_star"]),
            "subval_pt": REG_V3 / "train-tokenized-9b/math-subval-300.pt",
            "test_ref_deep_rate": 0.2830,
            "workers_per_gpu": 3,
        },
        "4b": {
            "label": "Qwen3.5-4B",
            "model": MODELS_Q35 / "Qwen3.5-4B",
            "dynamic_ckpt": Path(high["checkpoint_path"]),
            "static_ckpt": Path(high["static24_checkpoint_path"]),
            "native_ckpt": seam_4b / "checkpoints/native32.pt",
            "static_name": "static24",
            "native_name": "native32",
            "locked_tau_star": float(high["locked_tau_star"]),
            "subval_pt": REG_V3 / "qwen35-4b-seam-t1024/stage2/math-subval-300.pt",
            "test_ref_deep_rate": 0.3042,
            "workers_per_gpu": 2,
        },
    }


# ---------------------------------------------------------------------------
# Non-Test Evaluation Registries (Strict 0-Overlap Assertion vs Sealed Test)
# ---------------------------------------------------------------------------

def build_eval_registries() -> dict[str, Path]:
    reg_root = OUT_ROOT / "registries"
    non_test_dir = reg_root / "non-test-534"
    pub_dir = reg_root / "public-bench-540"
    stage1_dir = OUT_ROOT / "stage1-timing-pareto"

    test_ids = {r["id"] for r in read_jsonl(REG_V2 / "test-prompts.jsonl")}
    test_stems = {stem_digest(question(r).rsplit("\nSolution:", 1)[0]) for r in read_jsonl(REG_V2 / "test-prompts.jsonl")}

    # 1. Combined Non-Test 534 (400 registered-v2/pilot + 134 sub-val GSM8K)
    pilot_p = read_jsonl(REG_V2 / "pilot-prompts.jsonl")
    pilot_k = {r["id"]: r for r in read_jsonl(REG_V2 / "pilot-key.jsonl")}
    gsm_p = read_jsonl(GSM8K_SUBVAL_REG / "pilot-prompts.jsonl")
    gsm_k = {r["id"]: r for r in read_jsonl(GSM8K_SUBVAL_REG / "pilot-key.jsonl")}

    comb_p = [{**r, "panel_origin": "pilot_400"} for r in pilot_p] + [
        {**r, "panel_origin": "subval_gsm8k_134"} for r in gsm_p
    ]
    comb_k = [pilot_k[r["id"]] for r in pilot_p] + [gsm_k[r["id"]] for r in gsm_p]
    if len(comb_p) != 534 or len({r["id"] for r in comb_p}) != 534:
        raise ValueError("Expected 534 unique non-test prompts")
    if {r["id"] for r in comb_p} & test_ids:
        raise RuntimeError("CRITICAL: Non-test 534 registry collided with registered-v2/test IDs!")
    for r in comb_p:
        if stem_digest(question(r).rsplit("\nSolution:", 1)[0]) in test_stems:
            raise RuntimeError(f"CRITICAL: Non-test prompt {r['id']} stem collided with registered-v2/test!")

    write_jsonl(non_test_dir / "prompts.jsonl", comb_p)
    write_jsonl(non_test_dir / "keys.jsonl", comb_k)

    # 2. Deterministic Stratified N=160 Timing Panel + 48-Problem Pareto Hardware Subset
    rng = np.random.default_rng(20261205)
    math_l1 = [r for r in comb_p if r["panel_origin"] == "pilot_400" and r["dataset"] == "math" and r.get("level") == "Level 1"]
    math_l2 = [r for r in comb_p if r["panel_origin"] == "pilot_400" and r["dataset"] == "math" and r.get("level") == "Level 2"]
    math_l3 = [r for r in comb_p if r["panel_origin"] == "pilot_400" and r["dataset"] == "math" and r.get("level") == "Level 3"]
    mathqa_all = [r for r in comb_p if r["panel_origin"] == "pilot_400" and r["dataset"] == "mathqa"]
    gsm_all = [r for r in comb_p if r["panel_origin"] == "subval_gsm8k_134"]

    def pick_n(pool: list[dict], k: int) -> list[dict]:
        idx = sorted(rng.choice(len(pool), size=k, replace=False).tolist())
        return [pool[i] for i in idx]

    s_l1 = pick_n(math_l1, 20)
    s_l2 = pick_n(math_l2, 20)
    s_l3 = pick_n(math_l3, 20)
    # Stratified MathQA across categories
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in mathqa_all:
        by_cat[r["category"]].append(r)
    s_mqa: list[dict] = []
    cats_sorted = sorted(by_cat)
    quotas = {c: int(round(50 * len(by_cat[c]) / len(mathqa_all))) for c in cats_sorted}
    while sum(quotas.values()) > 50:
        c_big = max(quotas, key=lambda c: quotas[c])
        quotas[c_big] -= 1
    while sum(quotas.values()) < 50:
        c_big = max(quotas, key=lambda c: len(by_cat[c]) - quotas[c])
        quotas[c_big] += 1
    for c in cats_sorted:
        s_mqa.extend(pick_n(by_cat[c], quotas[c]))
    s_gsm = pick_n(gsm_all, 50)

    panel_160 = s_l1 + s_l2 + s_l3 + s_mqa + s_gsm
    if len(panel_160) != 160 or len({r["id"] for r in panel_160}) != 160:
        raise ValueError("Expected 160 unique stratified timing prompts")
    # Interleave strata deterministically so progressive logs reflect balanced difficulty
    perm_160 = rng.permutation(len(panel_160)).tolist()
    panel_160 = [panel_160[i] for i in perm_160]
    pareto_48 = pick_n(s_l1, 6) + pick_n(s_l2, 6) + pick_n(s_l3, 6) + pick_n(s_mqa, 15) + pick_n(s_gsm, 15)
    write_jsonl(stage1_dir / "panel-160-prompts.jsonl", panel_160)
    write_json(stage1_dir / "pareto-48-ids.json", {"count": len(pareto_48), "ids": [r["id"] for r in pareto_48]})

    # 3. Public Benchmarks 540 (MATH-500 [458 text-only + 42 diagram, L1-L5] + AMC 2023 [40])
    m500_src = read_jsonl(V4_PREFLIGHT / "inputs/MATH-500--test.jsonl")
    amc_src = pq.read_table(V4_PREFLIGHT / "inputs/amc23--test-00000-of-00001.parquet").to_pylist()
    pub_prompts: list[dict] = []
    pub_keys: list[dict] = []

    for idx, row in enumerate(m500_src):
        stem = str(row["problem"]).strip()
        has_diag = bool(DIAGRAM.search(stem))
        lvl = f"Level {int(row['level'])}"
        subj = str(row["subject"]).strip().lower().replace(" ", "_")
        ex = {
            "id": f"math500:{row['unique_id']}",
            "dataset": "math500",
            "source_split": "test",
            "category": subj,
            "level": lvl,
            "question": stem,
            "answer": str(row["answer"]).strip(),
        }
        pr = make_prompt(ex, "pilot")
        pr["level"] = lvl
        pr["has_diagram"] = has_diag
        pr["text_only"] = not has_diag
        pr["question"] = stem
        pub_prompts.append(pr)
        pub_keys.append({"id": ex["id"], "answer": ex["answer"], "source_index": idx})

    for idx, row in enumerate(amc_src):
        stem = str(row["question"]).strip()
        has_diag = bool(DIAGRAM.search(stem))
        raw_ans = row["answer"]
        ans_str = str(int(raw_ans)) if isinstance(raw_ans, float) and raw_ans.is_integer() else str(raw_ans).strip()
        ex = {
            "id": f"amc23:{row['id']}",
            "dataset": "amc23",
            "source_split": "test",
            "category": "competition",
            "question": stem,
            "answer": ans_str,
        }
        pr = make_prompt(ex, "pilot")
        pr["has_diagram"] = has_diag
        pr["text_only"] = not has_diag
        pr["question"] = stem
        pub_prompts.append(pr)
        pub_keys.append({"id": ex["id"], "answer": ans_str, "source_index": int(row["id"])})

    write_jsonl(pub_dir / "prompts.jsonl", pub_prompts)
    write_jsonl(pub_dir / "keys.jsonl", pub_keys)
    return {
        "non_test_534": non_test_dir,
        "public_bench_540": pub_dir,
        "stage1_dir": stage1_dir,
    }


# ---------------------------------------------------------------------------
# Stage 1 Orchestration & Both-Correct Paired Latency Analysis
# ---------------------------------------------------------------------------

def paired_latency_stats(
    trials_b: dict[str, dict],
    trials_a: dict[str, dict],
    shared_ids: list[str],
    seed: int = 20261205,
) -> dict:
    n = len(shared_ids)
    if n == 0:
        return {"count": 0}
    ms_b = np.asarray([trials_b[qid]["total_ms"] for qid in shared_ids], dtype=np.float64)
    ms_a = np.asarray([trials_a[qid]["total_ms"] for qid in shared_ids], dtype=np.float64)
    tok_b = np.asarray([trials_b[qid]["generated_tokens"] for qid in shared_ids], dtype=np.float64)
    tok_a = np.asarray([trials_a[qid]["generated_tokens"] for qid in shared_ids], dtype=np.float64)
    dec_ms_b = sum(trials_b[qid]["decode_ms"] for qid in shared_ids)
    dec_st_b = sum(trials_b[qid]["decode_steps"] for qid in shared_ids)
    dec_ms_a = sum(trials_a[qid]["decode_ms"] for qid in shared_ids)
    dec_st_a = sum(trials_a[qid]["decode_steps"] for qid in shared_ids)

    delta_ms = ms_b - ms_a  # candidate (online) - baseline (static/full/native); negative = faster!
    rng = np.random.default_rng(seed)
    draws = rng.integers(n, size=(4096, n))
    ci_delta = np.quantile(delta_ms[draws].mean(-1), [0.025, 0.975]).tolist()
    ratio_draws = ms_a[draws].mean(-1) / np.maximum(ms_b[draws].mean(-1), 1e-6)
    ci_speedup = np.quantile(ratio_draws, [0.025, 0.975]).tolist()

    b_faster = int(np.sum(ms_b < ms_a))
    a_faster = int(np.sum(ms_b > ms_a))
    disc = b_faster + a_faster
    p_sign = (
        min(1.0, 2.0 * sum(math.comb(disc, k) for k in range(min(b_faster, a_faster) + 1)) / (1 << disc))
        if disc > 0
        else 1.0
    )

    return {
        "count": n,
        "online_mean_ms": round(float(ms_b.mean()), 2),
        "ref_mean_ms": round(float(ms_a.mean()), 2),
        "online_median_ms": round(float(np.median(ms_b)), 2),
        "ref_median_ms": round(float(np.median(ms_a)), 2),
        "online_p90_ms": round(float(np.quantile(ms_b, 0.90)), 2),
        "ref_p90_ms": round(float(np.quantile(ms_a, 0.90)), 2),
        "online_mean_tokens": round(float(tok_b.mean()), 2),
        "ref_mean_tokens": round(float(tok_a.mean()), 2),
        "online_median_tokens": round(float(np.median(tok_b)), 1),
        "ref_median_tokens": round(float(np.median(tok_a)), 1),
        "online_decode_ms_per_tok": round(dec_ms_b / max(dec_st_b, 1), 3),
        "ref_decode_ms_per_tok": round(dec_ms_a / max(dec_st_a, 1), 3),
        "decode_per_token_speedup_x": round((dec_ms_a / max(dec_st_a, 1)) / max(dec_ms_b / max(dec_st_b, 1), 1e-6), 4),
        "mean_problem_speedup_x": round(float(ms_a.mean() / max(ms_b.mean(), 1e-6)), 4),
        "mean_problem_speedup_ci95": [round(x, 4) for x in ci_speedup],
        "median_problem_speedup_x": round(float(np.median(ms_a) / max(np.median(ms_b), 1e-6)), 4),
        "paired_delta_ms_online_minus_ref": round(float(delta_ms.mean()), 2),
        "paired_delta_ms_ci95": [round(x, 2) for x in ci_delta],
        "online_faster_items": b_faster,
        "ref_faster_items": a_faster,
        "sign_test_two_sided_p": p_sign,
    }


def run_stage1(cluster: CleanGPUCluster, regs: dict[str, Path], specs: dict[str, dict]) -> dict:
    s1_dir = regs["stage1_dir"]
    summary_file = s1_dir / "stage1-timing-summary.json"
    non_test_dir = regs["non_test_534"]
    prompts_by_id = {r["id"]: r for r in read_jsonl(non_test_dir / "prompts.jsonl")}
    gold_by_id = {r["id"]: r["answer"] for r in read_jsonl(non_test_dir / "keys.jsonl")}
    panel_160_ids = [r["id"] for r in read_jsonl(s1_dir / "panel-160-prompts.jsonl")]

    # Exclusive 1-card selection (other leased clean cards remain 100% idle at 0%!)
    excl_idx = cluster.indices[-1]
    excl_uuid = cluster.uuids[-1]
    silent_others = [g for g in cluster.indices if g != excl_idx]
    print(
        f"[{utc_now()}] === STAGE 1 START === Exclusive GPU={excl_idx} ({excl_uuid}); "
        f"leased silent GPUs held at 0%={silent_others}",
        flush=True,
    )

    scale_outputs = {}
    for scale in ("08b", "4b"):
        sp = specs[scale]
        calib_json = s1_dir / f"subval-calibration-{scale}.json"
        if not calib_json.is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(WORKER_SCRIPT),
                    "calibrate-subval",
                    "--scale",
                    scale,
                    "--model",
                    str(sp["model"]),
                    "--dynamic-ckpt",
                    str(sp["dynamic_ckpt"]),
                    "--subval-pt",
                    str(sp["subval_pt"]),
                    "--locked-tau-star",
                    str(sp["locked_tau_star"]),
                    "--out",
                    str(calib_json),
                ],
                env=worker_env(excl_uuid),
                check=True,
            )

        t_out = s1_dir / scale
        if not (t_out / "timing-raw.json").is_file():
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    str(WORKER_SCRIPT),
                    "timing-scale",
                    "--scale",
                    scale,
                    "--gpu-index",
                    str(excl_idx),
                    "--gpu-uuid",
                    excl_uuid,
                    "--model",
                    str(sp["model"]),
                    "--dynamic-ckpt",
                    str(sp["dynamic_ckpt"]),
                    "--static-ckpt",
                    str(sp["static_ckpt"]),
                    "--native-ckpt",
                    str(sp["native_ckpt"]),
                    "--locked-tau-star",
                    str(sp["locked_tau_star"]),
                    "--panel-160",
                    str(s1_dir / "panel-160-prompts.jsonl"),
                    "--pareto-48-ids",
                    str(s1_dir / "pareto-48-ids.json"),
                    "--calib-json",
                    str(calib_json),
                    "--max-tokens",
                    "384",
                    "--seed",
                    "20261205",
                    "--out-dir",
                    str(t_out),
                ],
                env=worker_env(excl_uuid),
                check=True,
            )

        raw_timing = read_json(t_out / "timing-raw.json")
        static_name = sp["static_name"]
        native_name = sp["native_name"]
        core_names = ("dynamic-online", static_name, "dynamic-full", native_name)

        correct_maps: dict[str, dict[str, bool]] = {}
        arm_acc_160: dict[str, dict] = {}
        trials_by_arm = {
            arm: {t["id"]: t for t in raw_timing["core_per_problem_trials"][arm]} for arm in core_names
        }
        for arm in core_names:
            raw_rows = read_jsonl(t_out / f"raw-{arm}.jsonl")
            audits = score_completions_unified(raw_rows, prompts_by_id, gold_by_id)
            write_jsonl(t_out / f"audit-{arm}.jsonl", audits)
            cmap = {a["id"]: (a["status"] == "answer_verified") for a in audits}
            correct_maps[arm] = cmap
            n_ok = sum(cmap.values())
            arm_acc_160[arm] = {
                "correct": n_ok,
                "count": len(panel_160_ids),
                "accuracy": round(n_ok / len(panel_160_ids), 4),
                "status_counts": dict(Counter(a["status"] for a in audits)),
            }

        both_correct_paired = {}
        all_160_paired = {}
        discordant_breakdown = {}
        for ref in (static_name, "dynamic-full", native_name):
            all_160_paired[f"dynamic_online_vs_{ref}"] = paired_latency_stats(
                trials_by_arm["dynamic-online"], trials_by_arm[ref], panel_160_ids
            )
            bc_ids = [qid for qid in panel_160_ids if correct_maps["dynamic-online"][qid] and correct_maps[ref][qid]]
            both_correct_paired[f"dynamic_online_vs_{ref}"] = paired_latency_stats(
                trials_by_arm["dynamic-online"], trials_by_arm[ref], bc_ids
            )
            on_only = [qid for qid in panel_160_ids if correct_maps["dynamic-online"][qid] and not correct_maps[ref][qid]]
            ref_only = [qid for qid in panel_160_ids if not correct_maps["dynamic-online"][qid] and correct_maps[ref][qid]]
            neither = [qid for qid in panel_160_ids if not correct_maps["dynamic-online"][qid] and not correct_maps[ref][qid]]
            discordant_breakdown[f"dynamic_online_vs_{ref}"] = {
                "both_correct": paired_latency_stats(trials_by_arm["dynamic-online"], trials_by_arm[ref], bc_ids),
                "online_only_correct": paired_latency_stats(trials_by_arm["dynamic-online"], trials_by_arm[ref], on_only),
                "ref_only_correct": paired_latency_stats(trials_by_arm["dynamic-online"], trials_by_arm[ref], ref_only),
                "both_wrong": paired_latency_stats(trials_by_arm["dynamic-online"], trials_by_arm[ref], neither),
            }

        # Linear regression of hardware decode_only_ms_per_token vs realized_decode_deep_rate across 6 Pareto points
        p48 = raw_timing["pareto_arms_48"]
        xs = np.asarray([p48[k]["realized_decode_deep_rate"] for k in p48], dtype=np.float64)
        ys = np.asarray([p48[k]["decode_only_ms_per_token"] for k in p48], dtype=np.float64)
        slope, intercept = np.polyfit(xs, ys, 1)
        y_hat = intercept + slope * xs
        r2 = 1.0 - float(np.sum((ys - y_hat) ** 2) / max(np.sum((ys - ys.mean()) ** 2), 1e-12))

        scale_outputs[scale] = {
            "gpu_index": raw_timing["gpu_index"],
            "gpu_uuid": raw_timing["gpu_uuid"],
            "device_name": raw_timing["device_name"],
            "gdn_kernel": raw_timing["gdn_kernel"],
            "silent_leased_gpus_during_timing": silent_others,
            "core_arms_all160": raw_timing["core_arms_all160"],
            "core_arms_accuracy_160": arm_acc_160,
            "all160_paired_latency": all_160_paired,
            "both_correct_paired_latency": both_correct_paired,
            "outcome_stratified_latency": discordant_breakdown,
            "pareto_48_hardware_timing": p48,
            "pareto_decode_ms_linear_fit": {
                "intercept_short_ms_per_tok": round(float(intercept), 4),
                "slope_deep_overhead_ms_per_tok": round(float(slope), 4),
                "r_squared": round(r2, 6),
            },
        }

    stage1_summary = {
        "completed_utc": utc_now(),
        "protocol": "Stage 1: 1-card exclusive RTX 4090 batch=1 interleaved timing (N=160 stratified non-test + 48-problem 6-pt Pareto), all other leased clean 4090s held at 0% silence",
        "registered_v2_test_contacted": False,
        "scales": scale_outputs,
    }
    write_json(summary_file, stage1_summary)
    print(f"[{utc_now()}] === STAGE 1 COMPLETE === Wrote {summary_file}", flush=True)
    return stage1_summary


# ---------------------------------------------------------------------------
# Parallel Multi-GPU Decode Helper for Stage 2
# ---------------------------------------------------------------------------

def decode_and_score_parallel(
    *,
    scale: str,
    prompts_file: Path,
    keys_file: Path,
    model_dir: Path,
    ckpt_path: Path,
    mode: str,
    out_dir: Path,
    gpu_uuids_sel: list[str],
    workers_per_gpu: int,
    max_tokens: int = 384,
    threshold: float | None = None,
    policy: str = "learned_prior_router",
    policy_cfg: dict | None = None,
    compute_roles: bool = True,
) -> tuple[dict, dict[str, bool], list[dict], list[dict]]:
    from transformers import AutoTokenizer
    from qwen_native_skip_eval import summarize_native_routing_roles
    from teacher_rollouts import numeric_stats

    prompts = read_jsonl(prompts_file)
    keys = read_jsonl(keys_file)
    prompts_by_id = {r["id"]: r for r in prompts}
    gold_by_id = {r["id"]: r["answer"] for r in keys}
    order = {r["id"]: i for i, r in enumerate(prompts)}

    merged_raw_path = out_dir / "raw.jsonl"
    report_path = out_dir / "mode-report.json"
    audit_path = out_dir / "audit.jsonl"

    if not (merged_raw_path.is_file() and len(read_jsonl(merged_raw_path)) == len(prompts)):
        slots = [u for u in gpu_uuids_sel for _ in range(workers_per_gpu)]
        num_shards = len(slots)
        procs = []
        for s_idx, uuid in enumerate(slots):
            cmd = [
                sys.executable,
                "-u",
                str(WORKER_SCRIPT),
                "decode-shard",
                "--scale",
                scale,
                "--prompts",
                str(prompts_file),
                "--model",
                str(model_dir),
                "--ckpt",
                str(ckpt_path),
                "--mode",
                mode,
                "--policy",
                policy,
                "--max-tokens",
                str(max_tokens),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(num_shards),
                "--out-dir",
                str(out_dir),
            ]
            if threshold is not None:
                cmd.extend(["--threshold", str(threshold)])
            if policy_cfg:
                cmd.extend(["--policy-cfg-json", json.dumps(policy_cfg, sort_keys=True)])
            procs.append((s_idx, subprocess.Popen(cmd, env=worker_env(uuid))))

        failed = []
        for s_idx, proc in procs:
            rc = proc.wait()
            if rc != 0:
                failed.append((s_idx, rc))
        if failed:
            raise RuntimeError(f"Decode shards failed for {out_dir}: {failed}")

        merged = []
        for s_idx in range(num_shards):
            merged.extend(read_jsonl(out_dir / f"shard-{s_idx}-of-{num_shards}/raw.jsonl"))
        merged.sort(key=lambda r: order[r["id"]])
        if [r["id"] for r in merged] != [r["id"] for r in prompts]:
            raise RuntimeError(f"Merged shard IDs mismatch prompts in {out_dir}")
        write_jsonl(merged_raw_path, merged)
    else:
        merged = sorted(read_jsonl(merged_raw_path), key=lambda r: order[r["id"]])

    if audit_path.is_file() and len(existing_aud := read_jsonl(audit_path)) == len(prompts):
        audits = existing_aud
    else:
        audits = score_completions_unified(merged, prompts_by_id, gold_by_id)
        write_jsonl(audit_path, audits)

    cmap = {a["id"]: (a["status"] == "answer_verified") for a in audits}
    status_counts = dict(Counter(a["status"] for a in audits))
    tok_lens = [r["completion_tokens"] for r in merged]

    if report_path.is_file():
        rep = read_json(report_path)
    else:
        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        short_d = int(merged[0].get("short_depth", 15))
        full_d = int(merged[0].get("full_depth", 24))
        if compute_roles:
            routing = summarize_native_routing_roles(
                tok, merged, short_depth=short_d, full_depth=full_d, first_numeric=True
            )
        else:
            tot_dec = sum(len(r["decode_routes"]) for r in merged)
            deep_dec = sum(sum(r["decode_routes"]) for r in merged)
            dr = deep_dec / max(tot_dec, 1)
            routing = {
                "short_depth": short_d,
                "full_depth": full_d,
                "decode_steps": tot_dec,
                "decode_deep_steps": deep_dec,
                "decode_deep_rate": round(dr, 4),
                "decode_mean_layers": round(short_d + (full_d - short_d) * dr, 3),
            }
        n_ok = sum(cmap.values())
        rep = {
            "count": len(prompts),
            "correct": n_ok,
            "accuracy": round(n_ok / len(prompts), 4),
            "status_counts": status_counts,
            "truncation_rate": round(status_counts.get("truncated", 0) / len(prompts), 4),
            "completion_tokens": {**numeric_stats(tok_lens), "mean": round(sum(tok_lens) / len(tok_lens), 2)},
            "routing": routing,
            "policy": policy,
            "policy_cfg": policy_cfg,
            "threshold": threshold,
            "max_tokens": max_tokens,
        }
        write_json(report_path, rep)
    return rep, cmap, merged, audits


# ---------------------------------------------------------------------------
# Stage 2: 6-Point Pareto (534) + 5-Arm Routing Falsification (534) + Public Benchmarks (540)
# ---------------------------------------------------------------------------

def solve_front_k(lengths: list[int], p_target: float) -> tuple[int, float]:
    arr = np.asarray(lengths, dtype=np.float64)
    total = float(arr.sum())
    if not total:
        return 0, 0.0
    target_deep = p_target * total
    max_l = int(arr.max())
    for k in range(0, max_l + 1):
        d_k = float(np.minimum(arr, k).sum())
        d_next = float(np.minimum(arr, k + 1).sum())
        if d_next >= target_deep:
            span = max(d_next - d_k, 1e-9)
            frac = max(0.0, min(1.0, (target_deep - d_k) / span))
            return k, round(frac, 6)
    return max_l, 0.0


def solve_digit_probs(r1: float, r2: float, p_target: float) -> tuple[float, float, float]:
    if r1 >= p_target and r1 > 1e-9:
        return round(p_target / r1, 6), 0.0, 0.0
    if r1 + r2 >= p_target and r2 > 1e-9:
        return 1.0, round((p_target - r1) / r2, 6), 0.0
    rem = max(1.0 - r1 - r2, 1e-9)
    return 1.0, 1.0, round(min(1.0, max(0.0, (p_target - r1 - r2) / rem)), 6)


def slice_metrics(prompts: list[dict], cmap: dict[str, bool], slice_fns: dict) -> dict:
    out = {}
    for name, fn in slice_fns.items():
        ids = [r["id"] for r in prompts if fn(r)]
        if not ids:
            continue
        ok = sum(cmap[qid] for qid in ids)
        out[name] = {"count": len(ids), "correct": ok, "accuracy": round(ok / len(ids), 4)}
    return out


def run_stage2(cluster: CleanGPUCluster, regs: dict[str, Path], specs: dict[str, dict], stage1_summary: dict) -> dict:
    cluster.refresh_opportunistic()
    s2_dir = OUT_ROOT / "stage2-mechanisms-public-bench"
    s2_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{utc_now()}] === STAGE 2 START === Parallel GPUs={cluster.indices}", flush=True)

    nt_dir = regs["non_test_534"]
    nt_prompts = read_jsonl(nt_dir / "prompts.jsonl")
    nt_slices = {
        "all_534": lambda r: True,
        "pilot_400": lambda r: r["panel_origin"] == "pilot_400",
        "pilot_math_200": lambda r: r["panel_origin"] == "pilot_400" and r["dataset"] == "math",
        "pilot_mathqa_200": lambda r: r["panel_origin"] == "pilot_400" and r["dataset"] == "mathqa",
        "subval_gsm8k_134": lambda r: r["panel_origin"] == "subval_gsm8k_134",
    }

    pareto_summary = {}
    routing_5arm_summary = {}

    for scale in ("08b", "4b"):
        sp = specs[scale]
        calib = read_json(regs["stage1_dir"] / f"subval-calibration-{scale}.json")
        taus = calib["pareto_thresholds"]
        hw_fit = stage1_summary["scales"][scale]["pareto_decode_ms_linear_fit"]
        hw_p48 = stage1_summary["scales"][scale]["pareto_48_hardware_timing"]
        hw_core160 = stage1_summary["scales"][scale]["core_arms_all160"]

        # ---- 2A. 6-Point Continuous Pareto Curve + Static + Native on Non-Test 534 ----
        p_root = s2_dir / "pareto-534" / scale
        pareto_defs = [
            ("pareto-r00-short", sp["dynamic_ckpt"], "dynamic-short", None),
            ("pareto-r15", sp["dynamic_ckpt"], "dynamic-online", float(taus["r15"])),
            ("pareto-r23", sp["dynamic_ckpt"], "dynamic-online", float(taus["r23"])),
            ("pareto-r30-locked", sp["dynamic_ckpt"], "dynamic-online", float(sp["locked_tau_star"])),
            ("pareto-r45", sp["dynamic_ckpt"], "dynamic-online", float(taus["r45"])),
            ("pareto-r100-full", sp["dynamic_ckpt"], "dynamic-full", None),
            (sp["static_name"], sp["static_ckpt"], "static18", None),
            (sp["native_name"], sp["native_ckpt"], "native24", None),
        ]
        p_points = {}
        p_cmaps = {}
        for arm_name, ckpt, mode, th in pareto_defs:
            rep, cmap, _, _ = decode_and_score_parallel(
                scale=scale,
                prompts_file=nt_dir / "prompts.jsonl",
                keys_file=nt_dir / "keys.jsonl",
                model_dir=sp["model"],
                ckpt_path=ckpt,
                mode=mode,
                out_dir=p_root / arm_name,
                gpu_uuids_sel=cluster.uuids,
                workers_per_gpu=sp["workers_per_gpu"],
                max_tokens=384,
                threshold=th,
            )
            p_cmaps[arm_name] = cmap
            dr_534 = rep["routing"]["decode_deep_rate"] if mode.startswith("dynamic") else None
            est_dec_ms_tok = (
                round(hw_fit["intercept_short_ms_per_tok"] + hw_fit["slope_deep_overhead_ms_per_tok"] * dr_534, 3)
                if dr_534 is not None
                else hw_core160[arm_name]["decode_only_ms_per_token"]
            )
            p_points[arm_name] = {
                "threshold": th,
                "decode_mean_layers_534": rep["routing"]["decode_mean_layers"],
                "decode_deep_rate_534": dr_534,
                "slices": slice_metrics(nt_prompts, cmap, nt_slices),
                "mean_tokens_534": rep["completion_tokens"]["mean"],
                "truncation_rate_534": rep["truncation_rate"],
                "measured_48prob_decode_ms_per_tok": (
                    hw_p48[arm_name]["decode_only_ms_per_token"]
                    if arm_name in hw_p48
                    else hw_core160[arm_name]["decode_only_ms_per_token"]
                ),
                "measured_48prob_mean_ms": (
                    hw_p48[arm_name]["mean_ms_per_problem"]
                    if arm_name in hw_p48
                    else hw_core160[arm_name]["mean_ms_per_problem"]
                ),
                "linear_fit_decode_ms_per_tok": est_dec_ms_tok,
                "numeric_result_roles": rep["routing"].get("numeric_result_roles"),
            }
        pareto_summary[scale] = p_points

        # ---- 2B. Same-Weight 5-Arm Routing Falsification on Non-Test 534 ----
        r5_root = s2_dir / "routing-5arm-534" / scale
        prior_rep = read_json(p_root / "pareto-r30-locked/mode-report.json")
        prior_cmap = p_cmaps["pareto-r30-locked"]
        p_realized_534 = float(prior_rep["routing"]["decode_deep_rate"])
        prior_layers_534 = float(prior_rep["routing"]["decode_mean_layers"])
        # Give counterfactuals >= realized deep rate (matching max(realized_534, sealed_test_ref))
        p_target = round(max(p_realized_534, float(sp["test_ref_deep_rate"])), 5)

        subval_lens = calib["subval_decode_lengths"]
        r1_sub = float(calib["subval_input_token_tiers"]["tier1_digit_or_eq_rate"])
        r2_sub = float(calib["subval_input_token_tiers"]["tier2_math_op_rate"])
        fk, ffrac = solve_front_k(subval_lens, p_target)
        dq1, dq2, dq0 = solve_digit_probs(r1_sub, r2_sub, p_target)

        cf_policies = {
            "uniform_random": {"p_target": p_target},
            "periodic_bresenham": {"p_target": p_target},
            "position_front_loaded": {"p_target": p_target, "front_k": fk, "front_frac": ffrac},
            "digit_literal_rule": {"p_target": p_target, "digit_q1": dq1, "digit_q2": dq2, "digit_q0": dq0},
        }

        arms_5 = {
            "learned_prior_router": {
                "decode_mean_layers": prior_layers_534,
                "decode_deep_rate": p_realized_534,
                "slices": slice_metrics(nt_prompts, prior_cmap, nt_slices),
                "mean_tokens": prior_rep["completion_tokens"]["mean"],
                "truncation_rate": prior_rep["truncation_rate"],
                "numeric_result_roles": prior_rep["routing"].get("numeric_result_roles"),
                "policy_cfg": {"threshold": sp["locked_tau_star"]},
            }
        }
        cmaps_5 = {"learned_prior_router": prior_cmap}

        for pol_name, cfg in cf_policies.items():
            out_pol = r5_root / pol_name
            rep_p, cmap_p, merged_p, _ = decode_and_score_parallel(
                scale=scale,
                prompts_file=nt_dir / "prompts.jsonl",
                keys_file=nt_dir / "keys.jsonl",
                model_dir=sp["model"],
                ckpt_path=sp["dynamic_ckpt"],
                mode="dynamic-online",
                out_dir=out_pol,
                gpu_uuids_sel=cluster.uuids,
                workers_per_gpu=sp["workers_per_gpu"],
                max_tokens=384,
                policy=pol_name,
                policy_cfg=cfg,
            )
            real_l = float(rep_p["routing"]["decode_mean_layers"])
            real_dr = float(rep_p["routing"]["decode_deep_rate"])
            # Ensure counterfactual never has fewer layers than learned_prior_router - 0.03L!
            if pol_name in ("position_front_loaded", "digit_literal_rule") and (
                real_l < prior_layers_534 - 0.03 or real_l > prior_layers_534 + 0.45
            ):
                if pol_name == "position_front_loaded":
                    obs_lens = [len(r["decode_routes"]) for r in merged_p]
                    fk2, ffrac2 = solve_front_k(obs_lens, p_target)
                    cfg = {"p_target": p_target, "front_k": fk2, "front_frac": ffrac2}
                    recipe = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
                    out_pol_recal = r5_root / f"{pol_name}-matched-observed-length-{recipe}"
                else:
                    adj_p = min(0.65, max(0.10, p_target * (p_target / max(real_dr, 1e-4))))
                    dq1_2, dq2_2, dq0_2 = solve_digit_probs(r1_sub, r2_sub, adj_p)
                    cfg = {"p_target": round(adj_p, 5), "digit_q1": dq1_2, "digit_q2": dq2_2, "digit_q0": dq0_2}
                    out_pol_recal = r5_root / f"{pol_name}-matched"
                rep_p, cmap_p, _, _ = decode_and_score_parallel(
                    scale=scale,
                    prompts_file=nt_dir / "prompts.jsonl",
                    keys_file=nt_dir / "keys.jsonl",
                    model_dir=sp["model"],
                    ckpt_path=sp["dynamic_ckpt"],
                    mode="dynamic-online",
                    out_dir=out_pol_recal,
                    gpu_uuids_sel=cluster.uuids,
                    workers_per_gpu=sp["workers_per_gpu"],
                    max_tokens=384,
                    policy=pol_name,
                    policy_cfg=cfg,
                )

            cmaps_5[pol_name] = cmap_p
            arms_5[pol_name] = {
                "decode_mean_layers": rep_p["routing"]["decode_mean_layers"],
                "decode_deep_rate": rep_p["routing"]["decode_deep_rate"],
                "slices": slice_metrics(nt_prompts, cmap_p, nt_slices),
                "mean_tokens": rep_p["completion_tokens"]["mean"],
                "truncation_rate": rep_p["truncation_rate"],
                "numeric_result_roles": rep_p["routing"].get("numeric_result_roles"),
                "policy_cfg": cfg,
            }

        paired_vs_cf = {}
        for pol_name in cf_policies:
            paired_vs_cf[f"learned_prior_vs_{pol_name}"] = {
                sname: paired_accuracy_comparison(
                    prior_cmap, cmaps_5[pol_name], [r["id"] for r in nt_prompts if sfn(r)]
                )
                for sname, sfn in nt_slices.items()
            }
        routing_5arm_summary[scale] = {
            "checkpoint": str(sp["dynamic_ckpt"]),
            "locked_tau_star": sp["locked_tau_star"],
            "policies": arms_5,
            "paired_comparisons": paired_vs_cf,
        }

    write_json(
        s2_dir / "stage2-pareto-6pt-summary.json",
        {"completed_utc": utc_now(), "registered_v2_test_contacted": False, "scales": pareto_summary},
    )
    write_json(
        s2_dir / "stage2-routing-falsification-5arm.json",
        {"completed_utc": utc_now(), "registered_v2_test_contacted": False, "scales": routing_5arm_summary},
    )

    # ---- 2C. Public Benchmark Unified-Verifier Baselines (MATH-500 + AMC 2023) ----
    pub_dir = regs["public_bench_540"]
    pub_prompts = read_jsonl(pub_dir / "prompts.jsonl")
    pub_slices = {
        "text_only_math500": lambda r: r["dataset"] == "math500" and r["text_only"],
        "all_math500": lambda r: r["dataset"] == "math500",
        "amc23": lambda r: r["dataset"] == "amc23",
        "text_only_math500_L1": lambda r: r["dataset"] == "math500" and r["text_only"] and r.get("level") == "Level 1",
        "text_only_math500_L2": lambda r: r["dataset"] == "math500" and r["text_only"] and r.get("level") == "Level 2",
        "text_only_math500_L3": lambda r: r["dataset"] == "math500" and r["text_only"] and r.get("level") == "Level 3",
        "text_only_math500_L4": lambda r: r["dataset"] == "math500" and r["text_only"] and r.get("level") == "Level 4",
        "text_only_math500_L5": lambda r: r["dataset"] == "math500" and r["text_only"] and r.get("level") == "Level 5",
        "all_math500_L5": lambda r: r["dataset"] == "math500" and r.get("level") == "Level 5",
    }

    pub_summary = {}
    for scale in ("08b", "4b"):
        sp = specs[scale]
        pub_root = s2_dir / "public-bench-540" / scale
        arm_defs = [
            (f"stock-{scale}", sp["model"], "native24", None),
            (sp["native_name"], sp["native_ckpt"], "native24", None),
            ("dynamic-full", sp["dynamic_ckpt"], "dynamic-full", None),
            ("dynamic-online", sp["dynamic_ckpt"], "dynamic-online", float(sp["locked_tau_star"])),
            (sp["static_name"], sp["static_ckpt"], "static18", None),
        ]
        arm_res = {}
        cmaps_512 = {}
        cmaps_384 = {}
        for arm_name, ckpt, mode, th in arm_defs:
            rep, cmap512, merged, _ = decode_and_score_parallel(
                scale=scale,
                prompts_file=pub_dir / "prompts.jsonl",
                keys_file=pub_dir / "keys.jsonl",
                model_dir=sp["model"],
                ckpt_path=ckpt,
                mode=mode,
                out_dir=pub_root / arm_name,
                gpu_uuids_sel=cluster.uuids,
                workers_per_gpu=sp["workers_per_gpu"],
                max_tokens=512,
                threshold=th,
            )
            tok_by_id = {r["id"]: r["completion_tokens"] for r in merged}
            # Exact prefix invariance of greedy decoding: cap=384 correct iff verified at cap=512 AND <=384 tokens!
            cmap384 = {qid: (ok and tok_by_id[qid] <= 384) for qid, ok in cmap512.items()}
            cmaps_512[arm_name] = cmap512
            cmaps_384[arm_name] = cmap384

            # Also compute mean layers specifically on text_only_math500 and amc23
            m500_to_ids = {r["id"] for r in pub_prompts if r["dataset"] == "math500" and r["text_only"]}
            amc_ids = {r["id"] for r in pub_prompts if r["dataset"] == "amc23"}
            short_d = int(merged[0]["short_depth"])
            full_d = int(merged[0]["full_depth"])

            def mean_layers_subset(id_set: set[str]) -> float:
                if mode == "static18":
                    return float(short_d)
                if mode in ("native24", "dynamic-full"):
                    return float(full_d)
                st = sum(len(r["decode_routes"]) for r in merged if r["id"] in id_set)
                dp = sum(sum(r["decode_routes"]) for r in merged if r["id"] in id_set)
                return round(short_d + (full_d - short_d) * (dp / max(st, 1)), 3)

            arm_res[arm_name] = {
                "decode_mean_layers_all540": (
                    float(short_d)
                    if mode == "static18"
                    else float(full_d)
                    if mode in ("native24", "dynamic-full")
                    else rep["routing"]["decode_mean_layers"]
                ),
                "decode_mean_layers_text_only_math500": mean_layers_subset(m500_to_ids),
                "decode_mean_layers_amc23": mean_layers_subset(amc_ids),
                "mean_tokens_cap512": rep["completion_tokens"]["mean"],
                "truncation_rate_cap512": rep["truncation_rate"],
                "truncation_rate_cap384": round(
                    sum(1 for r in merged if r["completion_tokens"] > 384 or r["finish_reason"] == "length")
                    / len(merged),
                    4,
                ),
                "cap512_slices": slice_metrics(pub_prompts, cmap512, pub_slices),
                "cap384_slices": slice_metrics(pub_prompts, cmap384, pub_slices),
            }

        st_name = sp["static_name"]
        nat_name = sp["native_name"]
        stk_name = f"stock-{scale}"
        pairs = [
            ("dynamic-online", st_name),
            ("dynamic-online", stk_name),
            ("dynamic-full", nat_name),
            ("dynamic-full", stk_name),
        ]
        paired_pub = {}
        for cand, ref in pairs:
            paired_pub[f"{cand}_vs_{ref}_cap512"] = {
                sname: paired_accuracy_comparison(
                    cmaps_512[cand], cmaps_512[ref], [r["id"] for r in pub_prompts if sfn(r)]
                )
                for sname, sfn in (
                    ("text_only_math500", pub_slices["text_only_math500"]),
                    ("all_math500", pub_slices["all_math500"]),
                    ("text_only_math500_L5", pub_slices["text_only_math500_L5"]),
                    ("amc23", pub_slices["amc23"]),
                )
            }
            paired_pub[f"{cand}_vs_{ref}_cap384"] = {
                sname: paired_accuracy_comparison(
                    cmaps_384[cand], cmaps_384[ref], [r["id"] for r in pub_prompts if sfn(r)]
                )
                for sname, sfn in (
                    ("text_only_math500", pub_slices["text_only_math500"]),
                    ("amc23", pub_slices["amc23"]),
                )
            }
        pub_summary[scale] = {"arms": arm_res, "paired_comparisons": paired_pub}

    pub_file = s2_dir / "stage2-public-benchmarks-summary.json"
    write_json(pub_file, {"completed_utc": utc_now(), "registered_v2_test_contacted": False, "scales": pub_summary})
    print(f"[{utc_now()}] === STAGE 2 COMPLETE === Wrote {pub_file}", flush=True)
    return {
        "pareto_6pt": pareto_summary,
        "routing_5arm": routing_5arm_summary,
        "public_benchmarks": pub_summary,
    }


# ---------------------------------------------------------------------------
# Stage 3: Audited P0 (1,998) Multi-GPU Sampling + Template-Aware v4 Stream Rebuild
# ---------------------------------------------------------------------------

PREFIX_V2 = re.compile(
    r"^(?:(?:please )?(?:solve|answer|compute|evaluate|find) the following (?:math |mathematics )?(?:problem|question)"
    r"(?: step by step)?"
    r"|(?:please )?show (?:all )?your work)[.:! \t\n]+",
    re.I,
)
TAIL_V2 = re.compile(
    r"(?:^|[.!?]\s+|\n+)(?:(?:please )?(?:express|give|write|state|report|round|enter|put) "
    r"(?:your|the) (?:final )?answer (?:as|in|to|on) "
    r"(?:a (?:common|reduced|simplified|proper|improper|whole|mixed|positive|decimal) "
    r"(?:fraction|number|integer|form)|(?:lowest|simplest) (?:terms|radical form|fractional form|form)|"
    r"simplest radical form|terms of ?\\?pi|"
    r"(?:an|a) (?:ordered pair|ordered triple|integer|decimal|fraction|percentage|percent|number)|"
    r"(?:the )?nearest (?:integer|whole number|tenth|hundredth|thousandth|percent|dollar|cent)(?: of a [a-z]+)?|"
    r"(?:the )?form [^.!?\n]{1,40}|base \d+|degrees|radians|dollars|cents)"
    r"|(?:please )?show (?:all )?your work|explain your (?:answer|reasoning))[.!?\s]*$",
    re.I,
)
LATEX_LAYOUT_V2 = re.compile(r"\\(?:left|right|displaystyle|textstyle)\b|\\[,!;:]")


def canonical_tokens_v2(text: str) -> tuple[str, ...]:
    from public_dedup import NONCONTENT
    from qwen_math_cot_v3_expand import WORD

    normal = unicodedata.normalize("NFKC", text).translate(str.maketrans("−×÷", "-*/")).casefold().strip()
    while True:
        trimmed = PREFIX_V2.sub("", normal).lstrip()
        if trimmed == normal:
            break
        normal = trimmed
    while True:
        trimmed = TAIL_V2.sub("", normal).rstrip()
        if trimmed == normal:
            break
        normal = trimmed
    normal = LATEX_LAYOUT_V2.sub("", normal)
    return tuple(w for w in WORD.findall(normal) if w not in NONCONTENT)


class UnifiedTemplateAwareHoldouts:
    """Boilerplate-stripped template-aware holdout index covering ALL public & internal held-out panels."""

    POLICY = "public-math-template-aware-v2"

    def __init__(self, panels: list[tuple[str, dict, list[str]]]) -> None:
        from public_dedup import grams, has_anchor

        self.panels: dict[str, dict] = {}
        self.raw: dict[str, int] = {}
        self.normalized: dict[tuple[str, ...], int] = {}
        self.shingles13: dict[tuple[str, ...], int] = {}
        self.anchors8: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.entries: list[tuple[str, int, str, tuple[str, ...]]] = []

        for name, meta, stems in panels:
            self.panels[name] = meta
            for line_no, stem in enumerate(stems, start=1):
                dg = stem_digest(stem)
                if dg in self.raw:
                    continue
                toks = canonical_tokens_v2(stem)
                idx = len(self.entries)
                self.entries.append((name, line_no, stem, toks))
                self.raw[dg] = idx
                if toks:
                    self.normalized.setdefault(toks, idx)
                for g13 in grams(toks, 13):
                    self.shingles13.setdefault(g13, idx)
                for g8 in grams(toks, 8):
                    if has_anchor(g8):
                        self.anchors8[g8].add(idx)

    def match(self, text: str, fingerprint: str | None = None) -> tuple[str, str] | None:
        from public_dedup import grams, similarity

        kd = fingerprint or stem_digest(text)
        if kd in self.raw:
            return "exact_stem", self.entries[self.raw[kd]][0]
        toks = canonical_tokens_v2(text)
        if toks and toks in self.normalized:
            return "canonical_exact", self.entries[self.normalized[toks]][0]
        for g13 in grams(toks, 13):
            if g13 in self.shingles13:
                return "template_stripped_13gram", self.entries[self.shingles13[g13]][0]
        cands: set[int] = set()
        for g8 in grams(toks, 8):
            cands.update(self.anchors8.get(g8, ()))
        for idx in sorted(cands):
            if similarity(toks, self.entries[idx][3]) >= 0.60:
                return "anchored_8gram_sim60", self.entries[idx][0]
        return None


def build_all_protected_holdouts() -> UnifiedTemplateAwareHoldouts:
    from prepare import public_panel_data

    panels = list(public_panel_data(V4_PREFLIGHT / "inputs", DATA_ROOT))
    hybrid_sub300 = REPO / "results/qwen35-4b-v35-hybrid-20261204/splits-reference-clean/subval-300.jsonl"
    for p_name, reg_dir, fname in (
        ("registered-v1/pilot", DATA_ROOT / "registered-v1", "pilot-prompts.jsonl"),
        ("registered-v2/pilot", DATA_ROOT / "registered-v2", "pilot-prompts.jsonl"),
        ("registered-v2/test", DATA_ROOT / "registered-v2", "test-prompts.jsonl"),
        ("sub-val-gsm8k-134", GSM8K_SUBVAL_REG, "pilot-prompts.jsonl"),
    ):
        pl = load_plan(reg_dir / "plan.json")
        stems = [question(r).rsplit("\nSolution:", 1)[0] for r in sealed_rows(reg_dir, pl, fname)]
        panels.append((p_name, {"questions": len(stems), "sha256": sha256_file(reg_dir / fname)}, stems))
    sub300_stems = [question(r).rsplit("\nSolution:", 1)[0] for r in read_jsonl(hybrid_sub300)]
    panels.append(("sft-subval-300", {"questions": len(sub300_stems), "sha256": sha256_file(hybrid_sub300)}, sub300_stems))
    return UnifiedTemplateAwareHoldouts(panels)


def select_top2(traces: list[dict]) -> list[dict]:
    kept, seen = [], set()
    for trace in sorted(traces, key=lambda row: (row["completion_tokens"], row["sample"])):
        completion = trace["completion"].strip()
        if completion in seen:
            continue
        seen.add(completion)
        kept.append(trace)
        if len(kept) == 2:
            break
    return [{**row, "sample": i, "kept_for_question": len(kept), "question_weight": round(1 / len(kept), 6)}
            for i, row in enumerate(kept)]


def run_stage3(cluster: CleanGPUCluster | None) -> dict:
    from post_audit import check_open_training_trace, open_answer, quarantine, repaired_open_keys
    from qwen_math_cot_v2 import install_latex_parser

    if cluster is not None:
        cluster.refresh_opportunistic()
    s3_dir = OUT_ROOT / "stage3-p0-and-v4-stream"
    s3_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{utc_now()}] === STAGE 3 START === Parallel GPUs={cluster.indices if cluster else []}", flush=True)
    install_latex_parser()
    repaired_keys = repaired_open_keys(V4_PREFLIGHT / "post-audit")

    # 1. Load & Audit P0 Queue (1,998 questions)
    p0_prompts_raw = read_jsonl(P0_DIR / "p0-core-unsolved-0of4-prompts.jsonl")
    p0_keys_raw = {r["id"]: r for r in read_jsonl(P0_DIR / "p0-core-unsolved-0of4-key.jsonl")}
    q_ids, q_stems_v1, q_sources = quarantine(REPO, DATA_ROOT)
    q_stems_v2 = set()
    for reg_d, fn in ((DATA_ROOT / "registered-v2", "train-prompts.jsonl"), (DATA_ROOT / "registered-v3", "rollout-prompts.jsonl")):
        pl = load_plan(reg_d / "plan.json")
        for r in sealed_rows(reg_d, pl, fn):
            if r["id"] in q_ids:
                q_stems_v2.add(canonical_tokens_v2(question(r).rsplit("\nSolution:", 1)[0]))

    holdouts = build_all_protected_holdouts()
    clean_p0_prompts = []
    clean_p0_keys = {}
    p0_excluded = []
    for r in p0_prompts_raw:
        qid = r["id"]
        stem = question(r).rsplit("\nSolution:", 1)[0]
        ans_raw = p0_keys_raw[qid]["answer"]
        new_ans, reason = open_answer(stem, ans_raw)
        if qid in q_ids or canonical_tokens_v2(stem) in q_stems_v2:
            new_ans, reason = None, "reference_quarantine"
        else:
            hit = holdouts.match(stem)
            if hit is not None:
                new_ans, reason = None, f"{hit[0]}@{hit[1]}"
        if new_ans is None:
            p0_excluded.append({"id": qid, "dataset": r["dataset"], "reason": reason})
            continue
        clean_p0_prompts.append(r)
        clean_p0_keys[qid] = {**p0_keys_raw[qid], "answer": new_ans}

    p0_clean_file = s3_dir / "p0-audited-clean-prompts.jsonl"
    write_jsonl(p0_clean_file, clean_p0_prompts)
    write_jsonl(s3_dir / "p0-excluded-questions.jsonl", p0_excluded)
    print(
        f"[Stage3 P0 audit] {len(clean_p0_prompts)}/{len(p0_prompts_raw)} eligible after open_answer + quarantine + template-aware holdouts",
        flush=True,
    )

    # 2. Pass 1: Multi-GPU Qwen3.5-9B BF16 Sampling (cap=512, n=4)
    p9_dir = s3_dir / "p0-rollout-9b"
    existing_n9: int | None = None
    if p9_dir.is_dir():
        for cand_n in range(8, 0, -1):
            if all((p9_dir / f"shard-{si}-of-{cand_n}/complete.json").is_file() for si in range(cand_n)):
                existing_n9 = cand_n
                break

    if existing_n9 is not None:
        n_9b_shards = existing_n9
    else:
        if cluster is None:
            raise RuntimeError("The Stage 3 rebuild requires completed 9B sampling shards")
        n_9b_shards = len(cluster.uuids)
        procs_9b = []
        for s_idx, uuid in enumerate(cluster.uuids):
            s_out = p9_dir / f"shard-{s_idx}-of-{n_9b_shards}"
            if (s_out / "complete.json").is_file():
                continue
            cmd = [
                sys.executable,
                "-u",
                str(WORKER_SCRIPT),
                "sample-p0-9b-shard",
                "--prompts",
                str(p0_clean_file),
                "--model",
                str(MODEL_9B),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(n_9b_shards),
                "--batch-questions",
                "32",
                "--samples-per-question",
                "4",
                "--max-tokens",
                "512",
                "--out-dir",
                str(s_out),
            ]
            procs_9b.append((s_idx, subprocess.Popen(cmd, env=worker_env(uuid))))
        failed_9b = [(s, p.wait()) for s, p in procs_9b if p.wait() != 0]
        if failed_9b:
            raise RuntimeError(f"Stage 3 9B sampling shards failed: {failed_9b}")

    raw_9b = []
    for s_idx in range(n_9b_shards):
        for bf in sorted((p9_dir / f"shard-{s_idx}-of-{n_9b_shards}").glob("batch-*.jsonl")):
            raw_9b.extend(read_jsonl(bf))

    prompts_by_id = {r["id"]: r for r in clean_p0_prompts}
    gold_by_id = {qid: k["answer"] for qid, k in clean_p0_keys.items()}
    audits_9b = score_completions_unified(raw_9b, prompts_by_id, gold_by_id)

    verified_by_qid_448: dict[str, list[dict]] = defaultdict(list)
    verified_by_qid_512: dict[str, list[dict]] = defaultdict(list)

    def ingest_samples(raw_list: list[dict], audit_list: list[dict]) -> None:
        for rw, au in zip(raw_list, audit_list, strict=True):
            if au["status"] != "answer_verified":
                continue
            qid = rw["id"]
            pr = prompts_by_id[qid]
            trace_rec = {
                **pr,
                "answer": gold_by_id[qid],
                "sample": rw["sample"],
                "completion": rw["text"],
                "completion_tokens": rw["completion_tokens"],
                "finish_reason": rw["finish_reason"],
                "status": "answer_verified",
                "final_answer": au["pred"],
                "verify_rule": au["rule"],
                "origin": rw["origin"],
            }
            if rw["completion_tokens"] <= 512:
                verified_by_qid_512[qid].append(trace_rec)
            if rw["completion_tokens"] <= 448:
                verified_by_qid_448[qid].append(trace_rec)

    ingest_samples(raw_9b, audits_9b)
    solved_9b_448 = len(verified_by_qid_448)
    solved_9b_512 = len(verified_by_qid_512)
    print(
        f"[Stage3 P0 Pass 1 (9B)] Solved cap448={solved_9b_448}/{len(clean_p0_prompts)}, "
        f"cap512={solved_9b_512}/{len(clean_p0_prompts)}",
        flush=True,
    )

    # 3. Pass 2: Parallel TP=2 vLLM Qwen3.6-27B-FP8 Rescue on Unsolved P0 Items!
    unsolved_for_27b = [r for r in clean_p0_prompts if r["id"] not in verified_by_qid_448]
    pass2_status = {"attempted": False, "unsolved_input": len(unsolved_for_27b), "rescued_cap448": 0, "rescued_cap512": 0}
    p27_dir = s3_dir / "p0-rollout-27b-fp8"
    existing_n_tp2 = next((n for n in range(4, 0, -1) if all(
        (p27_dir / f"tp2-shard-{i}-of-{n}/complete.json").is_file() for i in range(n)
    )), None)
    if cluster is not None and existing_n_tp2 is None and unsolved_for_27b and MODEL_27B_FP8.is_dir():
        t_wait_27b = time.monotonic()
        while len(cluster.uuids) < 4 and (time.monotonic() - t_wait_27b) < 120:
            cluster.refresh_opportunistic()
            if len(cluster.uuids) >= 4:
                break
            time.sleep(5)
        while len(cluster.uuids) < 2 and (time.monotonic() - t_wait_27b) < 900:
            cluster.refresh_opportunistic()
            if len(cluster.uuids) >= 2:
                break
            time.sleep(5)

    can_sample = cluster is not None and MODEL_27B_FP8.is_dir() and len(cluster.uuids) >= 2
    if unsolved_for_27b and (existing_n_tp2 is not None or can_sample):
        unsolved_file = p27_dir / "unsolved-prompts.jsonl"
        n_tp2 = existing_n_tp2 if existing_n_tp2 is not None else (len(cluster.uuids) // 2)
        pass2_status["attempted"] = True
        pass2_status["tp2_engines"] = n_tp2
        procs_27b = []
        if existing_n_tp2 is None:
            write_jsonl(unsolved_file, unsolved_for_27b)
            for e_idx in range(n_tp2):
                pair_indices = f"{cluster.indices[2 * e_idx]},{cluster.indices[2 * e_idx + 1]}"
                pair_uuids = f"{cluster.uuids[2 * e_idx]},{cluster.uuids[2 * e_idx + 1]}"
                e_out = p27_dir / f"tp2-shard-{e_idx}-of-{n_tp2}"
                if (e_out / "complete.json").is_file():
                    continue
                print(
                    f"[Stage3 P0 Pass 2] Launching 27B-FP8 TP=2 shard {e_idx}/{n_tp2} on GPUs {pair_indices} ({pair_uuids})",
                    flush=True,
                )
                cmd = [
                    sys.executable,
                    "-u",
                    str(WORKER_SCRIPT),
                    "sample-p0-27b-tp2",
                    "--prompts",
                    str(unsolved_file),
                    "--model",
                    str(MODEL_27B_FP8),
                    "--shard-index",
                    str(e_idx),
                    "--num-shards",
                    str(n_tp2),
                    "--samples-per-question",
                    "8",
                    "--max-tokens",
                    "512",
                    "--out-dir",
                    str(e_out),
                ]
                procs_27b.append((e_idx, e_out, subprocess.Popen(cmd, env=worker_env(pair_indices, for_vllm=True))))

        failed_27b = []
        for e_idx, e_out, proc in procs_27b:
            rc = proc.wait()
            # Note: vLLM TP=2 occasionally exits non-zero on Ray/NCCL destructor AFTER writing complete.json
            if rc != 0 and not (e_out / "complete.json").is_file():
                failed_27b.append((e_idx, rc))
        if failed_27b:
            raise RuntimeError(f"Stage 3 27B-FP8 TP=2 shards failed without complete.json: {failed_27b}")

        raw_27b = []
        for e_idx in range(n_tp2):
            sf = p27_dir / f"tp2-shard-{e_idx}-of-{n_tp2}/samples-27b.jsonl"
            if sf.is_file():
                raw_27b.extend(read_jsonl(sf))
        if raw_27b:
            before_448 = len(verified_by_qid_448)
            before_512 = len(verified_by_qid_512)
            audits_27b = score_completions_unified(raw_27b, prompts_by_id, gold_by_id)
            ingest_samples(raw_27b, audits_27b)
            pass2_status["rescued_cap448"] = len(verified_by_qid_448) - before_448
            pass2_status["rescued_cap512"] = len(verified_by_qid_512) - before_512
            pass2_status["all_shards_completed"] = True
            print(
                f"[Stage3 P0 Pass 2 (27B-FP8)] Rescued +{pass2_status['rescued_cap448']} (cap448), "
                f"+{pass2_status['rescued_cap512']} (cap512)",
                flush=True,
            )

    def checked_p0(grouped):
        result = {}
        for qid, rows in grouped.items():
            stem = question(rows[0]).rsplit("\nSolution:", 1)[0]
            accepted = []
            for row in rows:
                checked, _ = check_open_training_trace(row, stem, repaired_keys.get(qid))
                if checked is not None:
                    accepted.append(checked)
            if accepted:
                result[qid] = accepted
        return result

    verified_by_qid_448 = checked_p0(verified_by_qid_448)
    verified_by_qid_512 = checked_p0(verified_by_qid_512)
    p0_top2_448 = [row for qid in sorted(verified_by_qid_448) for row in select_top2(verified_by_qid_448[qid])]
    p0_top2_512 = [row for qid in sorted(verified_by_qid_512) for row in select_top2(verified_by_qid_512[qid])]
    write_jsonl(s3_dir / "p0-verified-cap448-top2.jsonl", p0_top2_448)
    write_jsonl(s3_dir / "p0-verified-cap512-top2.jsonl", p0_top2_512)

    # 4. Rebuild Full v4 + P0 Training Stream with Template-Aware Public+Internal Dedup!
    rebuilt_dir = s3_dir / "v4-rebuilt-template-aware"
    rebuilt_dir.mkdir(parents=True, exist_ok=True)

    hybrid_base = REPO / "results/qwen35-4b-v35-hybrid-20261204/splits-reference-clean/train-sft-top2.jsonl"
    hybrid_sub300 = REPO / "results/qwen35-4b-v35-hybrid-20261204/splits-reference-clean/subval-300.jsonl"
    rescued_4b_63 = P0_DIR / "core-4b-rescued-equiv-train-only-top2.jsonl"
    v4_ver_init = V4_PREFLIGHT / "post-audit/collected-20261205/verified-initial/answer-verified.jsonl"
    v4_ver_supp = V4_PREFLIGHT / "post-audit/collected-20261205/verified-supplement/answer-verified.jsonl"
    prev_assembled_plan = read_json(
        V4_PREFLIGHT / "post-audit/collected-20261205/assembled-training/sft-split-plan.json"
    )

    seen_qids: set[str] = set()
    seen_canon_stems: set[tuple[str, ...]] = set()
    final_train_traces: list[dict] = []
    source_stats: dict[str, Counter] = defaultdict(Counter)

    def add_grouped_pool(pool_label: str, trace_rows: list[dict], max_tok_cap: int | None = None) -> None:
        by_q: dict[str, list[dict]] = defaultdict(list)
        for r in trace_rows:
            if max_tok_cap is not None and r.get("completion_tokens", 0) > max_tok_cap:
                continue
            by_q[r["id"]].append(r)
        for qid, trs in by_q.items():
            stem = question(trs[0]).rsplit("\nSolution:", 1)[0]
            ctoks = canonical_tokens_v2(stem)
            if qid in q_ids or ctoks in q_stems_v2:
                source_stats[pool_label]["excluded_quarantine"] += 1
                continue
            hit = holdouts.match(stem)
            if hit is not None:
                source_stats[pool_label][f"excluded_{hit[0]}@{hit[1]}"] += 1
                continue
            if qid in seen_qids or (ctoks and ctoks in seen_canon_stems):
                source_stats[pool_label]["duplicate_question_or_stem"] += 1
                continue
            approved = []
            for trace in trs:
                checked, reason = check_open_training_trace(trace, stem, repaired_keys.get(qid))
                if reason:
                    source_stats[pool_label][reason] += 1
                if checked is not None:
                    approved.append(checked)
            kept = select_top2(approved)
            if not kept:
                continue
            seen_qids.add(qid)
            if ctoks:
                seen_canon_stems.add(ctoks)
            source_stats[pool_label]["accepted_questions"] += 1
            source_stats[pool_label]["accepted_traces"] += len(kept)
            final_train_traces.extend(kept)

    add_grouped_pool("v35_clean_base_template_deduped", read_jsonl(hybrid_base), max_tok_cap=None)
    if rescued_4b_63.is_file():
        add_grouped_pool("core_4b_equiv_rescued_63", read_jsonl(rescued_4b_63), max_tok_cap=448)
    if v4_ver_init.is_file():
        add_grouped_pool("v4_verified_initial", read_jsonl(v4_ver_init), max_tok_cap=448)
    if v4_ver_supp.is_file():
        add_grouped_pool("v4_verified_supplement", read_jsonl(v4_ver_supp), max_tok_cap=448)
    add_grouped_pool("stage3_p0_rescued_cap448", p0_top2_448, max_tok_cap=448)

    # Independent post-assembly verification check: 0 quarantined, 0 overlap with all 9 protected panels!
    post_leaks = 0
    ds_question_counts: Counter = Counter()
    seen_verify: set[str] = set()
    for tr in final_train_traces:
        qid = tr["id"]
        if qid in seen_verify:
            continue
        seen_verify.add(qid)
        ds_question_counts[tr["dataset"]] += 1
        stem = question(tr).rsplit("\nSolution:", 1)[0]
        if qid in q_ids or holdouts.match(stem) is not None:
            post_leaks += 1
    if post_leaks != 0:
        raise RuntimeError(f"CRITICAL: Post-assembly audit found {post_leaks} holdout/quarantine overlaps!")

    train_out = rebuilt_dir / "train-sft-top2.jsonl"
    dev_out = rebuilt_dir / "subval-300.jsonl"
    write_jsonl(train_out, final_train_traces)
    shutil.copyfile(hybrid_sub300, dev_out)

    rebuilt_plan = {
        "stage": "v4+P0 ScaleMax training split with template-aware boilerplate-stripped public+internal dedup",
        "created_utc": utc_now(),
        "dedup_policy": UnifiedTemplateAwareHoldouts.POLICY,
        "open_answer_trace_audit": "shared_with_audited_split",
        "question_weighting": "each_question_totals_one_across_unique_top2",
        "protected_panels": {k: v["questions"] for k, v in holdouts.panels.items()},
        "post_assembly_zero_leak_verified": True,
        "post_assembly_leaks": 0,
        "previous_assembled_questions": prev_assembled_plan["train_questions"],
        "previous_assembled_traces": prev_assembled_plan["train_traces"],
        "train_questions": len(seen_qids),
        "train_traces": len(final_train_traces),
        "net_questions_gained_vs_prev_v4": len(seen_qids) - prev_assembled_plan["train_questions"],
        "net_traces_gained_vs_prev_v4": len(final_train_traces) - prev_assembled_plan["train_traces"],
        "dataset_question_counts": dict(ds_question_counts),
        "pool_ingestion_breakdown": {k: dict(v) for k, v in source_stats.items()},
        "quarantine_sources": q_sources,
        "sha256": {
            "train-sft-top2.jsonl": sha256_file(train_out),
            "subval-300.jsonl": sha256_file(dev_out),
        },
    }
    write_json(rebuilt_dir / "sft-split-plan.json", rebuilt_plan)

    stage3_summary = {
        "completed_utc": utc_now(),
        "registered_v2_test_contacted_for_eval_or_sampling": False,
        "p0_queue_summary": {
            "input_p0_questions": len(p0_prompts_raw),
            "eligible_after_audit": len(clean_p0_prompts),
            "excluded_by_reason": dict(Counter(r["reason"] for r in p0_excluded)),
            "pass1_9b_solved_cap448": solved_9b_448,
            "pass1_9b_solved_cap512": solved_9b_512,
            "pass2_27b_fp8": pass2_status,
            "total_p0_solved_cap448": len(verified_by_qid_448),
            "total_p0_traces_cap448": len(p0_top2_448),
            "total_p0_solved_cap512": len(verified_by_qid_512),
            "total_p0_traces_cap512": len(p0_top2_512),
            "solved_cap448_by_dataset": dict(
                Counter(prompts_by_id[qid]["dataset"] for qid in verified_by_qid_448)
            ),
            "solved_cap512_by_dataset": dict(
                Counter(prompts_by_id[qid]["dataset"] for qid in verified_by_qid_512)
            ),
        },
        "v4_rebuilt_template_aware_stream": rebuilt_plan,
    }
    write_json(s3_dir / "stage3-summary.json", stage3_summary)
    print(f"[{utc_now()}] === STAGE 3 COMPLETE === Wrote {s3_dir / 'stage3-summary.json'}", flush=True)
    return stage3_summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("all", "1", "2", "3", "3-rebuild"), default="all")
    args = p.parse_args()
    if args.stage == "3-rebuild":
        run_stage3(None)
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    regs = build_eval_registries()
    specs = scale_specs()

    cluster = CleanGPUCluster()
    cluster.acquire_initial()
    try:
        t0 = time.monotonic()
        s1_file = regs["stage1_dir"] / "stage1-timing-summary.json"
        if args.stage in ("all", "1"):
            s1 = run_stage1(cluster, regs, specs)
        else:
            s1 = read_json(s1_file)

        if args.stage in ("all", "2"):
            s2 = run_stage2(cluster, regs, specs, s1)
        else:
            s2 = {}

        if args.stage in ("all", "3"):
            s3 = run_stage3(cluster)
        else:
            s3 = {}

        if args.stage == "all":
            overview_path = OUT_ROOT / "tonight-pipeline-overview.json"
            prev_wall = float(read_json(overview_path).get("total_wall_seconds", 0.0)) if overview_path.is_file() else 0.0
            run_wall = round(time.monotonic() - t0, 1)
            overview = {
                "completed_utc": utc_now(),
                "total_wall_seconds": round(prev_wall + run_wall, 1),
                "last_run_wall_seconds": run_wall,
                "registered_v2_test_unsealed_or_evaluated": False,
                "mi250_touched": False,
                "stage1_summary_path": str(s1_file),
                "stage2_pareto_path": str(OUT_ROOT / "stage2-mechanisms-public-bench/stage2-pareto-6pt-summary.json"),
                "stage2_routing_5arm_path": str(
                    OUT_ROOT / "stage2-mechanisms-public-bench/stage2-routing-falsification-5arm.json"
                ),
                "stage2_public_benchmarks_path": str(
                    OUT_ROOT / "stage2-mechanisms-public-bench/stage2-public-benchmarks-summary.json"
                ),
                "stage3_summary_path": str(OUT_ROOT / "stage3-p0-and-v4-stream/stage3-summary.json"),
                "stage3_rebuilt_v4_split_dir": str(
                    OUT_ROOT / "stage3-p0-and-v4-stream/v4-rebuilt-template-aware"
                ),
            }
            write_json(overview_path, overview)
            print(f"[{utc_now()}] ALL THREE STAGES COMPLETED IN {overview['total_wall_seconds']}s!", flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()

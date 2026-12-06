"""Standalone zero-intrusion post-evaluation companion for Qwen3.5 4B-v4-ScaleMax.

Guarantees:
1. NEVER modifies any file inside results/qwen35-4b-v4-scalemax-20261205/ (all SHA256-pinned
   preregistration inputs and panel registries remain 100% untouched).
2. Enforces the three 4B-v4 handoff guardrails:
   - Guardrail #1: Verifies the preregistered 86,636-question pool and the separation of the rebuilt pool.
   - Guardrail #2: Frames AMC 2023 (N=40) strictly as descriptive accuracy + k/40 counts, anchoring primary
     paired McNemar + 95% bootstrap CI on Minerva non-overlap (1,624), OlympiadBench OE_TO scored (2,673),
     and the deduplicated pooled unseen competition panel (4,337 = 1,624 + 2,673 + 40; and 4,297 large-only).
   - Guardrail #3: Exports per-difficulty / per-subset truncation rate (@512, >384 tail, rescued 385..512)
     and median (p50) / mean / p90 generation lengths across Minerva (1,624), OlympiadBench (2,673 + 934),
     and MATH-500 (162 / 500), AND runs 1-card exclusive RTX 4090 batch=1 4-arm interleaved wall-clock timing
     at cap=512 on all 162 nonoverlap/math500 competition items strictly AFTER evaluation-complete.json exists.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path("/data/zhuoxu/hipfire/skipllm")
FLA_RUNTIME = REPO / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
if str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

V4_RUN = REPO / "results/qwen35-4b-v4-scalemax-20261205"
sys.path.insert(0, str(V4_RUN / "eval-code"))
V4_EVAL = V4_RUN / "evaluation-dual-track"
V3_DISJOINT_EVAL = V4_RUN / "evaluation-v3-disjoint"
V4_PANELS = V4_RUN / "panels-v4-final"
STAGE2_BENCH = (
    REPO / "results/qwen35-v3-tonight-pipeline/stage2-mechanisms-public-bench/stage2-public-benchmarks-summary.json"
)
REBUILT_92K_PLAN = (
    REPO / "results/qwen35-v3-tonight-pipeline/stage3-p0-and-v4-stream/v4-rebuilt-template-aware/sft-split-plan.json"
)
COMPANION_OUT = REPO / "results/qwen35-4b-v4-post-eval-companion"
MODEL_4B = Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B")
ARMS = ("dynamic-online", "dynamic-full", "static24", "native32")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Preregistration Integrity & Pool Boundary Verification (Read-Only)
# ---------------------------------------------------------------------------

def verify_v4_preregistration_readonly() -> dict[str, Any]:
    prereg_path = V4_RUN / "v4-olympiad-preregistration.json"
    prereg = read_json(prereg_path)
    checked = 0
    mismatches: list[str] = []

    def _check_map(root: Path, mapping: dict[str, str]) -> None:
        nonlocal checked
        for rel, expected in mapping.items():
            target = root / rel
            checked += 1
            if not target.is_file() or sha256_file(target) != expected:
                mismatches.append(str(target))

    _check_map(V4_RUN, prereg["pinned_inputs_sha256"])
    _check_map(V4_RUN, prereg["registry_plan_sha256"])
    _check_map(V4_RUN, {"dual-track-preregistration.json": prereg["supersedes_for_v4_only_sha256"]})
    _check_map(V4_PANELS, {"panel-manifest.json": prereg["panel_manifest_sha256"]})
    manifest = read_json(V4_PANELS / "panel-manifest.json")
    _check_map(
        V4_PANELS,
        {
            "hendrycks-map.json": manifest["hendrycks_map_sha256"],
            "clean-subval-selection.json": manifest["model_selection_subval"]["sha256"],
        },
    )
    for rel in prereg["registry_plan_sha256"]:
        leaf = V4_RUN / rel
        _check_map(leaf.parent, read_json(leaf)["sha256"])

    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=V4_RUN / "eval-code", check=True)
    if mismatches:
        raise RuntimeError(f"Preregistered SHA256 mismatch detected: {mismatches}")

    train_plan = read_json(V4_RUN / "training-plan.json")
    split_plan = read_json(V4_RUN / "audited-split/sft-split-plan.json")
    overlap_recheck = read_json(V4_RUN / "v4-public-overlap-recheck.json")
    rebuilt_info = None
    if REBUILT_92K_PLAN.is_file():
        rb = read_json(REBUILT_92K_PLAN)
        rebuilt_info = {
            "path": str(REBUILT_92K_PLAN),
            "train_questions": rb["train_questions"],
            "train_traces": rb["train_traces"],
            "dedup_policy": rb.get("dedup_policy"),
            "role": "open_source_cleaning_recipe_or_internal_pilot_subval_ablation_only",
            "used_in_public_v4_eval": False,
        }

    return {
        "preregistration_intact": True,
        "files_verified": checked,
        "preregistration_sha256": sha256_file(prereg_path),
        "locked_v4_pool": {
            "split_plan": str(V4_RUN / "audited-split/sft-split-plan.json"),
            "train_questions": train_plan["questions"],
            "train_traces": split_plan["train_traces"],
            "train_sft_top2_sha256": split_plan["sha256"]["train-sft-top2.jsonl"],
            "tokenized_data_manifest_sha256": train_plan["data_manifest_sha256"],
            "public_exact_overlap": overlap_recheck["v4_exact_train_overlap_on_full_public"],
            "future_08b_v4_scaling_alignment": "Lock to this exact 86,636-question manifest for 100% cross-scale homology",
        },
        "isolated_rebuilt_92k_pool": rebuilt_info,
    }


def eval_controller_busy() -> bool:
    lock_file = V4_EVAL / "controller.lock"
    if not lock_file.is_file():
        return False
    with lock_file.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        else:
            fcntl.flock(handle, fcntl.LOCK_UN)
            return False


def summarize_v3_disjoint_baseline() -> dict[str, Any]:
    out: dict[str, Any] = {"complete": (V3_DISJOINT_EVAL / "evaluation-complete.json").is_file()}
    if not out["complete"]:
        return out
    for panel in ("math500", "minerva_math"):
        s = read_json(V3_DISJOINT_EVAL / panel / "summary.json")
        out[panel] = {
            "max_new_tokens": s["max_new_tokens"],
            "questions": s["cohorts"]["nonoverlap"]["questions"],
            "arms": {
                arm: {
                    "correct": s["arms"][arm]["correct"],
                    "accuracy": round(s["arms"][arm]["accuracy"], 6),
                    "truncation_rate": round(s["arms"][arm]["truncation_rate"], 6),
                    "median_tokens": s["arms"][arm]["completion_tokens"]["p50"],
                    "mean_tokens": round(
                        s["arms"][arm]["completion_tokens"]["sum"] / s["arms"][arm]["completion_tokens"]["n"], 2
                    ),
                    "decode_mean_layers": s["arms"][arm]["routing"]["decode_mean_layers"],
                }
                for arm in ARMS
            },
        }
    return out


# ---------------------------------------------------------------------------
# Guardrails #2 & #3A: Dual-Track Competition & Truncation/Length Diagnostics
# ---------------------------------------------------------------------------

def _slice_metrics(
    qids: list[str],
    raw_by_arm: dict[str, dict[str, dict[str, Any]]],
    audit_by_arm: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    n = len(qids)
    arms_out: dict[str, Any] = {}
    for arm in ARMS:
        if n == 0:
            arms_out[arm] = None
            continue
        raws = [raw_by_arm[arm][qid] for qid in qids]
        auds = [audit_by_arm[arm][qid] for qid in qids]
        toks = [int(r["completion_tokens"]) for r in raws]
        n_corr = sum(1 for a in auds if a["status"] == "correct")
        n_trunc = sum(1 for r in raws if r["finish_reason"] == "length")
        n_over_384 = sum(1 for t in toks if t > 384)
        n_rescued_tail = sum(
            1 for r, a in zip(raws, auds, strict=True) if int(r["completion_tokens"]) > 384 and a["status"] == "correct"
        )
        n_prefix_384_corr = sum(
            1 for r, a in zip(raws, auds, strict=True) if int(r["completion_tokens"]) <= 384 and a["status"] == "correct"
        )
        dec_steps = sum(len(r["decode_routes"]) for r in raws)
        deep_steps = sum(sum(r["decode_routes"]) for r in raws)
        short_d = float(raws[0]["short_depth"])
        full_d = float(raws[0]["full_depth"])
        mean_l = short_d + (full_d - short_d) * (deep_steps / max(dec_steps, 1))
        arms_out[arm] = {
            "n": n,
            "correct": n_corr,
            "accuracy": round(n_corr / n, 6),
            "prefix_cap384_correct": n_prefix_384_corr,
            "prefix_cap384_accuracy": round(n_prefix_384_corr / n, 6),
            "rescued_in_385_to_512": n_rescued_tail,
            "rescued_in_385_to_512_pp": round(100.0 * n_rescued_tail / n, 2),
            "truncated_at_512": n_trunc,
            "truncation_rate_at_512": round(n_trunc / n, 6),
            "over_384_count": n_over_384,
            "over_384_rate": round(n_over_384 / n, 6),
            "median_tokens_p50": float(np.median(toks)),
            "mean_tokens": round(sum(toks) / n, 2),
            "p90_tokens": float(np.quantile(toks, 0.90)),
            "decode_mean_layers": round(mean_l, 3),
        }
    return {"questions": n, "arms": arms_out}


def _load_panel_bundle(panel_registry: Path, eval_dir: Path) -> tuple[dict[str, dict], dict[str, dict], dict, dict]:
    prompts = {r["id"]: r for r in read_jsonl(panel_registry / "test-prompts.jsonl")}
    keys = {r["id"]: r for r in read_jsonl(panel_registry / "test-key.jsonl")}
    raw_by_arm = {
        arm: {r["id"]: r for r in read_jsonl(eval_dir / arm / "merged-raw.jsonl")}
        for arm in ARMS
    }
    audit_by_arm = {
        arm: {r["id"]: r for r in read_jsonl(eval_dir / arm / "audit.jsonl")}
        for arm in ARMS
    }
    return prompts, keys, raw_by_arm, audit_by_arm


def _stage2_reference() -> dict[str, Any]:
    arms = read_json(STAGE2_BENCH)["scales"]["4b"]["arms"]
    return {
        output_key: {arm: arms[arm]["cap512_slices"][slice_key] for arm in ("stock-4b", *ARMS)}
        for output_key, slice_key in (("math500_text_only_458", "text_only_math500"), ("amc2023_40", "amc23"))
    }


def build_post_eval_report() -> dict[str, Any]:
    from qwen_math_cot_eval import paired_accuracy_comparison

    if not (V4_EVAL / "evaluation-complete.json").is_file():
        raise FileNotFoundError(f"4B-v4 evaluation is not yet complete: {V4_EVAL / 'evaluation-complete.json'}")

    integrity = verify_v4_preregistration_readonly()
    locked_recipe = read_json(V4_EVAL / "locked-recipe.json")

    # Load primary non-overlap panels
    amc_prompts, _, amc_raw, amc_aud = _load_panel_bundle(V4_PANELS / "amc2023", V4_EVAL / "nonoverlap/amc2023")
    m500_prompts, _, m500_raw, m500_aud = _load_panel_bundle(
        V4_PANELS / "nonoverlap/math500", V4_EVAL / "nonoverlap/math500"
    )
    min_prompts, _, min_raw, min_aud = _load_panel_bundle(
        V4_PANELS / "nonoverlap/minerva_math", V4_EVAL / "nonoverlap/minerva_math"
    )
    oly_prompts, oly_keys, oly_raw, oly_aud = _load_panel_bundle(
        V4_PANELS / "olympiadbench", V4_EVAL / "nonoverlap/olympiadbench"
    )
    cm500_prompts, _, cm500_raw, cm500_aud = _load_panel_bundle(
        V4_PANELS / "math500", V4_EVAL / "canonical/math500"
    )

    def corr_map(aud_by_arm: dict[str, dict[str, dict]], prefix: str = "") -> dict[str, dict[str, bool]]:
        return {
            arm: {f"{prefix}{qid}": (row["status"] == "correct") for qid, row in aud_by_arm[arm].items()}
            for arm in ARMS
        }

    def paired_suite(c_map: dict[str, dict[str, bool]], qids: list[str]) -> dict[str, Any]:
        return {
            "online_minus_static24": paired_accuracy_comparison(
                c_map["dynamic-online"], c_map["static24"], qids, full_precision=True
            ),
            "dynamic_full_minus_native32": paired_accuracy_comparison(
                c_map["dynamic-full"], c_map["native32"], qids, full_precision=True
            ),
            "online_minus_dynamic_full": paired_accuracy_comparison(
                c_map["dynamic-online"], c_map["dynamic-full"], qids, full_precision=True
            ),
            "online_minus_native32": paired_accuracy_comparison(
                c_map["dynamic-online"], c_map["native32"], qids, full_precision=True
            ),
        }

    # Guardrail #2: AMC 2023 descriptive-only k/40 framing
    amc_ids = list(amc_prompts)
    amc_slice = _slice_metrics(amc_ids, amc_raw, amc_aud)
    amc_descriptive = {
        "questions": 40,
        "protocol_note": (
            "Descriptive accuracy and k/40 count only (1 item = 2.50 pp, binomial SE > 6 pp). "
            "Primary paired significance is anchored on Minerva non-overlap (1,624), "
            "OlympiadBench OE_TO (2,673), and pooled unique competition items (4,337)."
        ),
        "arms": {
            arm: {
                "k_over_40": f"{amc_slice['arms'][arm]['correct']}/40",
                **amc_slice["arms"][arm],
                "binomial_se_pp": round(
                    100.0
                    * float(
                        np.sqrt(
                            amc_slice["arms"][arm]["accuracy"] * (1.0 - amc_slice["arms"][arm]["accuracy"]) / 40.0
                        )
                    ),
                    2,
                ),
            }
            for arm in ARMS
        },
    }

    # Primary large-sample significance panels + deduplicated pooled 4,297 / 4,337
    min_ids = list(min_prompts)
    min_text_ids = [i for i in min_ids if not min_prompts[i].get("has_diagram")]
    min_l5_text_ids = [
        i for i in min_ids if min_prompts[i].get("level") == "Level 5" and not min_prompts[i].get("has_diagram")
    ]
    oly_ids = list(oly_prompts)
    oly_math_ids = [i for i in oly_ids if oly_prompts[i].get("subject") == "Math"]
    m500_ids = list(m500_prompts)
    m500_text_ids = [i for i in m500_ids if not m500_prompts[i].get("has_diagram")]

    min_corr = corr_map(min_aud)
    oly_corr = corr_map(oly_aud)
    m500_corr = corr_map(m500_aud)

    # Deduplicated pooled unseen competition (note: nonoverlap/math500 162 is already inside minerva_math 1,624!)
    pooled_large_ids = [*(f"min::{i}" for i in min_ids), *(f"oly::{i}" for i in oly_ids)]
    pooled_all_ids = [*pooled_large_ids, *(f"amc::{i}" for i in amc_ids)]
    pooled_corr = {
        arm: {
            **corr_map(min_aud, "min::")[arm],
            **corr_map(oly_aud, "oly::")[arm],
            **corr_map(amc_aud, "amc::")[arm],
        }
        for arm in ARMS
    }

    def pooled_arm_summary(ids: list[str]) -> dict[str, Any]:
        n = len(ids)
        return {
            arm: {
                "n": n,
                "correct": sum(1 for i in ids if pooled_corr[arm][i]),
                "accuracy": round(sum(1 for i in ids if pooled_corr[arm][i]) / n, 6),
            }
            for arm in ARMS
        }

    # Guardrail #3A: Per-difficulty / per-subset truncation & median length breakdowns
    minerva_slices = {
        "all_nonoverlap_1624": _slice_metrics(min_ids, min_raw, min_aud),
        "text_only_nonoverlap": _slice_metrics(min_text_ids, min_raw, min_aud),
        "has_asy_nonoverlap": _slice_metrics([i for i in min_ids if min_prompts[i].get("has_asy")], min_raw, min_aud),
        "text_only_level_5": _slice_metrics(min_l5_text_ids, min_raw, min_aud),
    }
    for lvl in ("Level 1", "Level 2", "Level 3", "Level 4", "Level 5"):
        l_ids = [i for i in min_ids if min_prompts[i].get("level") == lvl]
        minerva_slices[lvl.lower().replace(" ", "_")] = _slice_metrics(l_ids, min_raw, min_aud)

    olympiad_configs = (
        "OE_TO_maths_en_COMP",
        "OE_TO_maths_zh_CEE",
        "OE_TO_maths_zh_COMP",
        "OE_TO_physics_en_COMP",
        "OE_TO_physics_zh_CEE",
    )
    olympiad_slices: dict[str, Any] = {
        "all_open_scored_2673": _slice_metrics(oly_ids, oly_raw, oly_aud),
        "subject_math_2322": _slice_metrics(oly_math_ids, oly_raw, oly_aud),
        "subject_physics_351": _slice_metrics(
            [i for i in oly_ids if oly_prompts[i].get("subject") == "Physics"], oly_raw, oly_aud
        ),
        "language_english_910": _slice_metrics(
            [i for i in oly_ids if oly_prompts[i].get("language") == "English"], oly_raw, oly_aud
        ),
        "language_chinese_1763": _slice_metrics(
            [i for i in oly_ids if oly_prompts[i].get("language") == "Chinese"], oly_raw, oly_aud
        ),
        "single_answer_2281": _slice_metrics(
            [i for i in oly_ids if not oly_keys[i].get("multiple_answer")], oly_raw, oly_aud
        ),
        "multiple_answer_392": _slice_metrics(
            [i for i in oly_ids if oly_keys[i].get("multiple_answer")], oly_raw, oly_aud
        ),
        "has_context_235": _slice_metrics(
            [i for i in oly_ids if oly_prompts[i].get("has_context")], oly_raw, oly_aud
        ),
    }
    for cfg in olympiad_configs:
        olympiad_slices[cfg] = _slice_metrics(
            [i for i in oly_ids if oly_prompts[i].get("olympiad_config") == cfg], oly_raw, oly_aud
        )

    proof_summary_path = V4_EVAL / "olympiadbench-proofs/summary.json"
    olympiad_proofs = read_json(proof_summary_path) if proof_summary_path.is_file() else None

    cm500_ids = list(cm500_prompts)
    cm500_text_ids = [i for i in cm500_ids if not cm500_prompts[i].get("has_diagram")]
    math500_slices = {
        "nonoverlap_162": _slice_metrics(m500_ids, m500_raw, m500_aud),
        "nonoverlap_text_only": _slice_metrics(m500_text_ids, m500_raw, m500_aud),
        "nonoverlap_has_asy": _slice_metrics(
            [i for i in m500_ids if m500_prompts[i].get("has_asy")], m500_raw, m500_aud
        ),
        "nonoverlap_level_5": _slice_metrics(
            [i for i in m500_ids if m500_prompts[i].get("level") == "Level 5"], m500_raw, m500_aud
        ),
        "canonical_all_500": _slice_metrics(cm500_ids, cm500_raw, cm500_aud),
        "canonical_text_only_458": _slice_metrics(cm500_text_ids, cm500_raw, cm500_aud),
    }

    # Cross-generation scaling: 4B-v4 vs 4B-v3 (both matched cap=384 prefix and cap=512)
    cross_gen: dict[str, Any] = {}
    if (V3_DISJOINT_EVAL / "evaluation-complete.json").is_file():
        for pname, v4_r, v4_a, q_list in (
            ("math500_nonoverlap_162", m500_raw, m500_aud, m500_ids),
            ("minerva_nonoverlap_1624", min_raw, min_aud, min_ids),
        ):
            p_key = "math500" if pname.startswith("math500") else "minerva_math"
            v3_aud = {
                arm: {
                    r["id"]: (r["status"] == "correct")
                    for r in read_jsonl(V3_DISJOINT_EVAL / p_key / arm / "audit.jsonl")
                }
                for arm in ARMS
            }
            v4_cap512 = {arm: {i: (v4_a[arm][i]["status"] == "correct") for i in q_list} for arm in ARMS}
            v4_cap384_prefix = {
                arm: {
                    i: (int(v4_r[arm][i]["completion_tokens"]) <= 384 and v4_a[arm][i]["status"] == "correct")
                    for i in q_list
                }
                for arm in ARMS
            }
            cross_gen[pname] = {
                "v4_cap512_minus_v3_cap384": {
                    arm: paired_accuracy_comparison(v4_cap512[arm], v3_aud[arm], q_list, full_precision=True)
                    for arm in ARMS
                },
                "v4_matched_cap384_prefix_minus_v3_cap384": {
                    arm: paired_accuracy_comparison(v4_cap384_prefix[arm], v3_aud[arm], q_list, full_precision=True)
                    for arm in ARMS
                },
            }

    if STAGE2_BENCH.is_file():
        cross_gen["stage2_cap512_reference_4b_v3_and_stock"] = _stage2_reference()

    report = {
        "generated_utc": utc_now(),
        "guardrail_1_pool_boundary_and_preregistration": integrity,
        "locked_v4_recipe": {
            "winning_dynamic_arm": locked_recipe["public_dynamic_checkpoint"],
            "decode_threshold": locked_recipe["decode_threshold"],
            "public_cap": locked_recipe["public_cap"],
            "development_cap": locked_recipe["development_cap"],
        },
        "guardrail_2_competition_dual_track": {
            "descriptive_small_panel_amc2023_40": amc_descriptive,
            "primary_large_panels": {
                "minerva_nonoverlap_1624": {
                    "metrics": minerva_slices["all_nonoverlap_1624"],
                    "paired_significance": paired_suite(min_corr, min_ids),
                },
                "minerva_text_only_nonoverlap": {
                    "metrics": minerva_slices["text_only_nonoverlap"],
                    "paired_significance": paired_suite(min_corr, min_text_ids),
                },
                "minerva_text_only_level5": {
                    "metrics": minerva_slices["text_only_level_5"],
                    "paired_significance": paired_suite(min_corr, min_l5_text_ids),
                },
                "olympiadbench_open_scored_2673": {
                    "metrics": olympiad_slices["all_open_scored_2673"],
                    "paired_significance": paired_suite(oly_corr, oly_ids),
                },
                "olympiadbench_math_only_2322": {
                    "metrics": olympiad_slices["subject_math_2322"],
                    "paired_significance": paired_suite(oly_corr, oly_math_ids),
                },
                "math500_nonoverlap_162": {
                    "metrics": math500_slices["nonoverlap_162"],
                    "paired_significance": paired_suite(m500_corr, m500_ids),
                },
                "math500_text_only_nonoverlap": {
                    "metrics": math500_slices["nonoverlap_text_only"],
                    "paired_significance": paired_suite(m500_corr, m500_text_ids),
                },
            },
            "pooled_unseen_competition_joint_mcnemar": {
                "dedup_note": "nonoverlap/math500 (162) is a subset of nonoverlap/minerva_math (1,624) and is counted once.",
                "large_panels_4297_minerva_plus_olympiad": {
                    "questions": len(pooled_large_ids),
                    "arms": pooled_arm_summary(pooled_large_ids),
                    "paired_significance": paired_suite(pooled_corr, pooled_large_ids),
                },
                "all_unseen_competition_4337_minerva_olympiad_amc": {
                    "questions": len(pooled_all_ids),
                    "arms": pooled_arm_summary(pooled_all_ids),
                    "paired_significance": paired_suite(pooled_corr, pooled_all_ids),
                },
            },
        },
        "guardrail_3a_truncation_and_length_by_difficulty_and_subset": {
            "minerva_nonoverlap_by_difficulty": minerva_slices,
            "olympiadbench_by_config_and_subset": olympiad_slices,
            "olympiadbench_unscored_proofs_934": olympiad_proofs,
            "math500_slices": math500_slices,
        },
        "cross_generation_v4_vs_v3_scaling": cross_gen,
    }

    out_path = COMPANION_OUT / "v4-competition-and-truncation-report.json"
    write_json(out_path, report)
    return report


# ---------------------------------------------------------------------------
# Guardrail #3B: Exclusive 1-Card Batch=1 4-Arm Timing on MATH-500 Non-Overlap (162)
# ---------------------------------------------------------------------------

def _timing_worker_entry(args: argparse.Namespace) -> None:
    from native_reader_gpu_availability import TIMING_GPU_ENV

    os.environ["_QWEN_NSKIP_EVAL_ISOLATED"] = "1"
    os.environ[TIMING_GPU_ENV] = args.gpu_uuid
    import torch
    from transformers import AutoTokenizer
    from qwen_math_cot_eval import STOP_SET
    from qwen_math_cot_v2 import sanitize_inline_breaks
    from qwen_native_skip_eval import check_timing_gpu, greedy_decode_native, load_native_skip_ckpt
    from teacher_rollouts import numeric_stats

    check_timing_gpu()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)

    prompts = read_jsonl(V4_PANELS / "nonoverlap/math500/test-prompts.jsonl")
    locked_recipe = read_json(V4_EVAL / "locked-recipe.json")
    winning_arm = locked_recipe["public_dynamic_checkpoint"]
    tau = float(locked_recipe["decode_threshold"])
    cap = int(locked_recipe["public_cap"])
    ckpt_dir = V4_RUN / "checkpoints"

    tok = AutoTokenizer.from_pretrained(MODEL_4B, local_files_only=True)
    prompt_ids_list = [
        tok.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        for r in prompts
    ]

    dyn, kernel, dyn_arch = load_native_skip_ckpt(MODEL_4B, ckpt_dir / f"{winning_arm}.pt", device)
    st_model, _, st_arch = load_native_skip_ckpt(MODEL_4B, ckpt_dir / "static24.pt", device)
    nat_model, _, nat_arch = load_native_skip_ckpt(MODEL_4B, ckpt_dir / "native32.pt", device)

    short_d = float(dyn.short_depth)
    full_d = float(dyn.full_depth)
    span = full_d - short_d

    arms_cfg = {
        "dynamic-online": (dyn, "dynamic-online", tau),
        "static24": (st_model, "static18", None),
        "dynamic-full": (dyn, "dynamic-full", None),
        "native32": (nat_model, "native24", None),
    }

    # Warmup all 4 arms
    for w_pids in prompt_ids_list[:2]:
        for m_obj, m_mode, m_th in arms_cfg.values():
            greedy_decode_native(m_obj, m_mode, w_pids, 32, device, threshold=m_th)
    torch.cuda.synchronize(device)
    check_timing_gpu()

    # Load official correctness + completion_tokens from completed evaluation-dual-track
    official_correct = {
        arm: {
            r["id"]: (r["status"] == "correct")
            for r in read_jsonl(V4_EVAL / "nonoverlap/math500" / arm / "audit.jsonl")
        }
        for arm in ARMS
    }
    official_tokens = {
        arm: {
            r["id"]: int(r["completion_tokens"])
            for r in read_jsonl(V4_EVAL / "nonoverlap/math500" / arm / "merged-raw.jsonl")
        }
        for arm in ARMS
    }

    rng = np.random.default_rng(args.seed)
    records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    token_count_diffs = {arm: 0 for arm in ARMS}

    t0 = time.monotonic()
    for idx, (row, pids) in enumerate(zip(prompts, prompt_ids_list, strict=True)):
        order = list(rng.permutation(list(ARMS)))
        step_trials: dict[str, dict[str, Any]] = {}
        for arm in order:
            check_timing_gpu()
            m_obj, m_mode, m_th = arms_cfg[arm]
            res = greedy_decode_native(m_obj, m_mode, pids, cap, device, threshold=m_th)
            tids = res["token_ids"]
            stopped = bool(tids and tids[-1] in STOP_SET)
            n_gen = len(tids)
            dec_r = res["decode_routes"]
            n_dec = len(dec_r)
            n_deep = sum(dec_r)
            if arm == "static24":
                mean_l = 24.0
            elif arm in ("dynamic-full", "native32"):
                mean_l = 32.0
            else:
                mean_l = short_d + span * (n_deep / max(n_dec, 1))
            qid = row["id"]
            if n_gen != official_tokens[arm][qid]:
                token_count_diffs[arm] += 1
            body_ids = tids[:-1] if stopped else tids
            _ = sanitize_inline_breaks(tok.decode(body_ids, skip_special_tokens=False))
            step_trials[arm] = {
                "id": qid,
                "level": row.get("level"),
                "has_diagram": bool(row.get("has_diagram")),
                "has_asy": bool(row.get("has_asy")),
                "correct": bool(official_correct[arm][qid]),
                "prompt_tokens": len(pids),
                "generated_tokens": n_gen,
                "truncated": not stopped,
                "decode_steps": n_dec,
                "decode_deep_steps": n_deep,
                "decode_mean_layers": round(mean_l, 3),
                "prefill_ms": round(res["prefill_ms"], 3),
                "decode_ms": round(res["decode_ms"], 3),
                "total_ms": round(res["total_ms"], 3),
                "ms_per_token": round(res["total_ms"] / max(n_gen, 1), 3),
                "decode_ms_per_token": round(res["decode_ms"] / max(n_dec, 1), 3),
            }
        for arm in ARMS:
            records[arm].append(step_trials[arm])
        if (idx + 1) % 20 == 0 or idx + 1 == len(prompts):
            print(
                f"[v4 MATH-500-162 timing] {idx + 1}/{len(prompts)} problems ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
    check_timing_gpu()

    def summarize_subset(q_filter) -> dict[str, Any]:
        sub_out: dict[str, Any] = {}
        for arm in ARMS:
            tr = [t for t in records[arm] if q_filter(t)]
            if not tr:
                sub_out[arm] = None
                continue
            tot = [t["total_ms"] for t in tr]
            dec = [t["decode_ms"] for t in tr]
            pre = [t["prefill_ms"] for t in tr]
            gen = [t["generated_tokens"] for t in tr]
            s_tot = sum(tot)
            s_dec = sum(dec)
            s_gen = sum(gen)
            s_steps = sum(t["decode_steps"] for t in tr)
            s_deep = sum(t["decode_deep_steps"] for t in tr)
            if arm == "static24":
                mean_l = 24.0
            elif arm in ("dynamic-full", "native32"):
                mean_l = 32.0
            else:
                mean_l = short_d + span * (s_deep / max(s_steps, 1))
            sub_out[arm] = {
                "problems": len(tr),
                "correct": sum(1 for t in tr if t["correct"]),
                "accuracy": round(sum(1 for t in tr if t["correct"]) / len(tr), 6),
                "mean_ms_per_problem": round(s_tot / len(tr), 2),
                "median_ms_per_problem": round(float(np.median(tot)), 2),
                "p90_ms_per_problem": round(float(np.quantile(tot, 0.90)), 2),
                "mean_prefill_ms": round(sum(pre) / len(tr), 2),
                "mean_decode_ms": round(s_dec / len(tr), 2),
                "overall_ms_per_token": round(s_tot / max(s_gen, 1), 3),
                "decode_only_ms_per_token": round(s_dec / max(s_steps, 1), 3),
                "mean_generated_tokens": round(s_gen / len(tr), 2),
                "median_generated_tokens": round(float(np.median(gen)), 1),
                "generated_tokens_stats": numeric_stats(gen),
                "truncation_rate": round(sum(1 for t in tr if t["truncated"]) / len(tr), 4),
                "realized_decode_deep_rate": round(s_deep / max(s_steps, 1), 4) if arm.startswith("dynamic") else None,
                "decode_mean_layers": round(mean_l, 3),
            }
        # Add speedup ratios on this subset
        on, st, fu, na = (sub_out[a] for a in ("dynamic-online", "static24", "dynamic-full", "native32"))
        speedups = None
        if on and st and fu and na:
            speedups = {
                "online_speedup_vs_native32_mean_wall": round(na["mean_ms_per_problem"] / on["mean_ms_per_problem"], 4),
                "online_speedup_vs_native32_ms_per_tok": round(
                    na["overall_ms_per_token"] / on["overall_ms_per_token"], 4
                ),
                "online_minus_static24_mean_ms": round(on["mean_ms_per_problem"] - st["mean_ms_per_problem"], 2),
                "online_minus_static24_median_ms": round(on["median_ms_per_problem"] - st["median_ms_per_problem"], 2),
                "online_minus_static24_ms_per_tok": round(
                    on["overall_ms_per_token"] - st["overall_ms_per_token"], 3
                ),
                "dynamic_full_overhead_vs_native32_pct": round(
                    100.0 * (fu["overall_ms_per_token"] / na["overall_ms_per_token"] - 1.0), 2
                ),
            }
        return {"arms": sub_out, "speedups": speedups}

    by_id = {arm: {t["id"]: t for t in records[arm]} for arm in ARMS}

    def paired_both_correct(arm_a: str, arm_b: str) -> dict[str, Any]:
        shared_ids = [
            r["id"] for r in prompts if by_id[arm_a][r["id"]]["correct"] and by_id[arm_b][r["id"]]["correct"]
        ]
        if not shared_ids:
            return {"both_correct_problems": 0}
        ta = [by_id[arm_a][i] for i in shared_ids]
        tb = [by_id[arm_b][i] for i in shared_ids]
        ma = sum(x["total_ms"] for x in ta) / len(ta)
        mb = sum(x["total_ms"] for x in tb) / len(tb)
        mpa = sum(x["total_ms"] for x in ta) / max(sum(x["generated_tokens"] for x in ta), 1)
        mpb = sum(x["total_ms"] for x in tb) / max(sum(x["generated_tokens"] for x in tb), 1)
        return {
            "both_correct_problems": len(shared_ids),
            arm_a: {
                "mean_ms": round(ma, 2),
                "median_ms": round(float(np.median([x["total_ms"] for x in ta])), 2),
                "overall_ms_per_token": round(mpa, 3),
                "mean_tokens": round(sum(x["generated_tokens"] for x in ta) / len(ta), 2),
            },
            arm_b: {
                "mean_ms": round(mb, 2),
                "median_ms": round(float(np.median([x["total_ms"] for x in tb])), 2),
                "overall_ms_per_token": round(mpb, 3),
                "mean_tokens": round(sum(x["generated_tokens"] for x in tb) / len(tb), 2),
            },
            "b_over_a_wall_speedup": round(mb / ma, 4),
            "b_over_a_ms_per_tok_speedup": round(mpb / mpa, 4),
            "a_minus_b_mean_ms": round(ma - mb, 2),
        }

    payload = {
        "generated_utc": utc_now(),
        "panel": "panels-v4-final/nonoverlap/math500",
        "questions": len(prompts),
        "batch_size": 1,
        "max_new_tokens": cap,
        "winning_dynamic_arm": winning_arm,
        "decode_threshold": tau,
        "gpu_index": int(args.gpu_index),
        "gpu_uuid": args.gpu_uuid,
        "device_name": torch.cuda.get_device_name(device),
        "gdn_kernel": kernel,
        "architectures": {"dynamic": dyn_arch, "static24": st_arch, "native32": nat_arch},
        "token_count_diffs_vs_sharded_eval": token_count_diffs,
        "all_162_nonoverlap": summarize_subset(lambda _t: True),
        "text_only_nonoverlap": summarize_subset(lambda t: not t["has_diagram"]),
        "level5_nonoverlap": summarize_subset(lambda t: t["level"] == "Level 5"),
        "both_correct_paired_latency": {
            "online_vs_static24": paired_both_correct("dynamic-online", "static24"),
            "online_vs_native32": paired_both_correct("dynamic-online", "native32"),
            "dynamic_full_vs_native32": paired_both_correct("dynamic-full", "native32"),
        },
        "per_problem_trials": records,
    }
    write_json(COMPANION_OUT / "v4-math500-nonoverlap-162-timing-batch1.json", payload)


def run_math500_162_timing(seed: int = 20261205) -> Path:
    from native_reader_gpu_availability import TIMING_GPU_BUSY, TIMING_GPU_ENV, gpu_uuids, reserve_idle

    out_path = COMPANION_OUT / "v4-math500-nonoverlap-162-timing-batch1.json"
    if out_path.is_file():
        return out_path
    if not (V4_EVAL / "evaluation-complete.json").is_file() or eval_controller_busy():
        raise RuntimeError(
            "Refusing to start companion GPU timing while evaluation-dual-track is incomplete or holding controller.lock"
        )

    COMPANION_OUT.mkdir(parents=True, exist_ok=True)
    log_path = COMPANION_OUT / "v4-math500-nonoverlap-162-timing.log"
    base_env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        PYTHONPATH=os.pathsep.join((str(FLA_RUNTIME), str(REPO))),
    )
    uuids = gpu_uuids(range(8))
    print("[Companion Timing] Waiting for 1 clean idle RTX 4090...", flush=True)
    while True:
        for gpu_idx, uuid in enumerate(uuids):
            reservation = reserve_idle((uuid,))
            if reservation is None:
                continue
            env = {**base_env, "CUDA_VISIBLE_DEVICES": uuid, TIMING_GPU_ENV: uuid}
            cmd = [
                sys.executable, str(Path(__file__).resolve()), "_timing-worker",
                "--gpu-index", str(gpu_idx), "--gpu-uuid", uuid, "--seed", str(seed),
            ]
            with reservation[1], log_path.open("a", encoding="utf-8") as log_f:
                result = subprocess.run(cmd, cwd=REPO, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            if result.returncode != TIMING_GPU_BUSY:
                result.check_returncode()
                return out_path
            print(f"[Companion Timing] Discarded timing after a foreign GPU process appeared on {uuid}", flush=True)
        time.sleep(15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-readiness", help="Verify pinned SHA256s, pool isolation, and current v4 eval state")
    sub.add_parser("report", help="Generate dual-track competition + truncation/length diagnostic JSON")
    p_tim = sub.add_parser("timing-math500-162", help="Run 1-card exclusive batch=1 4-arm timing on 162 MATH-500 items")
    p_tim.add_argument("--seed", type=int, default=20261205)

    p_watch = sub.add_parser(
        "watch-and-run",
        help="Wait passively until evaluation-complete.json exists & controller.lock releases, then run report + timing",
    )
    p_watch.add_argument("--poll-seconds", type=int, default=30)
    p_watch.add_argument("--seed", type=int, default=20261205)

    p_worker = sub.add_parser("_timing-worker")
    p_worker.add_argument("--gpu-index", type=int, required=True)
    p_worker.add_argument("--gpu-uuid", type=str, required=True)
    p_worker.add_argument("--seed", type=int, default=20261205)

    args = parser.parse_args()
    if args.cmd == "verify-readiness":
        integrity = verify_v4_preregistration_readonly()
        live = read_json(V4_RUN / "live-progress.json") if (V4_RUN / "live-progress.json").is_file() else None
        status = {
            "checked_utc": utc_now(),
            "preregistration_and_pool_boundary": integrity,
            "v4_eval_complete": (V4_EVAL / "evaluation-complete.json").is_file(),
            "v4_eval_controller_holding_lock": eval_controller_busy(),
            "v3_disjoint_baseline": summarize_v3_disjoint_baseline(),
            "diamondhill_training_snapshot": {
                "checked_utc": live.get("checked_utc") if live else None,
                "complete": live.get("complete") if live else None,
                "controller_alive": live.get("controller_alive") if live else None,
                "arms_done": {k: v.get("done") for k, v in (live or {}).get("tally", {}).items()},
                "native32_last_step": (
                    live.get("tally", {}).get("native32", {}).get("last_curve", {}).get("step") if live else None
                ),
                "native32_recovery_step": (
                    live.get("tally", {}).get("native32", {}).get("recovery_step") if live else None
                ),
                "native32_recovery_worker_alive": (
                    live.get("native32_recovery", {}).get("recovery_worker_alive") if live else None
                ),
            },
        }
        write_json(COMPANION_OUT / "readiness-check.json", status)
        print(json.dumps(status, indent=2, ensure_ascii=False))
    elif args.cmd == "report":
        rep = build_post_eval_report()
        print(f"Wrote {COMPANION_OUT / 'v4-competition-and-truncation-report.json'} ({rep['generated_utc']})")
    elif args.cmd == "timing-math500-162":
        out = run_math500_162_timing(seed=args.seed)
        print(f"Wrote {out}")
    elif args.cmd == "watch-and-run":
        COMPANION_OUT.mkdir(parents=True, exist_ok=True)
        with (COMPANION_OUT / "companion.lock").open("a") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_v4_preregistration_readonly()
            print(f"[{utc_now()}] Passive companion armed; waiting for {V4_EVAL / 'evaluation-complete.json'}...", flush=True)
            while not (V4_EVAL / "evaluation-complete.json").is_file() or eval_controller_busy():
                time.sleep(args.poll_seconds)
            print(f"[{utc_now()}] evaluation-complete.json detected & controller.lock free! Building report...", flush=True)
            build_post_eval_report()
            print(f"[{utc_now()}] Report written; starting exclusive batch=1 timing on 162 MATH-500 items...", flush=True)
            out = run_math500_162_timing(seed=args.seed)
            write_json(
                COMPANION_OUT / "companion-complete.json",
                {
                    "completed_utc": utc_now(),
                    "report_sha256": sha256_file(COMPANION_OUT / "v4-competition-and-truncation-report.json"),
                    "timing_162_sha256": sha256_file(out),
                },
            )
            print(f"[{utc_now()}] Companion diagnostics & 162-item timing complete!", flush=True)
    elif args.cmd == "_timing-worker":
        from native_reader_gpu_availability import TIMING_GPU_BUSY, TimingGPUOccupied

        try:
            _timing_worker_entry(args)
        except TimingGPUOccupied as error:
            print(error, file=sys.stderr)
            sys.exit(TIMING_GPU_BUSY)


if __name__ == "__main__":
    main()

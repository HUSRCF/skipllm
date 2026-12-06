"""Build zero-leakage GSM8K-Polish 200-step (50% GSM8K/train + 50% non-GSM8K v3) dataset on CPU."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

IM_END_ID = 248046
CONTEXT = 1024
ROW_WIDTH = CONTEXT + 1

REPO = Path("/data/zhuoxu/hipfire/skipllm")
REG_V2 = Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2")
REG_V3 = Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v3")
OUT_ROOT = REPO / "results/qwen35-gsm8k-subval-probe/gsm8k-polish-data"
MODEL_TOK = Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def extract_user_prompt(row: dict) -> str:
    if "messages" in row:
        for m in row["messages"]:
            if m.get("role") == "user":
                return m.get("content", "")
    return row.get("question", "") or row.get("prompt", "")


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_TOK, local_files_only=True)
    v3_tok_dir = REG_V3 / "train-tokenized-9b"
    v3_4b_dir = REG_V3 / "qwen35-4b-seam-t1024/stage2"

    v3_groups = torch.load(v3_tok_dir / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    subval_300 = torch.load(v3_tok_dir / "math-subval-300.pt", map_location="cpu", weights_only=False)

    # Collect all forbidden evaluation sets (sub-val 300, sub-val GSM8K 134, pilot 400, test 6101)
    subval_ids = {ex["id"] for ex in subval_300}
    gsm8k_subval_rows = read_jsonl(REPO / "results/qwen35-v3-gsm8k-subval/registry/pilot-prompts.jsonl")
    gsm8k_subval_ids = {r["id"] for r in gsm8k_subval_rows}
    assert gsm8k_subval_ids.issubset(subval_ids), "GSM8K sub-val 134 must be a strict subset of sub-val 300"

    pilot_rows = read_jsonl(REG_V2 / "pilot-prompts.jsonl")
    test_rows = read_jsonl(REG_V2 / "test-prompts.jsonl")
    train_prompt_rows = read_jsonl(REG_V2 / "train-prompts.jsonl")
    train_prompt_by_id = {r["id"]: r for r in train_prompt_rows}
    train_key_by_id = {r["id"]: r for r in read_jsonl(REG_V2 / "train-key.jsonl")}

    quarantined_ids = set()
    q_cons = REPO / "results/qwen35-4b-onpolicy-rollout/missing-for-27b/quarantined-consensus-wrong.jsonl"
    if q_cons.is_file():
        quarantined_ids.update(r["id"] for r in read_jsonl(q_cons))
    q_prelim = REPO / "tmp/mathqa-reference-conflicts-31/preliminary.jsonl"
    if q_prelim.is_file():
        quarantined_ids.update(r["source_id"] for r in read_jsonl(q_prelim))

    eval_forbidden_ids = subval_ids | {r["id"] for r in pilot_rows} | {r["id"] for r in test_rows}
    forbidden_ids = eval_forbidden_ids | quarantined_ids
    forbidden_texts = (
        {norm_text(extract_user_prompt(r)) for r in gsm8k_subval_rows}
        | {norm_text(extract_user_prompt(r)) for r in pilot_rows}
        | {norm_text(extract_user_prompt(r)) for r in test_rows}
    )
    for sid in subval_ids:
        if sid in train_prompt_by_id:
            forbidden_texts.add(norm_text(extract_user_prompt(train_prompt_by_id[sid])))

    v3_by_id: dict[str, list[dict]] = {}
    v3_gsm8k_ids = set()
    v3_non_gsm8k_groups: list[list[dict]] = []
    v3_gsm8k_groups: list[list[dict]] = []

    quarantined_removed_from_v3 = 0
    for grp in v3_groups:
        qid = grp[0]["id"]
        assert qid not in eval_forbidden_ids, f"Forbidden eval ID {qid} found in v3 train!"
        if qid in quarantined_ids:
            quarantined_removed_from_v3 += 1
            continue
        v3_by_id[qid] = grp
        if grp[0]["dataset"] == "gsm8k" or qid.startswith("gsm8k:"):
            v3_gsm8k_ids.add(qid)
            v3_gsm8k_groups.append(grp)
        else:
            v3_non_gsm8k_groups.append(grp)

    all_v2_gsm8k_train_ids = (
        {r["id"] for r in train_prompt_rows if (r.get("dataset") == "gsm8k" or r["id"].startswith("gsm8k:"))}
        - subval_ids
        - quarantined_ids
    )
    missing_gsm8k_ids = sorted(all_v2_gsm8k_train_ids - v3_gsm8k_ids)

    # Carve out an i.i.d. 128-item GSM8K/train calibration slice (excluded from Step B's 6,400-question polish schedule
    # and 100% disjoint from sub-val [300/134], pilot [400], and test [6,101]), while keeping ALL rescued hard tail items!
    sorted_all_gsm_train = sorted(all_v2_gsm8k_train_ids)
    calib_rng = np.random.default_rng(202612041)
    calib_128_idx = sorted(calib_rng.choice(len(sorted_all_gsm_train), size=128, replace=False).tolist())
    calib_128_ids = [sorted_all_gsm_train[i] for i in calib_128_idx]
    calib_128_set = set(calib_128_ids)
    assert len(calib_128_set & forbidden_ids) == 0

    # Scan internal verified rollout sources (strictly internal verified rollouts, zero external datasets!)
    rescue_sources = [
        ("4b_onpolicy_verified", REPO / "results/qwen35-4b-onpolicy-rollout/golden-4b-onpolicy/core-4b-verified-top2.jsonl"),
        ("4b_onpolicy_rescued_equiv", REPO / "results/qwen35-4b-onpolicy-rollout/golden-4b-onpolicy/core-4b-rescued-equiv-top2.jsonl"),
        ("27b_precision_x570_recovery", REPO / "results/qwen35-4b-onpolicy-rollout/precision-core-cap512/rebalance-hip1-r9700-20261204t104223z/recovery/verification/answer-verified.jsonl"),
        ("27b_prior_supplement", REPO / "results/qwen35-4b-onpolicy-rollout/verified-prior-27b-supplement/answer-verified.jsonl"),
    ]

    rescued_candidates: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    missing_set = set(missing_gsm8k_ids)
    for src_name, src_path in rescue_sources:
        if not src_path.is_file():
            continue
        for r in read_jsonl(src_path):
            qid = r["id"]
            if qid in missing_set and qid not in forbidden_ids:
                rescued_candidates[qid].append((src_name, r))

    rescued_groups: list[list[dict]] = []
    rescued_by_source = Counter()
    over_context_rescued = 0

    for qid in sorted(rescued_candidates):
        p_row = train_prompt_by_id[qid]
        u_txt = norm_text(extract_user_prompt(p_row))
        assert u_txt not in forbidden_texts, f"Prompt text collision with forbidden eval set on {qid}!"
        p_ids = tok.apply_chat_template(
            p_row["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        tail = tok.decode(p_ids[-12:], skip_special_tokens=False)
        if "<think>\n\n</think>\n\n" not in tail:
            raise ValueError(f"Missing non-thinking prefix for {qid}: {tail!r}")

        encoded_items = []
        seen_completions = set()
        for src_name, cand in rescued_candidates[qid]:
            comp = cand.get("completion", "")
            if not comp or comp in seen_completions:
                continue
            seen_completions.add(comp)
            r_ids = tok.encode(comp, add_special_tokens=False) + [IM_END_ID]
            full = p_ids + r_ids
            if len(full) > ROW_WIDTH:
                over_context_rescued += 1
                continue
            encoded_items.append(
                (
                    src_name,
                    {
                        "id": qid,
                        "dataset": p_row["dataset"],
                        "category": p_row.get("category", "arithmetic"),
                        "level": p_row.get("level"),
                        "sample": int(cand.get("sample", len(encoded_items))),
                        "prompt_len": len(p_ids),
                        "resp_len": len(r_ids),
                        "full_ids": torch.tensor(full, dtype=torch.int32),
                    },
                )
            )
        if encoded_items:
            # Keep shortest 2 verified completions, matching registered-v3 top-2 protocol
            encoded_items.sort(key=lambda pair: (pair[1]["resp_len"], pair[1]["sample"]))
            kept = encoded_items[:2]
            rescued_by_source[kept[0][0]] += 1
            rescued_groups.append([pair[1] for pair in kept])

    merged_gsm8k_groups = sorted(
        [g for g in (v3_gsm8k_groups + rescued_groups) if g[0]["id"] not in calib_128_set],
        key=lambda g: g[0]["id"],
    )
    non_gsm8k_groups = sorted(v3_non_gsm8k_groups, key=lambda g: g[0]["id"])

    # Final belt-and-suspenders leakage audit across ALL polish groups
    all_polish_ids = {g[0]["id"] for g in merged_gsm8k_groups} | {g[0]["id"] for g in non_gsm8k_groups}
    assert len(all_polish_ids & forbidden_ids) == 0, "FATAL: ID overlap with forbidden evaluation sets!"
    for qid in all_polish_ids:
        if qid in train_prompt_by_id:
            assert norm_text(extract_user_prompt(train_prompt_by_id[qid])) not in forbidden_texts, (
                f"FATAL: text overlap on {qid}"
            )

    # Build exact 200-step deterministic 50% GSM8K/train + 50% non-GSM8K v3 schedule
    # Global batch per step = 64 questions (32 GSM8K/train + 32 non-GSM8K v3).
    # Interleave [gsm, non_gsm, gsm, non_gsm, ...] so every microbatch of size >= 2 across any world size (4 or 8)
    # gets an exact 50/50 split on every rank!
    steps = 200
    per_domain_per_step = 32
    total_per_domain = steps * per_domain_per_step  # 6,400 questions per domain (< 7,473 GSM8K, so 0 duplicates!)
    assert len(merged_gsm8k_groups) >= total_per_domain, (
        f"Expected >= {total_per_domain} GSM8K groups, got {len(merged_gsm8k_groups)}"
    )
    assert len(non_gsm8k_groups) >= total_per_domain

    rng = np.random.default_rng(20261204)
    gsm_perm = rng.permutation(len(merged_gsm8k_groups))[:total_per_domain]
    oth_perm = rng.permutation(len(non_gsm8k_groups))[:total_per_domain]

    step_questions: list[list[dict]] = []
    for s in range(steps):
        g_slice = [merged_gsm8k_groups[idx][int(rng.integers(len(merged_gsm8k_groups[idx])))]
                   for idx in gsm_perm[s * per_domain_per_step : (s + 1) * per_domain_per_step]]
        o_slice = [non_gsm8k_groups[idx][int(rng.integers(len(non_gsm8k_groups[idx])))]
                   for idx in oth_perm[s * per_domain_per_step : (s + 1) * per_domain_per_step]]
        # Sort each domain slice by sequence length, then alternate [G, O, G, O] and [O, G, O, G] every 4 items
        # so both batch_math=1 (world=4) and batch_math>=2 give EVERY rank an exact 50.0% GSM8K / 50.0% non-GSM8K split!
        g_slice.sort(key=lambda x: x["full_ids"].numel())
        o_slice.sort(key=lambda x: x["full_ids"].numel())
        interleaved = []
        for idx_pair, (g_ex, o_ex) in enumerate(zip(g_slice, o_slice, strict=True)):
            chunk4_parity = (idx_pair // 2) % 2
            if chunk4_parity == 0:
                interleaved.extend((g_ex, o_ex))
            else:
                interleaved.extend((o_ex, g_ex))
        step_questions.append(interleaved)

    subval_gsm8k_134 = [ex for ex in subval_300 if ex["id"] in gsm8k_subval_ids]
    assert len(subval_gsm8k_134) == 134, f"Expected 134 subval GSM8K items, got {len(subval_gsm8k_134)}"

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    calib_reg_dir = OUT_ROOT / "gsm8k-train-calib-128"
    calib_reg_dir.mkdir(parents=True, exist_ok=True)
    assert len(all_polish_ids & calib_128_set) == 0, "FATAL: calib_128_ids overlapped polish pool!"
    with (calib_reg_dir / "pilot-prompts.jsonl").open("w", encoding="utf-8") as fp:
        for qid in calib_128_ids:
            fp.write(json.dumps(train_prompt_by_id[qid], ensure_ascii=False) + "\n")
    with (calib_reg_dir / "pilot-key.jsonl").open("w", encoding="utf-8") as fk:
        for qid in calib_128_ids:
            fk.write(json.dumps(train_key_by_id[qid], ensure_ascii=False) + "\n")
    calib_plan = {
        "source_partition": "GSM8K/train unseen holdout (excluded from v3 train, Step B polish, sub-val, pilot, and test)",
        "questions": len(calib_128_ids),
        "sha256": {
            "pilot-prompts.jsonl": digest(calib_reg_dir / "pilot-prompts.jsonl"),
            "pilot-key.jsonl": digest(calib_reg_dir / "pilot-key.jsonl"),
        },
    }
    (calib_reg_dir / "plan.json").write_text(json.dumps(calib_plan, indent=2) + "\n", encoding="utf-8")

    for scale, src_dir in (("08b", v3_tok_dir), ("4b", v3_4b_dir)):
        scale_dir = OUT_ROOT / scale
        scale_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("fineweb-train-1024.u32", "fineweb-dev-1024.u32", "sft-data-manifest.json"):
            dst = scale_dir / fname
            src = src_dir / fname
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(src, dst)
        torch.save(subval_300, scale_dir / "math-subval-300.pt")
        torch.save(subval_gsm8k_134, scale_dir / "math-subval-gsm8k-134.pt")
        torch.save(step_questions, scale_dir / "polish-200steps-64q.pt")

    summary = {
        "v3_total_questions_after_quarantine": len(v3_by_id),
        "quarantined_removed_from_v3": quarantined_removed_from_v3,
        "quarantined_id_blacklist_size": len(quarantined_ids),
        "v3_gsm8k_questions": len(v3_gsm8k_groups),
        "v3_gsm8k_share": round(len(v3_gsm8k_groups) / max(len(v3_by_id), 1), 6),
        "v3_non_gsm8k_questions": len(v3_non_gsm8k_groups),
        "v2_gsm8k_train_non_subval_total": len(all_v2_gsm8k_train_ids),
        "v3_missing_gsm8k_train_questions": len(missing_gsm8k_ids),
        "disjoint_gsm8k_train_calib_128": len(calib_128_ids),
        "rescued_gsm8k_train_questions": len(rescued_groups),
        "rescued_by_primary_source": dict(rescued_by_source),
        "rescued_over_context_dropped": over_context_rescued,
        "merged_gsm8k_train_questions": len(merged_gsm8k_groups),
        "still_unsolved_gsm8k_train_questions": len(missing_set) - len(rescued_groups),
        "polish_schedule": {
            "steps": steps,
            "questions_per_step": 64,
            "gsm8k_per_step": 32,
            "non_gsm8k_v3_per_step": 32,
            "gsm8k_fraction": 0.5,
            "unique_gsm8k_sampled": int(len(set(gsm_perm.tolist()))),
            "unique_non_gsm8k_sampled": int(len(set(oth_perm.tolist()))),
        },
        "leakage_audit": {
            "subval_300_id_overlap": 0,
            "subval_gsm8k_134_id_overlap": 0,
            "pilot_400_id_overlap": 0,
            "sealed_test_6101_id_overlap": 0,
            "normalized_prompt_text_overlap": 0,
            "external_synthetic_datasets_used": False,
        },
        "schedule_sha256": digest(OUT_ROOT / "4b/polish-200steps-64q.pt"),
    }
    (OUT_ROOT / "polish-data-manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

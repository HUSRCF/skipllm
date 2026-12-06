"""Read-only Priority 1 Audit:
1. Bug #1/#16: Offline unified re-scoring of sealed test (6,101 x 8), pilot (400 x 8), sub-val GSM8K (134 x 8) + flip audit.
2. Bug #7: Corrected token-role & strict first_rhs_number vs copied_final_number audit across test, pilot, and sub-val GSM8K.
3. Bug #5: Holdout decontamination verification on the actual v3 replay banks (0.8B 8,192 rows & 4B 7,864 rows).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import signal
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from qwen_4b_onpolicy_rollout import verify_equiv_rescue
from qwen_math_cot_eval import paired_accuracy_comparison
from qwen_math_cot_v2 import (
    CONTROLS,
    FINAL,
    install_latex_parser,
    normalize,
    read_jsonl,
    verify_math,
)
from qwen_math_cot_v3 import verify_answer
from qwen_math_cot_v3_expand import Holdouts, grams8
from qwen_native_skip_eval import geometry_level_slices, summarize_native_routing_roles

REPO = Path("/data/zhuoxu/hipfire/skipllm")
DATA_ROOT = Path("/data/zhuoxu/datasets/skipllm-math-cot")
REG_V2 = DATA_ROOT / "registered-v2"
REG_V3 = DATA_ROOT / "registered-v3"
GSM8K_SUBVAL_REG = REPO / "results/qwen35-v3-gsm8k-subval/registry"
OUT_DIR = REPO / "results/qwen35-v3-priority1-audit"
MODEL_TOK = Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _worker_init() -> None:
    install_latex_parser()


def _score_single_item(task: tuple[str, str, str, str | None, str, str]) -> tuple[str, str, str | None, str | None]:
    """(qid, old_status, finish_reason, final_ans, gold, q_text) -> (qid, new_status, rule_tag, final_ans)"""
    qid, old_status, finish_reason, raw_text, gold, q_text = task

    def _on_alarm(*_):
        raise TimeoutError

    old_h = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        if finish_reason == "length":
            return qid, "truncated", None, None
        if finish_reason not in ("eos", "stop"):
            return qid, "incomplete", None, None
        if CONTROLS.search(raw_text):
            return qid, "chat_control_in_completion", None, None
        body, _, last = raw_text.strip().rpartition("\n")
        m = FINAL.fullmatch(last.strip())
        if not m or not body.strip() or "####" in body:
            return qid, "invalid_final_line", None, None
        pred = m.group(1).strip()

        signal.alarm(2)
        try:
            r_v2 = verify_math(pred, gold, question=q_text)
            if r_v2 is True:
                return qid, "answer_verified", "v2_fixed_core", pred
            if r_v2 is False:
                # Also check if 4B rescue / v3 handles dual-form gold keys or clock times that v2 returned False on
                r_v3 = verify_answer(pred, gold, q_text, strict=False)
                if r_v3 is True:
                    return qid, "answer_verified", "v3_structured_equiv", pred
                ok_res, r_name = verify_equiv_rescue(pred, gold, q_text)
                if ok_res:
                    return qid, "answer_verified", f"4b_rescue:{r_name}", pred
                return qid, "wrong_answer", None, pred
            # r_v2 is None
            r_v3 = verify_answer(pred, gold, q_text, strict=False)
            if r_v3 is True:
                return qid, "answer_verified", "v3_structured_equiv", pred
            ok_res, r_name = verify_equiv_rescue(pred, gold, q_text)
            if ok_res:
                return qid, "answer_verified", f"4b_rescue:{r_name}", pred
            if r_v3 is False:
                return qid, "wrong_answer", None, pred
            return qid, "review_final_answer", None, pred
        except TimeoutError:
            return qid, "review_final_answer", "timeout", pred
        finally:
            signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, old_h)


def load_arm_raw_rows(mode_dir: Path, expected_count: int) -> list[dict]:
    raw_file = mode_dir / "raw.jsonl"
    if raw_file.is_file():
        rows = read_jsonl(raw_file)
        if len(rows) == expected_count:
            return rows
    shard_dirs = sorted(
        mode_dir.glob("shard-*-of-*"),
        key=lambda p: int(p.name.split("-")[1]),
    )
    merged = []
    for sd in shard_dirs:
        merged.extend(read_jsonl(sd / "raw.jsonl"))
    if len(merged) != expected_count:
        raise ValueError(f"Expected {expected_count} raw rows in {mode_dir}, got {len(merged)}")
    return merged


def build_slice_defs(partition: str) -> dict:
    s = {
        "all": lambda r: True,
        "gsm8k": lambda r: r["dataset"] == "gsm8k",
        "qwen_reserved_263": lambda r: bool(r.get("qwen_reserved_263")),
        "math": lambda r: r["dataset"] == "math",
        "mathqa": lambda r: r["dataset"] == "mathqa",
        "math/Level 1": lambda r: r["dataset"] == "math" and r.get("level") == "Level 1",
        "math/Level 2": lambda r: r["dataset"] == "math" and r.get("level") == "Level 2",
        "math/Level 3": lambda r: r["dataset"] == "math" and r.get("level") == "Level 3",
        "math/Level 4": lambda r: r["dataset"] == "math" and r.get("level") == "Level 4",
        "math/Level 5": lambda r: r["dataset"] == "math" and r.get("level") == "Level 5",
        "math/algebra": lambda r: r["dataset"] == "math" and r["category"] == "algebra",
        "math/geometry": lambda r: r["dataset"] == "math" and r["category"] == "geometry",
        "mathqa/geometry": lambda r: r["dataset"] == "mathqa" and r["category"] == "geometry",
        "mathqa/physics": lambda r: r["dataset"] == "mathqa" and r["category"] == "physics",
        "mathqa/general": lambda r: r["dataset"] == "mathqa" and r["category"] == "general",
        "mathqa/gain": lambda r: r["dataset"] == "mathqa" and r["category"] == "gain",
        "all_geometry": lambda r: r["category"] == "geometry",
    }
    if partition == "test":
        s.update(geometry_level_slices())
    return s


def rescore_panel(
    panel_name: str,
    data_dir: Path,
    partition: str,
    scale_arm_dirs: dict[str, dict[str, Path]],
    pool: mp.Pool,
) -> tuple[dict, list[dict]]:
    prompts = read_jsonl(data_dir / f"{partition}-prompts.jsonl")
    keys = {r["id"]: r["answer"] for r in read_jsonl(data_dir / f"{partition}-key.jsonl")}
    prompt_by_id = {r["id"]: r for r in prompts}
    slice_defs = build_slice_defs(partition)
    n_expected = len(prompts)

    panel_out = {"panel": panel_name, "questions": n_expected, "scales": {}}
    all_flips: list[dict] = []

    for scale, arms in scale_arm_dirs.items():
        old_cmaps = {}
        new_cmaps = {}
        arm_summaries = {}

        for arm_name, mdir in arms.items():
            old_audit = {r["id"]: r for r in read_jsonl(mdir / "audit.jsonl")}
            raw_rows = load_arm_raw_rows(mdir, n_expected)

            tasks = [
                (
                    r["id"],
                    old_audit[r["id"]]["status"],
                    r.get("finish_reason", ""),
                    r["text"],
                    keys[r["id"]],
                    prompt_by_id[r["id"]]["messages"][0]["content"],
                )
                for r in raw_rows
            ]
            results = pool.map(_score_single_item, tasks, chunksize=64)

            old_cm = {}
            new_cm = {}
            rule_counts = Counter()
            old_status_counts = Counter()
            new_status_counts = Counter()
            true_to_false = []

            for qid, new_st, rule_tag, pred in results:
                old_st = old_audit[qid]["status"]
                old_ok = old_st in ("answer_verified", "duplicate_correct_trace")
                new_ok = new_st == "answer_verified"
                old_cm[qid] = old_ok
                new_cm[qid] = new_ok
                old_status_counts[old_st] += 1
                new_status_counts[new_st] += 1
                if not old_ok and new_ok:
                    rule_counts[f"{old_st}->{rule_tag}"] += 1
                    all_flips.append(
                        {
                            "panel": panel_name,
                            "scale": scale,
                            "arm": arm_name,
                            "direction": "false_to_true",
                            "id": qid,
                            "dataset": prompt_by_id[qid]["dataset"],
                            "old_status": old_st,
                            "new_status": new_st,
                            "rule": rule_tag,
                            "gold": keys[qid],
                            "pred": pred,
                        }
                    )
                elif old_ok and not new_ok:
                    true_to_false.append(
                        {
                            "panel": panel_name,
                            "scale": scale,
                            "arm": arm_name,
                            "direction": "true_to_false",
                            "id": qid,
                            "old_status": old_st,
                            "new_status": new_st,
                            "gold": keys[qid],
                            "pred": pred,
                        }
                    )
                    all_flips.extend(true_to_false[-1:])

            old_cmaps[arm_name] = old_cm
            new_cmaps[arm_name] = new_cm

            slices_cmp = {}
            for sname, pred_fn in slice_defs.items():
                s_ids = [r["id"] for r in prompts if pred_fn(r)]
                if not s_ids:
                    continue
                o_c = sum(old_cm[i] for i in s_ids)
                n_c = sum(new_cm[i] for i in s_ids)
                slices_cmp[sname] = {
                    "count": len(s_ids),
                    "old_correct": o_c,
                    "old_acc": round(o_c / len(s_ids), 4),
                    "new_correct": n_c,
                    "new_acc": round(n_c / len(s_ids), 4),
                    "delta_correct": n_c - o_c,
                    "delta_pp": round((n_c - o_c) * 100.0 / len(s_ids), 2),
                }

            arm_summaries[arm_name] = {
                "old_correct": slices_cmp["all"]["old_correct"],
                "old_acc": slices_cmp["all"]["old_acc"],
                "new_correct": slices_cmp["all"]["new_correct"],
                "new_acc": slices_cmp["all"]["new_acc"],
                "delta_correct": slices_cmp["all"]["delta_correct"],
                "delta_pp": slices_cmp["all"]["delta_pp"],
                "true_to_false_count": len(true_to_false),
                "flip_rules": dict(rule_counts),
                "old_status_counts": dict(old_status_counts),
                "new_status_counts": dict(new_status_counts),
                "slices": slices_cmp,
            }

        # Key paired comparisons (candidate FIRST, baseline SECOND -> diff_b_minus_a = candidate - baseline!)
        st_name = "static24" if "static24" in arms else "static18"
        nat_name = "native32" if "native32" in arms else "native24"
        pairs = [
            (f"dynamic-online_vs_{st_name}", "dynamic-online", st_name),
            (f"dynamic-full_vs_{nat_name}", "dynamic-full", nat_name),
            ("dynamic-online_vs_dynamic-full", "dynamic-online", "dynamic-full"),
            (f"dynamic-full_vs_{st_name}", "dynamic-full", st_name),
        ]
        paired_out = {}
        candidate_slices = (
            "all", "gsm8k", "qwen_reserved_263", "math", "mathqa", "math/Level 1", "math/Level 2",
            "math/Level 3", "math/Level 4", "math/Level 5", "all_geometry",
        )
        key_slices = [key for key in candidate_slices if any(slice_defs[key](row) for row in prompts)]
        for label, cand, base in pairs:
            if cand not in new_cmaps or base not in new_cmaps:
                continue
            paired_out[label] = {}
            for sname in key_slices:
                s_ids = [r["id"] for r in prompts if slice_defs[sname](r)]
                paired_out[label][sname] = {
                    "old": paired_accuracy_comparison(old_cmaps[cand], old_cmaps[base], s_ids, full_precision=True),
                    "new": paired_accuracy_comparison(new_cmaps[cand], new_cmaps[base], s_ids, full_precision=True),
                }

        # Check consensus review_final_answer rescued across all 4 arms
        old_st_maps = {a: {r["id"]: r["status"] for r in read_jsonl(arms[a] / "audit.jsonl")} for a in arms}
        q_ids_all = [r["id"] for r in prompts]
        all4_old_review_ids = [
            qid for qid in q_ids_all if all(old_st_maps[a][qid] == "review_final_answer" for a in arms)
        ]
        rescued_from_all4_review = sum(
            any(new_cmaps[a][qid] for a in arms) for qid in all4_old_review_ids
        )
        rescued_all4_correct = sum(
            all(new_cmaps[a][qid] for a in arms) for qid in all4_old_review_ids
        )
        panel_out["scales"][scale] = {
            "arms": arm_summaries,
            "consensus_review_audit": {
                "all4_old_review_final_answer": len(all4_old_review_ids),
                "rescued_at_least_one_arm_correct": rescued_from_all4_review,
                "rescued_all_4_arms_correct": rescued_all4_correct,
            },
            "paired_comparisons": paired_out,
        }

    return panel_out, all_flips


def audit_token_roles(tok) -> dict:
    targets = {
        "test_6101_08b_online": (REPO / "results/qwen35-v3-registered-v2-final-test/08b/dynamic-online", 6101, 15, 24),
        "test_6101_4b_online": (REPO / "results/qwen35-v3-registered-v2-final-test/4b/dynamic-online", 6101, 20, 32),
        "pilot_400_08b_online": (REPO / "results/qwen35-08b-v3-endgame/eval-pilot/cot-warmup-online-subval", 400, 15, 24),
        "pilot_400_4b_online": (REPO / "results/qwen35-4b-v3-seam-20261204t055845z/eval-pilot/dynamic-online", 400, 20, 32),
        "gsm8k_subval_134_08b_online": (REPO / "results/qwen35-v3-gsm8k-subval/08b/dynamic-online", 134, 15, 24),
        "gsm8k_subval_134_4b_online": (REPO / "results/qwen35-v3-gsm8k-subval/4b/dynamic-online", 134, 20, 32),
    }
    out = {}
    for name, (mdir, n_exp, sd, fd) in targets.items():
        old_rep = json.loads((mdir / "mode-report.json").read_text())
        raw_rows = load_arm_raw_rows(mdir, n_exp)
        corrected = summarize_native_routing_roles(tok, raw_rows, short_depth=sd, full_depth=fd, first_numeric=True)
        out[name] = {
            "old_routing_summary": old_rep.get("routing"),
            "corrected_routing_summary": corrected,
        }
    return out


def audit_v3_replay_banks(tok) -> dict:
    sft_splits_dir = REG_V3 / "train-reserve/sft-splits-9b"
    holdouts = Holdouts(DATA_ROOT, sft_splits_dir)
    # Build normalized full held-out stems (len >= 35 chars) to test verbatim stem containment
    heldout_full_stems = []
    for ver, part in (("registered-v1", "pilot"), ("registered-v2", "pilot"), ("registered-v2", "test")):
        for r in read_jsonl(DATA_ROOT / ver / f"{part}-prompts.jsonl"):
            q = r["messages"][0]["content"].rsplit("\nSolution:", 1)[0]
            if ver == "registered-v1" and r["dataset"] == "mathqa":
                q = re.split(r"\nA\)\s", q, maxsplit=1)[0]
            nq = normalize(q)
            if len(nq) >= 35:
                heldout_full_stems.append((f"{ver}/{part}:{r['id']}", nq))
    for r in read_jsonl(sft_splits_dir / "subval-300.jsonl"):
        nq = normalize(r["messages"][0]["content"].rsplit("\nSolution:", 1)[0])
        if len(nq) >= 35:
            heldout_full_stems.append((f"subval:{r['id']}", nq))

    banks = {
        "08b_v3_train_8192": REG_V3 / "train-tokenized-9b",
        "4b_v3_stage2_7864": REG_V3 / "qwen35-4b-seam-t1024/stage2",
    }
    out = {"protected_panels": holdouts.panels, "banks": {}}
    for label, bdir in banks.items():
        manifest = json.loads((bdir / "sft-data-manifest.json").read_text())
        rw = manifest["row_width"]
        fm_rows = (manifest.get("replay_sources") or {}).get("finemath-4plus", 0)
        bank_res = {}
        for split_name, fname, n_rows in (
            ("train", "fineweb-train-1024.u32", manifest["fineweb_train_rows"]),
            ("dev", "fineweb-dev-1024.u32", manifest["fineweb_dev_rows"]),
        ):
            arr = np.memmap(bdir / fname, dtype="<u4", mode="r", shape=(n_rows, rw))
            hits = []
            reason_counts = Counter()
            source_counts = Counter()
            verbatim_stem_hits = []
            for idx in range(0, n_rows, 256):
                batch_ids = [row.tolist() for row in arr[idx : min(idx + 256, n_rows)]]
                texts = tok.batch_decode(batch_ids, skip_special_tokens=True)
                for off, txt in enumerate(texts):
                    ridx = idx + off
                    reason = holdouts.overlap(txt)
                    if reason is not None:
                        src_bucket = (
                            "finemath-4plus"
                            if (split_name == "train" and ridx < fm_rows)
                            else ("fineweb-edu" if split_name == "train" else "dev")
                        )
                        reason_counts[reason] += 1
                        source_counts[src_bucket] += 1
                        matched_grams = [" ".join(g) for g in sorted(set(grams8(txt)) & holdouts.grams)]
                        ntxt = normalize(txt)
                        contained = [sid for sid, st in heldout_full_stems if st in ntxt]
                        if contained:
                            verbatim_stem_hits.append({"row_index": ridx, "matched_ids": contained})
                        hits.append(
                            {
                                "row_index": ridx,
                                "source": src_bucket,
                                "reason": reason,
                                "matched_8grams_count": len(matched_grams),
                                "matched_8grams": matched_grams[:8],
                                "verbatim_stem_contained": contained,
                                "snippet": txt[:240],
                            }
                        )
            bank_res[split_name] = {
                "rows_checked": n_rows,
                "overlap_hits_count": len(hits),
                "by_reason": dict(reason_counts),
                "by_source": dict(source_counts),
                "verbatim_heldout_stem_contained_count": len(verbatim_stem_hits),
                "verbatim_heldout_stem_hits": verbatim_stem_hits,
                "hits": hits,
            }
        out["banks"][label] = {
            "replay_sources": manifest.get("replay_sources"),
            "results": bank_res,
        }
    return out


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_TOK, local_files_only=True)

    test_dirs = {
        "08b": {
            a: REPO / f"results/qwen35-v3-registered-v2-final-test/08b/{a}"
            for a in ("dynamic-online", "static18", "dynamic-full", "native24")
        },
        "4b": {
            a: REPO / f"results/qwen35-v3-registered-v2-final-test/4b/{a}"
            for a in ("dynamic-online", "static24", "dynamic-full", "native32")
        },
    }
    pilot_dirs = {
        "08b": {
            "dynamic-online": REPO / "results/qwen35-08b-v3-endgame/eval-pilot/cot-warmup-online-subval",
            "static18": REPO / "results/qwen35-08b-v3-endgame/eval-pilot/static18",
            "dynamic-full": REPO / "results/qwen35-08b-v3-endgame/eval-pilot/cot-warmup-full",
            "native24": REPO / "results/qwen35-08b-v3-endgame/eval-pilot/native24",
        },
        "4b": {
            a: REPO / f"results/qwen35-4b-v3-seam-20261204t055845z/eval-pilot/{a}"
            for a in ("dynamic-online", "static24", "dynamic-full", "native32")
        },
    }
    gsm8k_subval_dirs = {
        "08b": {
            a: REPO / f"results/qwen35-v3-gsm8k-subval/08b/{a}"
            for a in ("dynamic-online", "static18", "dynamic-full", "native24")
        },
        "4b": {
            a: REPO / f"results/qwen35-v3-gsm8k-subval/4b/{a}"
            for a in ("dynamic-online", "static24", "dynamic-full", "native32")
        },
    }

    with mp.Pool(processes=16, initializer=_worker_init) as pool:
        test_res, test_flips = rescore_panel("registered-v2/test", REG_V2, "test", test_dirs, pool)
        pilot_res, pilot_flips = rescore_panel("registered-v2/pilot", REG_V2, "pilot", pilot_dirs, pool)
        gsm_res, gsm_flips = rescore_panel("sub-val/gsm8k-134", GSM8K_SUBVAL_REG, "pilot", gsm8k_subval_dirs, pool)

    write_json(OUT_DIR / "rescore-test-8arms.json", test_res)
    write_json(OUT_DIR / "rescore-pilot-8arms.json", pilot_res)
    write_json(OUT_DIR / "rescore-gsm8k-subval-8arms.json", gsm_res)
    write_jsonl(OUT_DIR / "all-flipped-cases.jsonl", test_flips + pilot_flips + gsm_flips)

    role_res = audit_token_roles(tok)
    write_json(OUT_DIR / "token-roles-reaudit.json", role_res)

    replay_res = audit_v3_replay_banks(tok)
    write_json(OUT_DIR / "replay-bank-decontamination-audit.json", replay_res)

    # Print concise digest
    digest_summary = {
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "test_6101": {
            s: {
                a: {
                    "old": f"{d['old_acc']*100:.2f}% ({d['old_correct']})",
                    "new": f"{d['new_acc']*100:.2f}% ({d['new_correct']})",
                    "delta_pp": d["delta_pp"],
                    "true_to_false": d["true_to_false_count"],
                    "flip_rules": d["flip_rules"],
                }
                for a, d in test_res["scales"][s]["arms"].items()
            }
            for s in ("08b", "4b")
        },
        "test_consensus_review": {s: test_res["scales"][s]["consensus_review_audit"] for s in ("08b", "4b")},
        "pilot_400": {
            s: {
                a: {
                    "old": f"{d['old_acc']*100:.2f}% ({d['old_correct']})",
                    "new": f"{d['new_acc']*100:.2f}% ({d['new_correct']})",
                    "delta_pp": d["delta_pp"],
                    "true_to_false": d["true_to_false_count"],
                }
                for a, d in pilot_res["scales"][s]["arms"].items()
            }
            for s in ("08b", "4b")
        },
        "gsm8k_subval_134": {
            s: {
                a: {
                    "old": f"{d['old_acc']*100:.2f}% ({d['old_correct']})",
                    "new": f"{d['new_acc']*100:.2f}% ({d['new_correct']})",
                    "delta_pp": d["delta_pp"],
                    "true_to_false": d["true_to_false_count"],
                }
                for a, d in gsm_res["scales"][s]["arms"].items()
            }
            for s in ("08b", "4b")
        },
        "replay_overlap": {
            k: {
                sp: {
                    "hits": v["results"][sp]["overlap_hits_count"],
                    "by_source": v["results"][sp]["by_source"],
                    "by_reason": v["results"][sp]["by_reason"],
                    "verbatim_stem_contained": v["results"][sp]["verbatim_heldout_stem_contained_count"],
                }
                for sp in ("train", "dev")
            }
            for k, v in replay_res["banks"].items()
        },
    }
    print(json.dumps(digest_summary, indent=2))


if __name__ == "__main__":
    main()

"""4x TP=1 Qwen3.5-4B compact on-policy rollout (n=4, cap=384, presence_penalty=0.0) + funnel screening for 27B."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from experiment import write_json
from qwen_math_cot_rollout import STOP_TOKEN_IDS, build_messages, reserve_cards
from qwen_math_cot_v2 import (
    CONTROLS,
    FINAL,
    install_latex_parser,
    normalize,
    numeric_value,
    read_jsonl,
    sanitize_inline_breaks,
    verify_math,
)
from qwen_math_cot_v3 import (
    ALTERNATIVE,
    NEW_ALTERNATIVE_LINE,
    SELF_CORRECTION,
    check_trace,
    format_answer,
    has_same_set,
    load_plan,
    question,
    reference_conflicts,
    sealed_rows,
    split_components,
    verify_answer,
)
from teacher_rollouts import digest, numeric_stats, write_jsonl


CAP_4B = 384
STUDENT_CONTEXT = 1024


def prepare_pool(a):
    v2_plan = load_plan(a.v2_dir / "plan.json")
    v2_train = sealed_rows(a.v2_dir, v2_plan, "train-prompts.jsonl")
    v2_keys = {r["id"]: r for r in sealed_rows(a.v2_dir, v2_plan, "train-key.jsonl")}

    v3_plan = load_plan(a.v3_dir / "plan.json")
    v3_prompts = sealed_rows(a.v3_dir, v3_plan, "rollout-prompts.jsonl")
    v3_keys = {r["id"]: r for r in sealed_rows(a.v3_dir, v3_plan, "rollout-key.jsonl")}

    exp_dir = a.v3_dir / "train-expansion"
    exp_plan = load_plan(exp_dir / "plan.json")
    exp_prompts = sealed_rows(exp_dir, exp_plan, "rollout-prompts.jsonl")[: a.expansion_limit]
    exp_keys = {r["id"]: r for r in sealed_rows(exp_dir, exp_plan, "rollout-key.jsonl")}

    core_prompts, core_keys = [], []
    seen_ids = set()
    for r in v2_train:
        seen_ids.add(r["id"])
        core_prompts.append({**r, "funnel_pool": "registered_v2_train"})
        core_keys.append(v2_keys[r["id"]])

    l5_count = 0
    for r in v3_prompts:
        if r.get("v3_pool") != "math_level_5":
            continue
        if r["id"] in seen_ids:
            raise ValueError(f"Duplicate ID {r['id']} between v2 train and v3 MATH L5")
        seen_ids.add(r["id"])
        core_prompts.append({**r, "funnel_pool": "math_level_5"})
        core_keys.append(v3_keys[r["id"]])
        l5_count += 1

    funnel_exp_prompts, funnel_exp_keys = [], []
    for r in exp_prompts:
        if r["id"] in seen_ids:
            continue
        seen_ids.add(r["id"])
        funnel_exp_prompts.append({**r, "funnel_pool": "numina_expansion"})
        funnel_exp_keys.append(exp_keys[r["id"]])

    a.out.mkdir(parents=True, exist_ok=True)
    files = {
        "core-prompts.jsonl": core_prompts,
        "core-key.jsonl": core_keys,
        "expansion-prompts.jsonl": funnel_exp_prompts,
        "expansion-key.jsonl": funnel_exp_keys,
    }
    shas = {}
    for fname, rows in files.items():
        fpath = a.out / fname
        write_jsonl(fpath, rows)
        shas[fname] = digest(fpath)

    meta = {
        "version": "qwen35-4b-onpolicy-v3",
        "model": str(a.model.resolve()),
        "core_counts": {
            "total": len(core_prompts),
            "registered_v2_train": len(v2_train),
            "math_level_5": l5_count,
        },
        "expansion_funnel_count": len(funnel_exp_prompts),
        "sampling": {
            "core_samples_per_question": 4,
            "expansion_initial_samples": 2,
            "expansion_max_samples": 4,
            "max_new_tokens": CAP_4B,
            "temperature": 0.7,
            "top_p": 0.95,
            "presence_penalty": 0.0,
            "enable_thinking": False,
            "student_context": STUDENT_CONTEXT,
        },
        "source_plan_sha256": {
            "registered_v2": digest(a.v2_dir / "plan.json"),
            "registered_v3": digest(a.v3_dir / "plan.json"),
            "registered_v3_expansion": digest(exp_dir / "plan.json"),
        },
        "sha256": shas,
    }
    write_json(a.out / "plan.json", meta)
    print(json.dumps(meta, indent=2), flush=True)


def _sample_vllm(llm, tok, rows, prompt_ids_list, n_draws, sample_offset, origin):
    from vllm import SamplingParams

    params = []
    for row in rows:
        seed = int.from_bytes(hashlib.sha256(f"4090_4b:{row['id']}:{sample_offset}".encode()).digest()[:4], "big") >> 1
        params.append(
            SamplingParams(
                n=n_draws,
                temperature=0.7,
                top_p=0.95,
                presence_penalty=0.0,
                seed=seed,
                max_tokens=CAP_4B,
                stop_token_ids=list(STOP_TOKEN_IDS),
                skip_special_tokens=False,
                include_stop_str_in_output=False,
            )
        )
    vllm_prompts = [{"prompt_token_ids": ids} for ids in prompt_ids_list]
    outputs = llm.generate(vllm_prompts, params, use_tqdm=False)
    generated = []
    for row, out in zip(rows, outputs, strict=True):
        for comp in out.outputs:
            seq = list(comp.token_ids)
            body = seq[:-1] if comp.finish_reason == "stop" and seq and seq[-1] in STOP_TOKEN_IDS else seq
            generated.append(
                {
                    "id": row["id"],
                    "sample": sample_offset + comp.index,
                    "text": sanitize_inline_breaks(tok.decode(body, skip_special_tokens=False)),
                    "completion_tokens": len(seq),
                    "finish_reason": comp.finish_reason,
                    "origin": origin,
                    "generation_cap": CAP_4B,
                }
            )
    return generated


def _quick_score_batch(generated, rows, keys, tok):
    by_id = {r["id"]: r for r in rows}
    p_lens = {}
    statuses = Counter()
    solved_ids = set()
    for r in generated:
        qid = r["id"]
        pr = by_id[qid]
        signal.alarm(2)
        try:
            st, comp = check_trace(r, question(pr), keys[qid]["answer"], strict=False)
        except TimeoutError:
            st, comp = "review_timeout", None
        finally:
            signal.alarm(0)
        if comp and r["completion_tokens"] > CAP_4B:
            st, comp = "over_384", None
        if comp:
            if qid not in p_lens:
                p_lens[qid] = len(
                    tok.apply_chat_template(
                        pr["messages"],
                        tokenize=True,
                        return_dict=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            c_len = len(tok.encode(comp, add_special_tokens=False)) + 1
            if p_lens[qid] + c_len > STUDENT_CONTEXT:
                st = "over_student_context"
            else:
                solved_ids.add(qid)
        statuses[st] += 1
    return solved_ids, statuses


def run_worker(a):
    plan = load_plan(a.pool_dir / "plan.json")
    core_all = sealed_rows(a.pool_dir, plan, "core-prompts.jsonl")
    core_keys = {r["id"]: r for r in sealed_rows(a.pool_dir, plan, "core-key.jsonl")}
    exp_all = sealed_rows(a.pool_dir, plan, "expansion-prompts.jsonl")
    exp_keys = {r["id"]: r for r in sealed_rows(a.pool_dir, plan, "expansion-key.jsonl")}

    core_shard = core_all[a.shard_index :: a.num_shards]
    exp_shard = exp_all[a.shard_index :: a.num_shards]

    shard_dir = a.out / f"shard-{a.shard_index}-of-{a.num_shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    with (shard_dir / "worker.lock").open("a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (shard_dir / "complete.json").is_file():
            print(f"[shard {a.shard_index}/{a.num_shards}] already complete", flush=True)
            return

        indices, uuids, leases = reserve_cards(1, a.devices)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(indices)
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

        try:
            from transformers import AutoTokenizer
            from vllm import LLM

            def _on_alarm(*_):
                raise TimeoutError

            install_latex_parser()
            prev_sig = signal.signal(signal.SIGALRM, _on_alarm)
            tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
            print(
                f"[shard {a.shard_index}/{a.num_shards}] GPU={indices[0]} ({uuids[0]}): "
                f"core={len(core_shard)}, expansion={len(exp_shard)}",
                flush=True,
            )
            llm = LLM(
                model=str(a.model),
                tensor_parallel_size=1,
                dtype="bfloat16",
                max_model_len=2048,
                gpu_memory_utilization=0.86,
                limit_mm_per_prompt={"image": 0, "video": 0},
                trust_remote_code=False,
            )

            summary = {}
            for stage_name, rows, keys, full_four in (
                ("core", core_shard, core_keys, True),
                ("expansion", exp_shard, exp_keys, False),
            ):
                st_dir = shard_dir / stage_name
                st_dir.mkdir(parents=True, exist_ok=True)
                totals = Counter()
                for start in range(0, len(rows), a.batch_questions):
                    batch = rows[start : start + a.batch_questions]
                    dest = st_dir / f"batch-{start:06d}.jsonl"
                    meta_f = dest.with_suffix(".meta.json")
                    t0 = time.monotonic()
                    if dest.is_file() and meta_f.is_file():
                        rec = json.loads(meta_f.read_text())
                        if digest(dest) == rec["raw_sha256"] and rec["questions"] == len(batch):
                            totals.update({k: rec[k] for k in ("questions", "solved", "samples", "tokens")})
                            continue

                    pids = [
                        tok.apply_chat_template(
                            build_messages(r, "compact"),
                            tokenize=True,
                            add_generation_prompt=True,
                            enable_thinking=False,
                            return_dict=False,
                        )
                        for r in batch
                    ]
                    if any(len(ids) + CAP_4B > 2048 or "<think>\n\n</think>\n\n" not in tok.decode(ids[-12:]) for ids in pids):
                        raise ValueError(f"Invalid prompt template or oversized sequence in {stage_name} batch {start}")

                    if full_four:
                        sampled = _sample_vllm(llm, tok, batch, pids, 4, 0, "qwen35_4b_onpolicy_cap384")
                        solved, st_counts = _quick_score_batch(sampled, batch, keys, tok)
                    else:
                        sampled = _sample_vllm(llm, tok, batch, pids, 2, 0, "qwen35_4b_onpolicy_cap384")
                        solved_n2, _ = _quick_score_batch(sampled, batch, keys, tok)
                        retry_idx = [i for i, r in enumerate(batch) if r["id"] not in solved_n2]
                        if retry_idx:
                            sampled.extend(
                                _sample_vllm(
                                    llm,
                                    tok,
                                    [batch[i] for i in retry_idx],
                                    [pids[i] for i in retry_idx],
                                    2,
                                    2,
                                    "qwen35_4b_onpolicy_cap384",
                                )
                            )
                        solved, st_counts = _quick_score_batch(sampled, batch, keys, tok)

                    write_jsonl(dest, sampled)
                    rec = {
                        "questions": len(batch),
                        "solved": len(solved),
                        "samples": len(sampled),
                        "tokens": sum(x["completion_tokens"] for x in sampled),
                        "statuses": dict(st_counts),
                        "wall_sec": round(time.monotonic() - t0, 2),
                        "raw_sha256": digest(dest),
                    }
                    write_json(meta_f, rec)
                    totals.update({k: rec[k] for k in ("questions", "solved", "samples", "tokens")})
                    print(
                        f"[shard {a.shard_index} {stage_name}] { totals['questions'] }/{ len(rows) } "
                        f"solved={ totals['solved'] } ({ round(totals['solved']/max(totals['questions'],1),4) }) "
                        f"batch_sec={ rec['wall_sec'] }",
                        flush=True,
                    )
                summary[stage_name] = dict(totals)

            write_json(shard_dir / "complete.json", summary)
            signal.signal(signal.SIGALRM, prev_sig)
        finally:
            for ls in leases:
                ls.close()


def reference_quarantine_ids(rollout_dir):
    sources = (
        (rollout_dir / "missing-for-27b/quarantined-consensus-wrong.jsonl", "id"),
        (Path(__file__).resolve().parent / "tmp/mathqa-reference-conflicts-31/preliminary.jsonl", "source_id"),
    )
    return {row[key] for path, key in sources if path.is_file() for row in read_jsonl(path)}


def assemble_funnel(a):
    from transformers import AutoTokenizer

    def _on_alarm(*_):
        raise TimeoutError

    install_latex_parser()
    prev_sig = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        plan = load_plan(a.pool_dir / "plan.json")
        core_prompts = {r["id"]: r for r in sealed_rows(a.pool_dir, plan, "core-prompts.jsonl")}
        core_keys = {r["id"]: r for r in sealed_rows(a.pool_dir, plan, "core-key.jsonl")}
        exp_prompts = {r["id"]: r for r in sealed_rows(a.pool_dir, plan, "expansion-prompts.jsonl")}
        exp_keys = {r["id"]: r for r in sealed_rows(a.pool_dir, plan, "expansion-key.jsonl")}

        # Load legacy 9B v2 audit for paired comparison & dual-model MathQA poison detection
        v2_legacy_by_id = defaultdict(list)
        for r in read_jsonl(a.v2_rollout_dir / "audit.jsonl"):
            v2_legacy_by_id[r["id"]].append(r)
        v2_9b_verified_by_id = defaultdict(list)
        for r in read_jsonl(a.v2_rollout_dir / "answer-verified.jsonl"):
            v2_9b_verified_by_id[r["id"]].append(r)

        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)

        def collect_stage(stage_name, prompts_map, keys_map):
            raw_by_id = defaultdict(list)
            for s_idx in range(a.num_shards):
                st_dir = a.rollout_dir / f"shard-{s_idx}-of-{a.num_shards}" / stage_name
                for bf in sorted(st_dir.glob("batch-*.jsonl")):
                    for r in read_jsonl(bf):
                        raw_by_id[r["id"]].append(r)
            if set(raw_by_id.keys()) != set(prompts_map.keys()):
                missing = len(set(prompts_map.keys()) - set(raw_by_id.keys()))
                raise ValueError(f"Stage {stage_name} missing {missing} questions in raw rollout")

            verified_top2 = []
            pass_counts = {}
            status_by_id = {}
            tok_lens_kept = []
            overall_statuses = Counter()

            for qid, p_row in prompts_map.items():
                samples = sorted(raw_by_id[qid], key=lambda x: x["sample"])
                p_len = len(
                    tok.apply_chat_template(
                        p_row["messages"],
                        tokenize=True,
                        return_dict=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
                q_Prompt_str = question(p_row)
                gold_ans = keys_map[qid]["answer"]
                valid_for_q = []
                seen_norm = set()
                n_pass_raw = 0
                q_sts = []

                for s in samples:
                    signal.alarm(2)
                    try:
                        st, comp = check_trace(s, q_Prompt_str, gold_ans, strict=False)
                    except TimeoutError:
                        st, comp = "review_timeout", None
                    finally:
                        signal.alarm(0)

                    if comp and s["completion_tokens"] > CAP_4B:
                        st, comp = "over_384", None
                    if comp:
                        c_toks = len(tok.encode(comp, add_special_tokens=False)) + 1
                        if p_len + c_toks > STUDENT_CONTEXT:
                            st, comp = "over_student_context", None
                        else:
                            n_pass_raw += 1
                            norm_body = normalize(comp)
                            if norm_body not in seen_norm:
                                seen_norm.add(norm_body)
                                valid_for_q.append((c_toks, s["sample"], comp))
                            else:
                                st = "duplicate_correct_trace"
                    overall_statuses[st] += 1
                    q_sts.append(st)

                pass_counts[qid] = n_pass_raw
                status_by_id[qid] = q_sts
                valid_for_q.sort(key=lambda x: (x[0], x[1]))
                kept = valid_for_q[:2]
                w = round(1.0 / len(kept), 6) if kept else 0.0
                for c_toks, s_i, comp in kept:
                    tok_lens_kept.append(c_toks)
                    verified_top2.append(
                        {
                            "id": qid,
                            "dataset": p_row["dataset"],
                            "category": p_row["category"],
                            "level": p_row.get("level"),
                            "funnel_pool": p_row["funnel_pool"],
                            "sample": s_i,
                            "messages": p_row["messages"],
                            "completion": comp,
                            "completion_tokens": c_toks,
                            "pass_count_of_4": n_pass_raw,
                            "kept_for_question": len(kept),
                            "question_weight": w,
                            "origin": "qwen35_4b_onpolicy_cap384",
                        }
                    )
            return raw_by_id, verified_top2, pass_counts, status_by_id, tok_lens_kept, overall_statuses

        core_raw, core_top2, core_passes, core_sts, core_lens, core_st_cnt = collect_stage(
            "core", core_prompts, core_keys
        )
        exp_raw, exp_top2, exp_passes, exp_sts, exp_lens, exp_st_cnt = collect_stage(
            "expansion", exp_prompts, exp_keys
        )

        # Dual-model (9B 4/4 + 4B 4/4) consensus poison detection on v2 unsolved items + 27B queue split
        quarantined_rows = []
        core_0of4_prompts, core_0of4_keys = [], []
        core_1of4_prompts, core_1of4_keys = [], []
        v2_9b_fallback_top2 = []

        v2_paired = Counter()
        by_stratum = defaultdict(lambda: Counter())

        for qid, p_row in core_prompts.items():
            n_ok = core_passes[qid]
            pool = p_row["funnel_pool"]
            stratum = f"{pool}/{p_row['dataset']}/{p_row.get('level', p_row['category'])}"
            by_stratum[stratum]["questions"] += 1
            if n_ok > 0:
                by_stratum[stratum]["solved_4b"] += 1
            if n_ok >= 2:
                by_stratum[stratum]["solved_2plus_4b"] += 1

            if pool == "registered_v2_train":
                ok_9b = len(v2_9b_verified_by_id[qid]) > 0
                ok_4b = n_ok > 0
                if ok_4b and ok_9b:
                    v2_paired["both_4b_and_9b"] += 1
                elif ok_4b and not ok_9b:
                    v2_paired["only_4b"] += 1
                elif not ok_4b and ok_9b:
                    v2_paired["only_9b"] += 1
                    # Keep 9B fallback in a separate supplement file for ablation
                    kept_9b = sorted(
                        v2_9b_verified_by_id[qid],
                        key=lambda x: (x.get("completion_tokens", 999), x["sample"]),
                    )[:2]
                    w9 = round(1.0 / len(kept_9b), 6)
                    for item in kept_9b:
                        v2_9b_fallback_top2.append({**item, "question_weight": w9, "origin": "v2_9b_offpolicy_fallback"})
                else:
                    v2_paired["neither_4b_nor_9b"] += 1

            if n_ok == 0:
                sts = core_sts[qid]
                is_poison = False
                if pool == "registered_v2_train" and qid in v2_legacy_by_id:
                    leg = v2_legacy_by_id[qid]
                    if all(x["status"] == "wrong_answer" for x in leg):
                        if reference_conflicts(core_raw[qid], leg, question(p_row), core_keys[qid]["answer"]):
                            is_poison = True
                if is_poison:
                    quarantined_rows.append(
                        {
                            "id": qid,
                            "dataset": p_row["dataset"],
                            "category": p_row["category"],
                            "gold_answer": core_keys[qid]["answer"],
                            "reason": "9b_4of4_and_4b_4of4_same_non_gold_consensus",
                        }
                    )
                else:
                    fail_tag = (
                        "all_truncated_384"
                        if all(s == "truncated" for s in sts)
                        else "partial_truncated"
                        if "truncated" in sts
                        else "review_final_answer"
                        if "review_final_answer" in sts
                        else "unsolved_other"
                    )
                    core_0of4_prompts.append({**p_row, "4b_failure_bucket": fail_tag})
                    core_0of4_keys.append(core_keys[qid])
            elif n_ok == 1:
                core_1of4_prompts.append({**p_row, "4b_pass_count": 1})
                core_1of4_keys.append(core_keys[qid])

        exp_27b_prompts, exp_27b_keys = [], []
        for qid, p_row in exp_prompts.items():
            n_ok = exp_passes[qid]
            if n_ok <= 1:
                exp_27b_prompts.append({**p_row, "4b_pass_count": n_ok})
                exp_27b_keys.append(exp_keys[qid])

        gold_dir = a.rollout_dir / "golden-4b-onpolicy"
        miss_dir = a.rollout_dir / "missing-for-27b"
        gold_dir.mkdir(parents=True, exist_ok=True)
        miss_dir.mkdir(parents=True, exist_ok=True)

        out_files = {
            gold_dir / "core-4b-verified-top2.jsonl": core_top2,
            gold_dir / "expansion-4b-verified-top2.jsonl": exp_top2,
            gold_dir / "v2-only9b-fallback-supplement.jsonl": v2_9b_fallback_top2,
            miss_dir / "quarantined-consensus-wrong.jsonl": quarantined_rows,
            miss_dir / "core-unsolved-0of4-prompts.jsonl": core_0of4_prompts,
            miss_dir / "core-unsolved-0of4-key.jsonl": core_0of4_keys,
            miss_dir / "core-fragile-1of4-prompts.jsonl": core_1of4_prompts,
            miss_dir / "core-fragile-1of4-key.jsonl": core_1of4_keys,
            miss_dir / "expansion-for-27b-prompts.jsonl": exp_27b_prompts,
            miss_dir / "expansion-for-27b-key.jsonl": exp_27b_keys,
        }
        blocked = reference_quarantine_ids(a.rollout_dir) | {row["id"] for row in quarantined_rows}
        shas = {}
        for fpath, rows in out_files.items():
            if fpath.name != "quarantined-consensus-wrong.jsonl":
                rows[:] = [row for row in rows if row["id"] not in blocked]
            write_jsonl(fpath, rows)
            shas[str(fpath.relative_to(a.rollout_dir))] = digest(fpath)

        core_solved_q = sum(1 for v in core_passes.values() if v > 0)
        v2_solved_q = sum(1 for qid, v in core_passes.items() if core_prompts[qid]["funnel_pool"] == "registered_v2_train" and v > 0)
        l5_solved_q = sum(1 for qid, v in core_passes.items() if core_prompts[qid]["funnel_pool"] == "math_level_5" and v > 0)
        exp_solved_q = sum(1 for v in exp_passes.values() if v > 0)
        exp_2plus_q = sum(1 for v in exp_passes.values() if v >= 2)

        report = {
            "core_summary": {
                "total_questions": len(core_prompts),
                "solved_questions_4b": core_solved_q,
                "solve_rate_4b": round(core_solved_q / len(core_prompts), 4),
                "registered_v2_train": {
                    "questions": 18124,
                    "solved_4b": v2_solved_q,
                    "solve_rate_4b": round(v2_solved_q / 18124, 4),
                    "paired_vs_v2_9b": dict(v2_paired),
                },
                "math_level_5": {
                    "questions": len(core_prompts) - 18124,
                    "solved_4b": l5_solved_q,
                    "solve_rate_4b": round(l5_solved_q / max(len(core_prompts) - 18124, 1), 4),
                },
                "kept_onpolicy_traces": len(core_top2),
                "kept_completion_tokens": numeric_stats(core_lens) if core_lens else {},
                "sample_statuses": dict(core_st_cnt),
                "by_stratum": {k: dict(v) for k, v in sorted(by_stratum.items())},
            },
            "expansion_funnel_summary": {
                "total_questions": len(exp_prompts),
                "solved_any_4b": exp_solved_q,
                "solve_rate_any_4b": round(exp_solved_q / max(len(exp_prompts), 1), 4),
                "solved_confident_2plus_4b": exp_2plus_q,
                "saved_from_27b_fraction": round(exp_2plus_q / max(len(exp_prompts), 1), 4),
                "routed_to_27b_0or1of4": len(exp_27b_prompts),
                "kept_onpolicy_traces": len(exp_top2),
                "kept_completion_tokens": numeric_stats(exp_lens) if exp_lens else {},
                "sample_statuses": dict(exp_st_cnt),
            },
            "queues_for_27b_cap512": {
                "quarantined_consensus_wrong_excluded": len(quarantined_rows),
                "core_unsolved_0of4": len(core_0of4_prompts),
                "core_unsolved_0of4_by_bucket": dict(Counter(r["4b_failure_bucket"] for r in core_0of4_prompts)),
                "core_fragile_1of4": len(core_1of4_prompts),
                "expansion_0or1of4": len(exp_27b_prompts),
            },
            "sha256": shas,
        }
        write_json(a.rollout_dir / "funnel-summary.json", report)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        signal.signal(signal.SIGALRM, prev_sig)


def run_launch(a):
    num_shards = len(a.devices)
    procs = []
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        for s_idx, dev in enumerate(a.devices):
            log_path = a.out / f"worker-shard-{s_idx}-gpu-{dev}.log"
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "worker",
                "--pool-dir",
                str(a.pool_dir),
                "--model",
                str(a.model),
                "--out",
                str(a.out),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(num_shards),
                "--batch-questions",
                str(a.batch_questions),
                "--devices",
                str(dev),
            ]
            fh = log_path.open("a", encoding="utf-8")
            pr = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
            procs.append((s_idx, dev, pr, fh, log_path))
            print(f"[launch-4b] Spawned shard {s_idx}/{num_shards} on GPU {dev} (log={log_path})", flush=True)

        while True:
            alive = [x for x in procs if x[2].poll() is None]
            if not alive:
                break
            time.sleep(15)

        for s_idx, dev, pr, fh, log_path in procs:
            fh.close()
            if pr.returncode != 0:
                raise RuntimeError(f"4B rollout shard {s_idx} on GPU {dev} failed (rc={pr.returncode}); see {log_path}")
    finally:
        for _, _, pr, fh, _ in procs:
            if pr.poll() is None:
                pr.terminate()
            if not fh.closed:
                fh.close()

    assemble_funnel(
        argparse.Namespace(
            pool_dir=a.pool_dir,
            rollout_dir=a.out,
            v2_rollout_dir=a.v2_rollout_dir,
            model=a.model,
            num_shards=num_shards,
        )
    )


_BASE_WORDS = {
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_NUM_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def _unwrap_text_box(s: str) -> str:
    s = s.strip().strip("$").strip().removesuffix(".").strip()
    m = re.fullmatch(r"\\(?:text|mathrm|mbox)\{([^{}]+)\}", s)
    return m.group(1).strip() if m else s


def _canonicalize_latex_shorthand(s: str) -> str:
    out = s.strip().strip("$").strip().removesuffix(".").strip()
    out = out.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    out = out.replace(r"\!", "")
    prev = None
    while prev != out:
        prev = out
        out = re.sub(r"(\d)(?:\{,\}|,)(\d{3})(?!\d)", r"\1\2", out)
    out = re.sub(r"^\\\$\s*", "", out)
    out = re.sub(
        r"\s*(?:\\\s*)?\\(?:text|mathrm|mbox)\{\s*(?:USD|hours?|minutes?|days?|meters?|seconds?)\s*\}\.?$",
        "",
        out,
        flags=re.I,
    )
    out = re.sub(r"\\sqrt\s*([0-9A-Za-z])(?![0-9A-Za-z{])", r"\\sqrt{\1}", out)
    out = re.sub(r"\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])(?![0-9A-Za-z])", r"\\frac{\1}{\2}", out)
    out = re.sub(r"\\frac\s*(\{[^{}]+\})\s*([0-9A-Za-z])(?![0-9A-Za-z])", r"\\frac\1{\2}", out)
    out = re.sub(r"\\frac\s*([0-9A-Za-z])\s*(\{[^{}]+\})", r"\\frac{\1}\2", out)
    return out.strip()


def _prompt_mentions_base(prompt: str, base_str: str) -> bool:
    words_for_base = [w for w, d in _BASE_WORDS.items() if d == base_str]
    alts = [re.escape(base_str), *[re.escape(w) for w in words_for_base]]
    pat = rf"\bbase[-\s]+(?:\$?\{{?(?:{'|'.join(alts)})\}}?\$?)\b"
    return bool(re.search(pat, prompt, flags=re.I))


def _check_scalar_pmatrix_equal(pred: str, gold: str, prompt: str) -> bool:
    def _parse_scaled_pmatrix(expr: str):
        expr = expr.strip().removesuffix(".").strip()
        m = re.fullmatch(
            r"(.*?)\s*\\begin\{pmatrix\}(.*?)\\end\{pmatrix\}",
            expr,
            flags=re.S,
        )
        if not m:
            return None
        scalar_str = m.group(1).strip() or "1"
        body = m.group(2).strip()
        rows = [[c.strip() for c in r.split("&")] for r in re.split(r"\\\\", body) if r.strip()]
        return scalar_str, rows

    pa = _parse_scaled_pmatrix(pred)
    gb = _parse_scaled_pmatrix(gold)
    if not pa or not gb:
        return False
    sa, ra = pa
    sb, rb = gb
    if len(ra) != len(rb) or any(len(x) != len(y) for x, y in zip(ra, rb)):
        return False
    for row_a, row_b in zip(ra, rb):
        for ca, cb in zip(row_a, row_b):
            lhs = ca if sa == "1" else f"({sa})*({ca})"
            rhs = cb if sb == "1" else f"({sb})*({cb})"
            if verify_math(lhs, rhs, prompt) is not True:
                return False
    return True


def verify_equiv_rescue(pred: str, gold: str, prompt: str):
    """Strict, zero-false-positive equivalence rules for 4B review_final_answer rescue.
    Returns (True, rule_name) when mathematically/canonically equivalent, else (False, None).
    """
    # 1. Canonicalize harmless LaTeX shorthand (\sqrt5, \frac1b, 20,\!000, 335{,}670, \$23,000, trailing unit)
    ca = _canonicalize_latex_shorthand(pred)
    cb = _canonicalize_latex_shorthand(gold)
    if (ca, cb) != (pred, gold) and verify_answer(ca, cb, prompt, strict=False) is True:
        return True, "latex_shorthand_or_thousands_unit"

    # 2. Dual-form gold key (e.g. '0.56 = 56\%' or '\$\dfrac23 \approx \$0.67')
    for sep in (r"\approx", "="):
        if sep in gold and not re.search(r"[a-zA-Z]", _canonicalize_latex_shorthand(gold).replace(r"\frac", "").replace(r"\approx", "")):
            rhs_gold = _canonicalize_latex_shorthand(gold.split(sep)[-1])
            if verify_answer(ca, rhs_gold, prompt, strict=False) is True:
                return True, "dual_form_gold_key"

    # 3. Choice letter or text-wrapped comma list or number word
    ua = _unwrap_text_box(pred)
    ub = _unwrap_text_box(gold)
    ma = re.fullmatch(r"\(?([A-Z])\)?", ua)
    mb = re.fullmatch(r"\(?([A-Z])\)?", ub)
    if ma and mb and ma.group(1) == mb.group(1):
        return True, "option_letter_wrapper"
    if ub.lower() in _NUM_WORDS and ua == _NUM_WORDS[ub.lower()]:
        return True, "number_word_box"
    if "," in ub and (r"\text" in gold or r"\mbox" in gold or r"\mathrm" in gold):
        toks_a = [t.strip() for t in ua.split(",") if t.strip()]
        toks_b = [t.strip() for t in ub.split(",") if t.strip()]
        if len(toks_a) == len(toks_b) >= 2:
            if all(len(t) == 1 and t.isalpha() for t in toks_b):
                if toks_a == toks_b:
                    return True, "multi_choice_letter_list"
            elif [t.casefold() for t in toks_a] == [t.casefold() for t in toks_b]:
                return True, "text_comma_list"

    # 4. Explicit base subscript omitted when prompt explicitly requests that base (or base 10)
    gb_sub = re.fullmatch(r"\\?(?:text\{)?([0-9A-Fa-f]+)\}?_(?:\{([0-9]+)\}|([0-9]+))", format_answer(gold))
    if gb_sub:
        digits_g = gb_sub.group(1)
        base_g = gb_sub.group(2) or gb_sub.group(3)
        if ua == digits_g and (base_g == "10" or _prompt_mentions_base(prompt, base_g)):
            return True, "explicit_base_subscript"

    # 5. Multi-value solution list ('-2 \text{ or } -12', '2, 3, \text{ and } 4', '-71, -27, -11, 9')
    if re.search(
        r"\b(?:possible values|all solutions|all values|separated by commas|enter all)\b",
        prompt,
        flags=re.I,
    ):
        norm_list = lambda x: split_components(
            re.sub(
                r",?\s*\\(?:text|mathrm|mbox)\{\s*,?\s*(?:and|or)\s*\}\s*|,?\s+\b(?:and|or)\b\s+",
                ",",
                _canonicalize_latex_shorthand(x),
            )
        )
        la, lb = norm_list(pred), norm_list(gold)
        if la and lb and len(la) == len(lb) and has_same_set(la, lb, prompt):
            if re.search(r"increasing order", prompt, flags=re.I):
                vals = [numeric_value(v) for v in la]
                if all(v is not None for v in vals) and vals == sorted(vals):
                    return True, "ordered_comma_and_list"
            else:
                return True, "unordered_solution_set"

    # 6. 2D coordinate ordered pair '(x, y)' vs 'x, y' when prompt asks for coordinates / point / ordered pair
    if re.search(r"\b(?:coordinates|ordered pair|point of intersection)\b", prompt, flags=re.I):
        fg = format_answer(cb)
        fp = format_answer(ca)
        if fg.startswith("(") and fg.endswith(")") and not fp.startswith("("):
            ga_parts = split_components(fg[1:-1])
            pa_parts = split_components(fp)
            if len(ga_parts) == len(pa_parts) == 2 and all(
                verify_math(x, y, prompt) is True for x, y in zip(pa_parts, ga_parts)
            ):
                return True, "coordinate_pair_parens"

    # 7. Canonical set / interval / scalar-matrix equivalence
    fg_nospace = re.sub(r"\s+", "", format_answer(cb).replace(r"\left", "").replace(r"\right", ""))
    fp_nospace = re.sub(r"\s+", "", format_answer(ca).replace(r"\left", "").replace(r"\right", ""))
    if fg_nospace in (r"(-\infty,\infty)", r"(-\infty,+\infty)") and fp_nospace in (r"\mathbb{R}", r"\mathbf{R}"):
        return True, "real_line_domain"
    m_ug = re.fullmatch(r"\(-\\infty,([^\]]+)\]\\cup\[([^,]+),\\infty\)", fg_nospace)
    m_up = re.fullmatch(r"\\mathbb\{R\}\\setminus\(([^,]+),([^)]+)\)", fp_nospace)
    if m_ug and m_up:
        if (
            verify_math(m_up.group(1), m_ug.group(1), prompt) is True
            and verify_math(m_up.group(2), m_ug.group(2), prompt) is True
        ):
            return True, "set_minus_open_interval"
    m_ig = re.fullmatch(r"\(-\\infty,([^)]+)\)", fg_nospace)
    m_ip = re.fullmatch(r"([a-zA-Z])<(.+)", fp_nospace)
    if m_ig and m_ip:
        var = m_ip.group(1)
        if re.search(rf"\${re.escape(var)}\$|\bvalues of\s+{re.escape(var)}\b", prompt) and (
            verify_math(m_ip.group(2), m_ig.group(1), prompt) is True
        ):
            return True, "open_ray_inequality"
    if _check_scalar_pmatrix_equal(ca, cb, prompt):
        return True, "scalar_factored_pmatrix"

    # 8. Exact SymPy integer/rational power fraction (e.g. 1998^2/1997^2 == 3992004/3988009)
    m_pow = re.fullmatch(r"(?:\\frac\{)?(\d+)\^\{?(\d+)\}?(?:\}\{|\s*/\s*)(\d+)\^\{?(\d+)\}?\}?", fp_nospace)
    m_rat = re.fullmatch(r"(?:\\frac\{)?(\d+)(?:\}\{|\s*/\s*)(\d+)\}?", fg_nospace)
    if m_pow and m_rat:
        b1, e1, b2, e2 = (int(m_pow.group(i)) for i in range(1, 5))
        n_g, d_g = int(m_rat.group(1)), int(m_rat.group(2))
        if e1 <= 12 and e2 <= 12 and (b1**e1) * d_g == (b2**e2) * n_g:
            return True, "exact_integer_power_fraction"

    # 9. Clock hour '8 a.m.' / '12 p.m.' / '12:00' when prompt asks 'what time' and gold is integer 1..12
    if re.search(r"\bwhat time\b", prompt, flags=re.I) and re.fullmatch(r"(?:[1-9]|1[0-2])", ub):
        m_clk = re.fullmatch(r"(\d{1,2})(?::00)?\s*(?:a\.?m\.?|p\.?m\.?)?", ua, flags=re.I)
        if m_clk and m_clk.group(1) == ub and ua != ub:
            return True, "clock_hour_am_pm"

    return False, None


def _check_trace_with_rescue(row, prompt, gold):
    st, comp = check_trace(row, prompt, gold, strict=False)
    if st != "review_final_answer":
        return st, comp, None
    body, _, last = row["text"].strip().rpartition("\n")
    final = FINAL.fullmatch(last.strip())
    if not final or not body.strip() or "####" in body or CONTROLS.search(row["text"]) or SELF_CORRECTION.search(body):
        return st, None, None
    ans = final[1].strip()
    ok, rule = verify_equiv_rescue(ans, gold, prompt)
    if not ok:
        return st, None, None
    alternatives = list(ALTERNATIVE.finditer(body))
    if alternatives:
        split = NEW_ALTERNATIVE_LINE.search(body)
        if len(alternatives) != 1 or not split:
            return "review_alternative", None, None
        primary = body[: split.start()].rstrip()
        rhs = primary.rsplit("\n", 1)[-1].rsplit("=", 1)
        if len(rhs) != 2:
            return "review_alternative", None, None
        cand_rhs = format_answer(rhs[1])
        if verify_answer(cand_rhs, gold, prompt, strict=False) is not True and not verify_equiv_rescue(cand_rhs, gold, prompt)[0]:
            return "review_alternative", None, None
        body = primary
    return "answer_verified_rescue", body.rstrip() + "\n#### " + ans, rule


def rescue_and_prioritize(a):
    from transformers import AutoTokenizer

    def _on_alarm(*_):
        raise TimeoutError

    install_latex_parser()
    prev_sig = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        miss_dir = a.rollout_dir / "missing-for-27b"
        out_dir = a.out if a.out is not None else a.rollout_dir / "queues-27b-prioritized"
        gold_dir = out_dir if a.out is not None else a.rollout_dir / "golden-4b-onpolicy"
        out_dir.mkdir(parents=True, exist_ok=a.out is None)

        core_0of4_prompts = read_jsonl(miss_dir / "core-unsolved-0of4-prompts.jsonl")
        core_0of4_keys = {r["id"]: r for r in read_jsonl(miss_dir / "core-unsolved-0of4-key.jsonl")}
        core_1of4_prompts = read_jsonl(miss_dir / "core-fragile-1of4-prompts.jsonl")
        core_1of4_keys = {r["id"]: r for r in read_jsonl(miss_dir / "core-fragile-1of4-key.jsonl")}
        exp_27b_prompts = read_jsonl(miss_dir / "expansion-for-27b-prompts.jsonl")
        exp_27b_keys = {r["id"]: r for r in read_jsonl(miss_dir / "expansion-for-27b-key.jsonl")}

        review_ids = {r["id"] for r in core_0of4_prompts if r.get("4b_failure_bucket") == "review_final_answer"}
        raw_core_review = defaultdict(list)
        for s_idx in range(a.num_shards):
            st_dir = a.rollout_dir / f"shard-{s_idx}-of-{a.num_shards}" / "core"
            for bf in sorted(st_dir.glob("batch-*.jsonl")):
                for r in read_jsonl(bf):
                    if r["id"] in review_ids:
                        raw_core_review[r["id"]].append(r)

        # Load subval-300 & active Precision 1299 queue for cross-reference
        subval_ids = set()
        subval_f = a.rollout_dir / "sft-splits-locked-subval300" / "subval-300.jsonl"
        if subval_f.is_file():
            subval_ids = {r["id"] for r in read_jsonl(subval_f)}

        precision_active_ids = set()
        prec_active_f = a.rollout_dir / "precision-core-cap512" / "rollout-prompts.jsonl"
        if prec_active_f.is_file():
            precision_active_ids = {r["id"] for r in read_jsonl(prec_active_f)}

        rescued_ids = set()
        quarantine_ids = reference_quarantine_ids(a.rollout_dir)
        rescued_top2 = []
        rescued_train_top2 = []
        rescue_rules = Counter()
        rescue_by_dataset = Counter()
        rescue_audit_details = []

        for p_row in core_0of4_prompts:
            if p_row["id"] in quarantine_ids:
                continue
            if p_row.get("4b_failure_bucket") != "review_final_answer":
                continue
            qid = p_row["id"]
            p_len = len(
                tok.apply_chat_template(
                    p_row["messages"],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            q_str = question(p_row)
            gold_ans = core_0of4_keys[qid]["answer"]
            samples = sorted(raw_core_review[qid], key=lambda x: x["sample"])

            valid_for_q = []
            seen_norm = set()
            n_pass_raw = 0
            q_rules = []
            for s in samples:
                if s["completion_tokens"] > CAP_4B:
                    continue
                signal.alarm(2)
                try:
                    st, comp, rule = _check_trace_with_rescue(s, q_str, gold_ans)
                except TimeoutError:
                    st, comp, rule = "review_timeout", None, None
                finally:
                    signal.alarm(0)
                if comp:
                    c_toks = len(tok.encode(comp, add_special_tokens=False)) + 1
                    if p_len + c_toks <= STUDENT_CONTEXT:
                        n_pass_raw += 1
                        q_rules.append(rule or "base_v3")
                        norm_body = normalize(comp)
                        if norm_body not in seen_norm:
                            seen_norm.add(norm_body)
                            valid_for_q.append((c_toks, s["sample"], comp, rule or "base_v3"))

            # Enforce >=2/4 agreement on MathQA to prevent rescuing noisy single-hit MathQA keys
            min_req = 2 if p_row["dataset"] == "mathqa" else 1
            if n_pass_raw >= min_req and valid_for_q:
                rescued_ids.add(qid)
                valid_for_q.sort(key=lambda x: (x[0], x[1]))
                kept = valid_for_q[:2]
                w = round(1.0 / len(kept), 6)
                primary_rule = kept[0][3]
                rescue_rules[primary_rule] += 1
                rescue_by_dataset[p_row["dataset"]] += 1
                rescue_audit_details.append(
                    {
                        "id": qid,
                        "dataset": p_row["dataset"],
                        "funnel_pool": p_row["funnel_pool"],
                        "gold": gold_ans,
                        "rescued_final": kept[0][2].rsplit("\n#### ", 1)[-1],
                        "rule": primary_rule,
                        "pass_count_of_4": n_pass_raw,
                        "kept_traces": len(kept),
                        "in_locked_subval300": qid in subval_ids,
                        "in_precision_active_1299": qid in precision_active_ids,
                    }
                )
                for c_toks, s_i, comp, r_name in kept:
                    rec = {
                        "id": qid,
                        "dataset": p_row["dataset"],
                        "category": p_row["category"],
                        "level": p_row.get("level"),
                        "funnel_pool": p_row["funnel_pool"],
                        "sample": s_i,
                        "messages": p_row["messages"],
                        "completion": comp,
                        "completion_tokens": c_toks,
                        "pass_count_of_4": n_pass_raw,
                        "kept_for_question": len(kept),
                        "question_weight": w,
                        "rescue_rule": r_name,
                        "origin": "qwen35_4b_onpolicy_cap384_equiv_rescue",
                    }
                    rescued_top2.append(rec)
                    if qid not in subval_ids:
                        rescued_train_top2.append(rec)

        # Audit X570 (complete 5,432 lines) and Precision prior snapshot (2,042 lines)
        v3_plan = load_plan(a.v3_dir / "plan.json")
        v3_prompts = {r["id"]: r for r in sealed_rows(a.v3_dir, v3_plan, "rollout-prompts.jsonl")}
        v3_keys = {r["id"]: r for r in sealed_rows(a.v3_dir, v3_plan, "rollout-key.jsonl")}

        def _audit_27b_raw(raw_paths):
            by_q = defaultdict(list)
            total_lines = 0
            for rp in raw_paths:
                for r in read_jsonl(rp):
                    total_lines += 1
                    by_q[r["id"]].append(r)
            complete_4of4_ids = {qid for qid, rows in by_q.items() if len({x["sample"] for x in rows}) >= 4}
            solved_cap512 = set()
            by_pool = defaultdict(lambda: Counter())
            for qid in complete_4of4_ids:
                if qid not in v3_prompts:
                    continue
                pr = v3_prompts[qid]
                pool = pr["v3_pool"]
                by_pool[pool]["complete_questions"] += 1
                n_ok = 0
                for s in by_q[qid]:
                    signal.alarm(2)
                    try:
                        st, comp = check_trace(s, question(pr), v3_keys[qid]["answer"], strict=False)
                    except TimeoutError:
                        st, comp = "review_timeout", None
                    finally:
                        signal.alarm(0)
                    if comp and s["completion_tokens"] <= 512:
                        n_ok += 1
                req = 2 if pr["dataset"] == "mathqa" else 1
                if n_ok >= req:
                    solved_cap512.add(qid)
                    by_pool[pool]["solved_cap512"] += 1
            return {
                "raw_samples": total_lines,
                "distinct_questions_seen": len(by_q),
                "complete_4of4_questions": len(complete_4of4_ids),
                "solved_cap512_questions": len(solved_cap512),
                "by_pool": {k: dict(v) for k, v in sorted(by_pool.items())},
            }, complete_4of4_ids

        x570_stats, x570_done_ids = _audit_27b_raw([a.x570_raw])
        prec_stats, prec_done_ids = _audit_27b_raw(a.precision_raws)
        prior_27b_done_ids = x570_done_ids | prec_done_ids

        # Build prioritized P0 / P1 / P2 queues
        # P0: core-unsolved-0of4 excluding rescued_ids AND prior 27B 4/4 completed items (and subval_ids)
        p0_prompts, p0_keys = [], []
        p0_unscheduled_prompts, p0_unscheduled_keys = [], []
        p0_excl = Counter()
        for p_row in core_0of4_prompts:
            qid = p_row["id"]
            if qid in quarantine_ids:
                p0_excl["quarantined_reference_conflict"] += 1
                continue
            if qid in subval_ids:
                p0_excl["locked_subval300"] += 1
                continue
            if qid in rescued_ids:
                p0_excl["rescued_4b_equiv"] += 1
                continue
            if qid in x570_done_ids:
                p0_excl["already_completed_27b_x570"] += 1
                continue
            if qid in prec_done_ids:
                p0_excl["already_completed_27b_precision_snapshot"] += 1
                continue
            p0_prompts.append(p_row)
            p0_keys.append(core_0of4_keys[qid])
            if qid not in precision_active_ids:
                p0_unscheduled_prompts.append(p_row)
                p0_unscheduled_keys.append(core_0of4_keys[qid])

        # P1: exact 0/4 unsolved questions in expansion-for-27b (5,883 items)
        p1_prompts, p1_keys = [], []
        exp_1of4_prompts = []
        for p_row in exp_27b_prompts:
            qid = p_row["id"]
            if qid in quarantine_ids:
                continue
            if p_row.get("4b_pass_count", 0) == 0:
                p1_prompts.append(p_row)
                p1_keys.append(exp_27b_keys[qid])
            else:
                exp_1of4_prompts.append(p_row)

        # P2: optional 1/4 fragile items (external 2,900 + core 1,418 excluding subval)
        p2_prompts, p2_keys = [], []
        for p_row in exp_1of4_prompts:
            qid = p_row["id"]
            p2_prompts.append({**p_row, "p2_source": "expansion_1of4"})
            p2_keys.append(exp_27b_keys[qid])
        for p_row in core_1of4_prompts:
            qid = p_row["id"]
            if qid in subval_ids or qid in quarantine_ids:
                continue
            p2_prompts.append({**p_row, "p2_source": "core_1of4"})
            p2_keys.append(core_1of4_keys[qid])

        files_to_write = {
            gold_dir / "core-4b-rescued-equiv-top2.jsonl": rescued_top2,
            out_dir / "core-4b-rescued-equiv-train-only-top2.jsonl": rescued_train_top2,
            out_dir / "p0-core-unsolved-0of4-prompts.jsonl": p0_prompts,
            out_dir / "p0-core-unsolved-0of4-key.jsonl": p0_keys,
            out_dir / "p1-expansion-unsolved-0of4-prompts.jsonl": p1_prompts,
            out_dir / "p1-expansion-unsolved-0of4-key.jsonl": p1_keys,
            out_dir / "p2-optional-fragile-1of4-prompts.jsonl": p2_prompts,
            out_dir / "p2-optional-fragile-1of4-key.jsonl": p2_keys,
        }
        shas = {}
        for fp, rows in files_to_write.items():
            write_jsonl(fp, rows)
            relative = fp.relative_to(a.rollout_dir) if fp.is_relative_to(a.rollout_dir) else fp
            shas[str(relative)] = digest(fp)

        write_json(out_dir / "equiv-rescue-audit.json", {"rescued_count": len(rescued_ids), "items": rescue_audit_details})

        manifest = {
            "equiv_rescue_180_summary": {
                "inspected_review_final_answer_questions": len(review_ids),
                "rescued_questions_total": len(rescued_ids),
                "rescued_traces_total": len(rescued_top2),
                "rescued_train_questions_excl_subval300": sum(1 for x in rescue_audit_details if not x["in_locked_subval300"]),
                "rescued_train_traces_excl_subval300": len(rescued_train_top2),
                "rescued_overlap_with_active_precision_1299": sum(
                    1 for x in rescue_audit_details if x["in_precision_active_1299"]
                ),
                "by_rule": dict(rescue_rules),
                "by_dataset": dict(rescue_by_dataset),
            },
            "amd_27b_rollout_live_audit": {
                "x570_r9700_complete": x570_stats,
                "precision_2xw7900_prior_snapshot": prec_stats,
                "precision_active_core_cap512_job_questions": len(precision_active_ids),
            },
            "prioritized_queues_cap512": {
                "P0_core_unsolved_0of4": {
                    "original_core_0of4": len(core_0of4_prompts),
                    "exclusions": dict(p0_excl),
                    "remaining_p0_questions": len(p0_prompts),
                    "already_running_in_precision_1299": sum(1 for r in p0_prompts if r["id"] in precision_active_ids),
                    "not_in_precision_1299_because_9b_fallback_exists": len(p0_unscheduled_prompts),
                    "by_failure_bucket": dict(Counter(r["4b_failure_bucket"] for r in p0_prompts)),
                },
                "P1_expansion_unsolved_0of4": {
                    "questions": len(p1_prompts),
                    "note": "Exact 0/4 external NuminaMath-1.5 blind-spot items; highest net-new question yield for idle R9700 / W7900",
                },
                "P2_optional_fragile_1of4": {
                    "questions": len(p2_prompts),
                    "expansion_1of4": len(exp_1of4_prompts),
                    "core_1of4_excl_subval300": len(p2_prompts) - len(exp_1of4_prompts),
                    "note": "Already have 1 verified 4B on-policy trace; lowest priority / skip unless idle",
                },
            },
            "sha256": shas,
        }
        write_json(out_dir / "priority-manifest.json", manifest)
        print(json.dumps(manifest, indent=2), flush=True)
    finally:
        signal.signal(signal.SIGALRM, prev_sig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    pp = sub.add_parser("prepare-pool")
    pp.add_argument("--v2-dir", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    pp.add_argument("--v3-dir", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v3"))
    pp.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B"))
    pp.add_argument("--expansion-limit", type=int, default=15360)
    pp.add_argument("--out", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/qwen35-4b-onpolicy-v3"))
    pp.set_defaults(run=prepare_pool)

    wk = sub.add_parser("worker")
    wk.add_argument("--pool-dir", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/qwen35-4b-onpolicy-v3"))
    wk.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B"))
    wk.add_argument("--out", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-4b-onpolicy-rollout"))
    wk.add_argument("--shard-index", type=int, required=True)
    wk.add_argument("--num-shards", type=int, default=4)
    wk.add_argument("--batch-questions", type=int, default=256)
    wk.add_argument("--devices", type=int, nargs="+", required=True)
    wk.set_defaults(run=run_worker)

    ln = sub.add_parser("launch")
    ln.add_argument("--pool-dir", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/qwen35-4b-onpolicy-v3"))
    ln.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B"))
    ln.add_argument(
        "--v2-rollout-dir",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-rollout/train/sample4"),
    )
    ln.add_argument("--out", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-4b-onpolicy-rollout"))
    ln.add_argument("--batch-questions", type=int, default=256)
    ln.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3])
    ln.set_defaults(run=run_launch)

    asb = sub.add_parser("assemble")
    asb.add_argument("--pool-dir", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/qwen35-4b-onpolicy-v3"))
    asb.add_argument("--rollout-dir", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-4b-onpolicy-rollout"))
    asb.add_argument(
        "--v2-rollout-dir",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-rollout/train/sample4"),
    )
    asb.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B"))
    asb.add_argument("--num-shards", type=int, default=4)
    asb.set_defaults(run=assemble_funnel)

    rp = sub.add_parser("rescue-and-prioritize")
    rp.add_argument("--out", type=Path, help="Write a separate revalidated queue and rescue export")
    rp.add_argument("--rollout-dir", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-4b-onpolicy-rollout"))
    rp.add_argument("--v3-dir", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v3"))
    rp.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B"))
    rp.add_argument(
        "--x570-raw",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-4b-onpolicy-rollout/x570-live-pull/x570-raw-gpu-0.jsonl"),
    )
    rp.add_argument(
        "--precision-raws",
        type=Path,
        nargs="+",
        default=[
            Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v3/amd-rollout-snapshots/20261203174245Z/Precision-20261203174245Z/raw-gpu-0.jsonl"),
            Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v3/amd-rollout-snapshots/20261203174245Z/Precision-20261203174245Z/raw-gpu-1.jsonl"),
        ],
    )
    rp.add_argument("--num-shards", type=int, default=4)
    rp.set_defaults(run=rescue_and_prioritize)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

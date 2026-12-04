"""4x TP=1 Qwen3.5-4B compact on-policy rollout (n=4, cap=384, presence_penalty=0.0) + funnel screening for 27B."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from experiment import write_json
from qwen_math_cot_rollout import STOP_TOKEN_IDS, build_messages, reserve_cards
from qwen_math_cot_v2 import install_latex_parser, normalize, read_jsonl, sanitize_inline_breaks
from qwen_math_cot_v3 import (
     check_trace,
    load_plan,
    question,
    reference_conflicts,
    sealed_rows,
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
        shas = {}
        for fpath, rows in out_files.items():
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

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""Generate compact native 9B training rollouts with a targeted second pair."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import time
from collections import Counter
from pathlib import Path

from qwen_math_cot_rollout import STOP_TOKEN_IDS, build_messages, reserve_cards


def generate(llm, tok, rows, prompts, cap, plan, sample_offset, origin):
    from vllm import SamplingParams
    from qwen_math_cot_v2 import sanitize_inline_breaks

    sampling = []
    for row in rows:
        seed = int.from_bytes(hashlib.sha256(f"379:{row['id']}:{sample_offset}".encode()).digest()[:4], "big") >> 1
        sampling.append(SamplingParams(
            n=2, temperature=plan["temperature"], top_p=plan["top_p"], seed=seed,
            max_tokens=cap, stop_token_ids=list(STOP_TOKEN_IDS), skip_special_tokens=False,
            include_stop_str_in_output=False,
        ))
    result = llm.generate(prompts, sampling, use_tqdm=False)
    generated = []
    for row, output in zip(rows, result, strict=True):
        for comp in output.outputs:
            sequence = list(comp.token_ids)
            body = sequence[:-1] if comp.finish_reason == "stop" and sequence and sequence[-1] in STOP_TOKEN_IDS else sequence
            generated.append({
                "id": row["id"], "sample": sample_offset + comp.index,
                "text": sanitize_inline_breaks(tok.decode(body, skip_special_tokens=False)),
                "completion_tokens": len(sequence), "finish_reason": comp.finish_reason,
                "origin": origin, "generation_cap": cap,
            })
    return generated


def score_rows(generated, rows, keys, student_tok):
    from qwen_math_cot_v3 import check_trace, question

    by_id = {row["id"]: row for row in rows}
    lengths = {}
    statuses = Counter()
    solved = set()
    for row in generated:
        qid = row["id"]
        prompt = by_id[qid]
        signal.alarm(2)
        try:
            status, completion = check_trace(row, question(prompt), keys[qid]["answer"], strict=False)
        except TimeoutError:
            status, completion = "review_timeout", None
        finally:
            signal.alarm(0)
        if completion:
            if qid not in lengths:
                lengths[qid] = len(student_tok.apply_chat_template(
                    prompt["messages"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
                ))
            n = len(student_tok.encode(completion, add_special_tokens=False)) + 1
            if lengths[qid] + n > 1024:
                status = "over_student_context"
            else:
                solved.add(qid)
        statuses[status] += 1
    return solved, statuses


def run(args):
    from qwen_math_cot_v3 import load_plan, sealed_rows
    from teacher_rollouts import digest, write_jsonl
    from experiment import write_json

    plan = load_plan(args.data / "plan.json")
    registry = sealed_rows(args.data, plan, "rollout-prompts.jsonl")
    keys = {r["id"]: r for r in sealed_rows(args.data, plan, "rollout-key.jsonl")}
    if plan["samples_per_question"] != 2 or plan["generation_cap"] > 512:
        raise ValueError("Expected the train expansion's 2–4 sample recipe and a cap of at most 512")
    if args.question_limit:
        registry = registry[:args.question_limit]
    rows = registry[args.shard_index::args.num_shards]
    if not rows:
        raise ValueError("Empty rollout shard")
    args.out.mkdir(parents=True, exist_ok=True)
    shard = args.out / f"shard-{args.shard_index}-of-{args.num_shards}"
    shard.mkdir(exist_ok=True)
    assignment = {
        "model": str(args.model.resolve()), "shard_index": args.shard_index, "num_shards": args.num_shards,
        "count": len(rows), "question_limit": args.question_limit, "batch_questions": args.batch_questions,
        "prompt_sha256": plan["sha256"]["rollout-prompts.jsonl"], "recipe_sha256": digest(args.data / "plan.json"),
        "initial_samples_per_question": 2, "max_samples_per_question": 4,
    }
    if args.origin != "v3_9b_expansion":
        assignment["origin"] = args.origin
    state_file = shard / "assignment.json"
    with (shard / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_file.is_file() and load_plan(state_file) != assignment:
            raise ValueError("Stored assignment differs from the requested rollout shard")
        write_json(state_file, assignment)
        if (shard / "complete.json").exists():
            return
        indices, uuids, leases = reserve_cards(len(args.devices), args.devices)
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(indices)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            run_worker(args, rows, keys, plan, shard, indices, uuids)
        finally:
            for lease in leases:
                lease.close()


def run_worker(args, rows, keys, plan, shard, indices, uuids):
    from transformers import AutoTokenizer
    from vllm import LLM

    from experiment import write_json
    from qwen_math_cot_v2 import install_latex_parser
    from teacher_rollouts import digest, write_jsonl

    def deadline(*_):
        raise TimeoutError

    install_latex_parser()
    previous = signal.signal(signal.SIGALRM, deadline)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    student_tok = AutoTokenizer.from_pretrained(args.student_tokenizer, local_files_only=True)
    print(f"{len(rows)} prompts on GPUs {indices} UUIDs {uuids}", flush=True)
    llm = LLM(model=str(args.model), tensor_parallel_size=len(indices), dtype="bfloat16", max_model_len=2048,
              gpu_memory_utilization=0.86, limit_mm_per_prompt={"image": 0, "video": 0}, trust_remote_code=False)
    totals = Counter()
    cap = plan["generation_cap"]
    for start in range(0, len(rows), args.batch_questions):
        batch = rows[start:start + args.batch_questions]
        destination = shard / f"batch-{start:06d}.jsonl"
        meta = destination.with_suffix(".meta.json")
        tick = time.monotonic()
        if destination.is_file() and meta.is_file():
            record = json.loads(meta.read_text())
            if digest(destination) != record["raw_sha256"] or record["questions"] != len(batch):
                raise ValueError(f"Stored rollout batch does not match its digest or question count: {destination}")
        else:
            tok_rows = [tok.apply_chat_template(build_messages(row, "compact"), tokenize=True,
                                               add_generation_prompt=True, enable_thinking=False, return_dict=False)
                        for row in batch]
            if any(len(ids) + cap > 2048 or "<think>\n\n</think>\n\n" not in tok.decode(ids[-12:]) for ids in tok_rows):
                raise ValueError("Invalid non-thinking prefix or oversized rollout request")
            prompts = [{"prompt_token_ids": ids} for ids in tok_rows]
            sampled = generate(llm, tok, batch, prompts, cap, plan, sample_offset=0, origin=args.origin)
            solved, _ = score_rows(sampled, batch, keys, student_tok)
            extra = [i for i, row in enumerate(batch) if row["id"] not in solved]
            if extra:
                sampled.extend(generate(llm, tok, [batch[i] for i in extra], [prompts[i] for i in extra], cap, plan,
                                        sample_offset=2, origin=args.origin))
            final_solved, statuses = score_rows(sampled, batch, keys, student_tok)
            write_jsonl(destination, sampled)
            record = {"questions": len(batch), "solved_n2": len(solved), "solved_n4": len(final_solved),
                      "samples": len(sampled), "tokens": sum(row["completion_tokens"] for row in sampled),
                      "statuses": dict(statuses), "wall_sec": round(time.monotonic() - tick, 2),
                      "raw_sha256": digest(destination)}
            write_json(meta, record)
        totals.update({k: record[k] for k in ("questions", "solved_n2", "solved_n4", "samples", "tokens")})
        print(json.dumps({"last_batch": record, "totals": dict(totals), "planned_questions": len(rows)}), flush=True)
    write_json(shard / "complete.json", dict(totals))
    signal.signal(signal.SIGALRM, previous)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--student-tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--batch-questions", type=int, default=192)
    p.add_argument("--question-limit", type=int)
    p.add_argument("--origin", default="v3_9b_expansion")
    a = p.parse_args()
    if not 0 <= a.shard_index < a.num_shards or a.batch_questions < 1 or len(set(a.devices)) != len(a.devices):
        p.error("Invalid shard, device list, or batch size")
    run(a)


if __name__ == "__main__":
    main()

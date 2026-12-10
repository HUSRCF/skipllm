"""Run non-thinking vLLM math CoT rollouts (single or sharded) and verify against registered keys."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from native_reader_gpu_availability import gpu_uuids, reserve_idle, reserve_idle_rocm, rocm_gpu_cards
from teacher_rollouts import digest, numeric_stats, write_jsonl


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

STOP_TOKEN_IDS = (248044, 248046)
SAMPLE_COUNTS = {"greedy": 1, "sample1": 1, "sample2": 2, "sample4": 4}
COMPACT_TEACHER_SYSTEM = (
    "Output only compact mathematical steps, one short equation or deduction per line. "
    "Do not write introductory sentences, Markdown headings, bullet lists, or $$ display blocks. "
    "Keep the entire derivation under 6 lines before the final #### line."
)


def reserve_cards(count, devices, *, rocm=False):
    cards = rocm_gpu_cards(devices) if rocm else None
    uuids = tuple(card["uuid"] for card in cards) if cards is not None else gpu_uuids(devices)
    indices, chosen, leases = [], [], []
    try:
        for offset, (idx, uuid) in enumerate(zip(devices, uuids, strict=True)):
            res = reserve_idle_rocm(cards[offset]["gpu"], uuid) if cards is not None else reserve_idle((uuid,))
            if res is not None:
                indices.append(str(idx))
                chosen.append(res[0])
                leases.append(res[1])
                if len(indices) == count:
                    return indices, chosen, leases
    except BaseException:
        for lease in leases:
            lease.close()
        raise
    for lease in leases:
        lease.close()
    raise RuntimeError(f"Requested {count} idle GPUs from {devices}, found {len(indices)}")


def reserve_shared_cards(devices, utilization):
    uuids = gpu_uuids(devices)
    leases = []
    try:
        for uuid in uuids:
            lease = (Path(tempfile.gettempdir()) / f"skipllm-{os.getuid()}-{uuid}.lock").open("a")
            leases.append(lease)
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        memory = subprocess.check_output(
            ["nvidia-smi", "-i", ",".join(uuids), "--query-gpu=uuid,memory.total,memory.free",
             "--format=csv,noheader,nounits"], text=True, timeout=15,
        )
        cards = {uuid: (int(total), int(free)) for uuid, total, free in
                 (line.split(", ") for line in memory.splitlines())}
        if set(cards) != set(uuids):
            raise RuntimeError("Could not read shared-card GPU memory")
        for uuid, (total, free) in cards.items():
            if free < total * utilization + 2560:
                raise RuntimeError(f"Shared GPU {uuid} has {free} MiB free and cannot fit the rollout plus 2560 MiB headroom")
        print(f"Shared GPU free MiB before startup: {[cards[uuid][1] for uuid in uuids]}", flush=True)
        return list(map(str, devices)), list(uuids), leases
    except BaseException:
        for lease in leases:
            lease.close()
        raise


def detailed_report(prompts, raw_rows, audit_rows, verified_rows):
    by_id_prompt = {r["id"]: r for r in prompts}
    raw_by_key = {(r["id"], r["sample"]): r for r in raw_rows}
    verified_keys = {(r["id"], r["sample"]) for r in verified_rows}

    def summarize_slice(pred):
        sub_audit = [a for a in audit_rows if pred(by_id_prompt[a["id"]])]
        if not sub_audit:
            return None
        counts = Counter(a["status"] for a in sub_audit)
        total = len(sub_audit)
        all_toks = [raw_by_key[(a["id"], a["sample"])]["completion_tokens"] for a in sub_audit]
        stopped_toks = [
            raw_by_key[(a["id"], a["sample"])]["completion_tokens"]
            for a in sub_audit
            if a["status"] != "truncated"
        ]
        ver_toks = [
            raw_by_key[(a["id"], a["sample"])]["completion_tokens"]
            for a in sub_audit
            if (a["id"], a["sample"]) in verified_keys
        ]
        q_total = len({a["id"] for a in sub_audit})
        q_solved = len(
            {
                a["id"]
                for a in sub_audit
                if a["status"] in ("answer_verified", "duplicate_correct_trace")
            }
        )
        q_truncated_all = sum(
            1
            for qid in {a["id"] for a in sub_audit}
            if all(x["status"] == "truncated" for x in sub_audit if x["id"] == qid)
        )
        return {
            "questions": q_total,
            "samples": total,
            "question_solved": q_solved,
            "question_solve_rate": round(q_solved / q_total, 4),
            "question_all_truncated": q_truncated_all,
            "sample_verified": counts["answer_verified"] + counts["duplicate_correct_trace"],
            "unique_verified_traces": counts["answer_verified"],
            "sample_accuracy": round((counts["answer_verified"] + counts["duplicate_correct_trace"]) / total, 4),
            "truncated": counts["truncated"],
            "truncation_rate": round(counts["truncated"] / total, 4),
            "backtracking_filtered": counts["backtracking_filtered"],
            "status_counts": dict(counts),
            "tokens_all": {
                **numeric_stats(all_toks),
                "mean": round(sum(all_toks) / len(all_toks), 2),
                "in_80_220": sum(80 <= t <= 220 for t in all_toks),
                "in_221_384": sum(221 <= t <= 384 for t in all_toks),
                "under_80": sum(t < 80 for t in all_toks),
            },
            "tokens_non_truncated": (
                {**numeric_stats(stopped_toks), "mean": round(sum(stopped_toks) / len(stopped_toks), 2)}
                if stopped_toks
                else {"n": 0}
            ),
            "tokens_verified": (
                {
                    **numeric_stats(ver_toks),
                    "mean": round(sum(ver_toks) / len(ver_toks), 2),
                    "in_80_220": sum(80 <= t <= 220 for t in ver_toks),
                    "in_221_384": sum(221 <= t <= 384 for t in ver_toks),
                    "under_80": sum(t < 80 for t in ver_toks),
                }
                if ver_toks
                else {"n": 0}
            ),
        }

    slices = {
        "all": lambda r: True,
        "math": lambda r: r["dataset"] == "math",
        "mathqa": lambda r: r["dataset"] == "mathqa",
        "gsm8k": lambda r: r["dataset"] == "gsm8k",
        "math/algebra": lambda r: r["dataset"] == "math" and r["category"] == "algebra",
        "math/geometry": lambda r: r["dataset"] == "math" and r["category"] == "geometry",
        "math/intermediate_algebra": lambda r: r["dataset"] == "math" and r["category"] == "intermediate_algebra",
        "math/prealgebra": lambda r: r["dataset"] == "math" and r["category"] == "prealgebra",
        "math/number_theory": lambda r: r["dataset"] == "math" and r["category"] == "number_theory",
        "math/counting_and_probability": lambda r: r["dataset"] == "math" and r["category"] == "counting_and_probability",
        "math/precalculus": lambda r: r["dataset"] == "math" and r["category"] == "precalculus",
        "math/Level 1": lambda r: r["dataset"] == "math" and r.get("level") == "Level 1",
        "math/Level 2": lambda r: r["dataset"] == "math" and r.get("level") == "Level 2",
        "math/Level 3": lambda r: r["dataset"] == "math" and r.get("level") == "Level 3",
        "math/Level 4": lambda r: r["dataset"] == "math" and r.get("level") == "Level 4",
        "mathqa/geometry": lambda r: r["dataset"] == "mathqa" and r["category"] == "geometry",
        "mathqa/physics": lambda r: r["dataset"] == "mathqa" and r["category"] == "physics",
        "mathqa/general": lambda r: r["dataset"] == "mathqa" and r["category"] == "general",
        "mathqa/gain": lambda r: r["dataset"] == "mathqa" and r["category"] == "gain",
        "mathqa/probability": lambda r: r["dataset"] == "mathqa" and r["category"] == "probability",
        "mathqa/other": lambda r: r["dataset"] == "mathqa" and r["category"] == "other",
    }
    return {name: stats for name, pred in slices.items() if (stats := summarize_slice(pred)) is not None}


def build_messages(row, teacher_style):
    if teacher_style == "compact":
        return [{"role": "system", "content": COMPACT_TEACHER_SYSTEM}, *row["messages"]]
    return row["messages"]


def modes_for_partition(a, part):
    if part == "pilot" and a.pilot_modes:
        return a.pilot_modes
    if part == "train" and a.train_modes:
        return a.train_modes
    return a.modes


def part_out_dir(a, part):
    return a.out / part if len(a.partitions) > 1 else a.out


def generate_raw_batches(llm, tokenizer, prompts, inputs, sp, mode_dir, a):
    from experiment import write_json
    from qwen_math_cot_v2 import sanitize_inline_breaks

    size = a.generation_batch_size or len(prompts)
    batch_dir = mode_dir / "batches"
    rows, seconds = [], 0.0
    if a.generation_batch_size:
        batch_dir.mkdir(exist_ok=True)
    for start in range(0, len(prompts), size):
        batch = prompts[start:start + size]
        batch_inputs = inputs[start:start + size]
        if a.generation_batch_size:
            file = batch_dir / f"batch-{start:06d}.jsonl"
            meta = file.with_suffix(".meta.json")
            recipe = json.dumps([str(a.model.resolve()), batch_inputs, sp.n, sp.max_tokens, sp.temperature,
                                 sp.top_p, sp.seed], separators=(",", ":")).encode()
            fingerprint = hashlib.sha256(recipe).hexdigest()
            if a.reuse_raw and meta.is_file():
                record = json.loads(meta.read_text())
                if record["recipe_sha256"] != fingerprint or record["raw_sha256"] != digest(file):
                    raise ValueError(f"Saved generation batch differs from the active recipe: {file}")
                saved = read_jsonl(file)
                if [(row["id"], row["sample"]) for row in saved] != [(row["id"], slot) for row in batch for slot in range(sp.n)]:
                    raise ValueError(f"Saved generation batch has unexpected question IDs: {file}")
                rows.extend(saved)
                seconds += record["generation_seconds"]
                continue
        begin = time.monotonic()
        outputs = llm.generate(batch_inputs, sampling_params=sp)
        elapsed = time.monotonic() - begin
        sampled = []
        for row, output in zip(batch, outputs, strict=True):
            if len(output.outputs) != sp.n:
                raise RuntimeError(f"Expected {sp.n} draws for {row['id']}")
            for slot, comp in enumerate(output.outputs):
                tids = list(comp.token_ids)
                body = tids[:-1] if comp.finish_reason == "stop" and tids and tids[-1] in STOP_TOKEN_IDS else tids
                sampled.append({"id": row["id"], "sample": slot,
                                "text": sanitize_inline_breaks(tokenizer.decode(body, skip_special_tokens=False)),
                                "finish_reason": comp.finish_reason, "completion_tokens": len(tids)})
        rows.extend(sampled)
        seconds += elapsed
        if a.generation_batch_size:
            temporary = file.with_suffix(".part")
            write_jsonl(temporary, sampled)
            temporary.replace(file)
            write_json(meta, {"recipe_sha256": fingerprint, "raw_sha256": digest(file),
                              "questions": len(batch), "samples": len(sampled), "generation_seconds": elapsed,
                              "generated_tokens": sum(row["completion_tokens"] for row in sampled)})
            print(f"Saved {start + len(batch)}/{len(prompts)} questions", flush=True)
    return rows, seconds


def run_generate(a):
    plan = json.loads((a.data / "plan.json").read_text())
    work = {}
    for part in a.partitions:
        prompt_file = a.data / f"{part}-prompts.jsonl"
        if digest(prompt_file) != plan["sha256"][prompt_file.name]:
            raise ValueError(f"Prompt file SHA256 does not match plan.json for {part}")
        all_prompts = read_jsonl(prompt_file)
        prompts = all_prompts[a.shard_index :: a.num_shards]
        if not prompts:
            raise ValueError(f"Empty shard for {part}")
        p_out = part_out_dir(a, part)
        pending = []
        for mode in modes_for_partition(a, part):
            expected_count = len(prompts) * SAMPLE_COUNTS[mode]
            m_dir = p_out / mode if a.num_shards == 1 else p_out / mode / f"shard-{a.shard_index}-of-{a.num_shards}"
            raw_path = m_dir / "raw.jsonl"
            if a.reuse_raw and raw_path.is_file() and len(read_jsonl(raw_path)) == expected_count:
                continue
            pending.append(mode)
        work[part] = (all_prompts, prompts, p_out, pending)

    need_gpu = any(pending for _, _, _, pending in work.values())

    indices, uuids, leases = [], [], []
    llm = None
    load_sec = 0.0
    try:
        if need_gpu:
            if a.shared_gpus:
                indices, uuids, leases = reserve_shared_cards(a.devices, a.gpu_memory_utilization)
            else:
                indices, uuids, leases = reserve_cards(a.tp, a.devices, rocm=a.rocm)
            visibility = "ROCR_VISIBLE_DEVICES" if a.rocm else "CUDA_VISIBLE_DEVICES"
            os.environ[visibility] = ",".join(indices)

        from experiment import write_json
        from qwen_math_cot_v2 import install_latex_parser, verify_completions
        from transformers import AutoTokenizer

        install_latex_parser()
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        tokenized = {}
        for part, (_, prompts, _, _) in work.items():
            pids = [
                tok.apply_chat_template(
                    build_messages(r, a.teacher_style),
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
                for r in prompts
            ]
            tail_preview = tok.decode(pids[0][-12:], skip_special_tokens=False)
            if "<think>\n\n</think>\n\n" not in tail_preview:
                raise ValueError(f"Non-thinking template tail missing in {tail_preview!r}")
            tokenized[part] = (pids, numeric_stats([len(ids) for ids in pids]))

        if need_gpu:
            max_needed = max(stats["max"] for _, stats in tokenized.values()) + a.max_tokens + 32
            model_len = max(a.max_model_len, ((max_needed + 255) // 256) * 256)
            scheduler_options = {name: getattr(a, name) for name in ("max_num_seqs", "max_num_batched_tokens")
                                 if getattr(a, name) is not None}
            print(
                f"[shard {a.shard_index}/{a.num_shards}] Reserved GPUs indices={indices} uuids={uuids} "
                f"for {a.model} (max_model_len={model_len})",
                flush=True,
            )
            from vllm import LLM

            t0 = time.monotonic()
            llm = LLM(
                model=str(a.model),
                tensor_parallel_size=a.tp,
                dtype="bfloat16",
                max_model_len=model_len,
                gpu_memory_utilization=a.gpu_memory_utilization,
                limit_mm_per_prompt={"image": 0, "video": 0},
                trust_remote_code=False,
                enforce_eager=a.enforce_eager,
                disable_custom_all_reduce=a.rocm,
                **scheduler_options,
            )
            load_sec = time.monotonic() - t0
            print(f"[shard {a.shard_index}/{a.num_shards}] Engine loaded in {load_sec:.2f}s", flush=True)

        for part in a.partitions:
            all_prompts, prompts, p_out, pending = work[part]
            pids, pstats = tokenized[part]
            vllm_inputs = [{"prompt_token_ids": ids} for ids in pids]
            for mode in modes_for_partition(a, part):
                mode_dir = (
                    p_out / mode if a.num_shards == 1 else p_out / mode / f"shard-{a.shard_index}-of-{a.num_shards}"
                )
                mode_dir.mkdir(parents=True, exist_ok=True)
                raw_path = mode_dir / "raw.jsonl"
                gen_sec = 0.0
                if mode in pending:
                    from vllm import SamplingParams

                    sp = (
                        SamplingParams(
                            n=1,
                            temperature=0.0,
                            max_tokens=a.max_tokens,
                            stop_token_ids=list(STOP_TOKEN_IDS),
                            skip_special_tokens=False,
                            include_stop_str_in_output=False,
                        )
                        if mode == "greedy"
                        else SamplingParams(
                            n=SAMPLE_COUNTS[mode],
                            temperature=a.temperature,
                            top_p=a.top_p,
                            seed=a.seed,
                            max_tokens=a.max_tokens,
                            stop_token_ids=list(STOP_TOKEN_IDS),
                            skip_special_tokens=False,
                            include_stop_str_in_output=False,
                        )
                    )
                    raw_rows, gen_sec = generate_raw_batches(llm, tok, prompts, vllm_inputs, sp, mode_dir, a)
                    raw_temporary = raw_path.with_suffix(".part")
                    write_jsonl(raw_temporary, raw_rows)
                    raw_temporary.replace(raw_path)
                    tok_sum = sum(r["completion_tokens"] for r in raw_rows)
                    write_json(
                        mode_dir / "shard-meta.json",
                        {
                            "partition": part,
                            "mode": mode,
                            "shard_index": a.shard_index,
                            "num_shards": a.num_shards,
                            "prompts": len(prompts),
                            "traces": len(raw_rows),
                            "raw_sha256": digest(raw_path),
                            "generated_tokens": tok_sum,
                            "engine_load_seconds": round(load_sec, 3),
                            "generation_seconds": round(gen_sec, 3),
                            "tokens_per_second": round(tok_sum / max(gen_sec, 1e-6), 2),
                            "gpu_indices": indices,
                            "gpu_uuids": uuids,
                        },
                    )
                    print(
                        f"[shard {a.shard_index}/{a.num_shards} {part}/{mode}] {len(raw_rows)} traces "
                        f"({tok_sum} tok) in {gen_sec:.2f}s ({tok_sum / max(gen_sec, 1e-6):.1f} tok/s)",
                        flush=True,
                    )
                else:
                    raw_rows = read_jsonl(raw_path)
                    print(f"[{part}/{mode}] reusing existing {len(raw_rows)} traces from {raw_path}", flush=True)

                if a.num_shards == 1 and not a.raw_only:
                    total_gen_tokens = sum(r["completion_tokens"] for r in raw_rows)
                    verify_completions(
                        SimpleNamespace(
                            data=a.data,
                            partition=part,
                            raw=raw_path,
                            out=mode_dir,
                            filter_backtracking=(part == "train"),
                        )
                    )
                    audit_rows = read_jsonl(mode_dir / "audit.jsonl")
                    verified_rows = read_jsonl(mode_dir / "answer-verified.jsonl")
                    detailed = detailed_report(all_prompts, raw_rows, audit_rows, verified_rows)
                    report = {
                        "model": str(a.model.resolve()),
                        "partition": part,
                        "mode": mode,
                        "teacher_style": a.teacher_style,
                        "teacher_system_prompt": COMPACT_TEACHER_SYSTEM if a.teacher_style == "compact" else None,
                        "enable_thinking": False,
                        "max_tokens": a.max_tokens,
                        "gpu_indices": indices,
                        "gpu_uuids": uuids,
                        "engine_load_seconds": round(load_sec, 3),
                        "generation_seconds": round(gen_sec, 3),
                        "generated_tokens": total_gen_tokens,
                        "tokens_per_second": round(total_gen_tokens / gen_sec, 2) if gen_sec > 0 else None,
                        "prompt_tokens": pstats,
                        "slices": detailed,
                    }
                    write_json(mode_dir / "rollout-report.json", report)
                    print(f"[{part}/{mode}] all summary:", json.dumps(detailed["all"], indent=2), flush=True)
    finally:
        for lease in leases:
            lease.close()


def run_merge(a):
    from experiment import write_json
    from qwen_math_cot_v2 import install_latex_parser, verify_completions

    install_latex_parser()
    plan = json.loads((a.data / "plan.json").read_text())
    for part in a.partitions:
        prompt_file = a.data / f"{part}-prompts.jsonl"
        if digest(prompt_file) != plan["sha256"][prompt_file.name]:
            raise ValueError(f"Prompt file SHA256 does not match plan.json for {part}")
        all_prompts = read_jsonl(prompt_file)
        order = {r["id"]: idx for idx, r in enumerate(all_prompts)}
        p_out = part_out_dir(a, part)

        for mode in modes_for_partition(a, part):
            mode_dir = p_out / mode
            merged_rows = []
            shard_metas = []
            for s in range(a.num_shards):
                sdir = mode_dir / f"shard-{s}-of-{a.num_shards}"
                merged_rows.extend(read_jsonl(sdir / "raw.jsonl"))
                meta_file = sdir / "shard-meta.json"
                if meta_file.is_file():
                    shard_metas.append(json.loads(meta_file.read_text()))
            expected = len(all_prompts) * SAMPLE_COUNTS[mode]
            if len(merged_rows) != expected:
                raise ValueError(f"Expected {expected} merged rows for {part}/{mode}, got {len(merged_rows)}")
            merged_rows.sort(key=lambda r: (order[r["id"]], r["sample"]))
            raw_path = mode_dir / "raw.jsonl"
            write_jsonl(raw_path, merged_rows)

            verify_completions(
                SimpleNamespace(
                    data=a.data,
                    partition=part,
                    raw=raw_path,
                    out=mode_dir,
                    filter_backtracking=(part == "train"),
                )
            )
            audit_rows = read_jsonl(mode_dir / "audit.jsonl")
            verified_rows = read_jsonl(mode_dir / "answer-verified.jsonl")
            detailed = detailed_report(all_prompts, merged_rows, audit_rows, verified_rows)
            total_gen_tokens = sum(r["completion_tokens"] for r in merged_rows)
            max_gen_sec = max((m["generation_seconds"] for m in shard_metas), default=0.0)
            report = {
                "model": str(a.model.resolve()) if a.model else None,
                "partition": part,
                "mode": mode,
                "teacher_style": a.teacher_style,
                "teacher_system_prompt": COMPACT_TEACHER_SYSTEM if a.teacher_style == "compact" else None,
                "enable_thinking": False,
                "max_tokens": a.max_tokens,
                "num_shards": a.num_shards,
                "shards": shard_metas,
                "generated_tokens": total_gen_tokens,
                "wall_generation_seconds": round(max_gen_sec, 3),
                "aggregate_tokens_per_second": round(total_gen_tokens / max_gen_sec, 2) if max_gen_sec > 0 else None,
                "slices": detailed,
            }
            write_json(mode_dir / "rollout-report.json", report)
            print(f"[merged {part}/{mode}] all summary:", json.dumps(detailed["all"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--partition", choices=("pilot", "train", "test"), default="pilot")
    p.add_argument("--partitions", nargs="+", choices=("pilot", "train", "test"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--devices", type=int, nargs="+")
    p.add_argument("--rocm", action="store_true", help="Reserve AMD GPUs with amd-smi. Pass physical indices with --devices.")
    p.add_argument("--shared-gpus", action="store_true", help="Use explicitly selected CUDA devices with a conservative memory cap")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument("--max-num-batched-tokens", type=int)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    p.add_argument("--teacher-style", choices=("default", "compact"), default="compact")
    p.add_argument("--modes", nargs="+", choices=SAMPLE_COUNTS, default=["sample4"])
    p.add_argument("--pilot-modes", nargs="+", choices=SAMPLE_COUNTS)
    p.add_argument("--train-modes", nargs="+", choices=SAMPLE_COUNTS)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=379)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--raw-only", action="store_true", help="Leave scoring to the caller's verifier")
    p.add_argument("--generation-batch-size", type=int, help="Write resumable batches of this many questions")
    p.add_argument("--reuse-raw", action="store_true", help="Reuse existing raw.jsonl if complete")
    a = p.parse_args()
    if a.shared_gpus and (a.rocm or not a.enforce_eager or a.gpu_memory_utilization > 0.50
                          or a.devices is None or len(a.devices) != a.tp or len(set(a.devices)) != a.tp):
        p.error("Shared GPUs require explicit CUDA devices, eager mode and at most 0.50 GPU memory utilization")
    if a.generation_batch_size is not None and a.generation_batch_size < 1:
        p.error("Generation batch size must be positive")
    if a.devices is None:
        a.devices = [0] if a.rocm else list(range(8))
    if not a.partitions:
        a.partitions = [a.partition]
    if not 0 <= a.shard_index < a.num_shards:
        p.error("Invalid shard index")
    if a.merge_only:
        run_merge(a)
    else:
        run_generate(a)


if __name__ == "__main__":
    main()

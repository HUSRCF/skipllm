"""Build the 30k WebInstruct 9B expansion and sample its Flash-Next partition."""

import argparse
import fcntl
import hashlib
import re
import signal
from collections import Counter, defaultdict
from pathlib import Path
from threading import Event

from experiment import write_json
from qwen_math_cot_api_rollout import COMPACT_TEACHER_SYSTEM, MODEL as FN_MODEL, RequestPacer, TemporaryAPIError, collect
from qwen_math_cot_rollout import build_messages
from qwen_math_cot_v3 import load_plan, question, sealed_rows
from qwen_webinstruct_api_rescue import NINE_B_SPLIT, SCIENCE, grade
from qwen_webinstruct_rollout import CAP, CONTEXT, PANEL_LOCK, REPO, load_protected_indexes, make_science_prompt
from teacher_rollouts import digest, numeric_stats, write_jsonl


OUT = SCIENCE / "expansion-v1" / "rollout-30k"
MODEL_9B = REPO / "models" / "Qwen3.5-9B"
PLAN_QUOTAS = {
    ("physics", "Senior High School"): 7200, ("physics", "University"): 4800,
    ("chemistry", "Senior High School"): 6000, ("chemistry", "University"): 2000,
    ("calculus", "University"): 7850, ("calculus", "PhD"): 150,
    ("finance", "Senior High School"): 500, ("finance", "University"): 1500,
}
FN_QUOTAS = {
    ("physics", "University"): 100, ("chemistry", "University"): 100,
    ("calculus", "University"): 60, ("calculus", "PhD"): 40,
    ("finance", "University"): 300,
}
COMPLEXITY = {
    "finance": r"\b(?:amortiz\w*|mortgage|annuit\w*|compound\w*|cash flows?|net present value|"
               r"internal rate of return|perpetuit\w*|refinanc\w*|dividend discount|duration|yield to maturity)\b",
    "physics": r"\b(?:angular momentum|elastic collision|nonuniform|induc\w*|torque|oscillat\w*|"
               r"capacit\w*|magnetic flux|moment of inertia|relativis\w*)\b",
    "chemistry": r"\b(?:stoichiometr\w*|limiting reagent|enthalp\w*|equilibri\w*|titration|"
                 r"rate constant|activation energy|electrochemical|calorimetr\w*)\b",
    "calculus": r"\b(?:differential equation|surface integral|volume integral|Taylor series|"
                r"Laplace transform|contour integral|improper integral|multiple integral|Jacobian)\b",
}
HARD_RE = {domain: re.compile(expr, re.I) for domain, expr in COMPLEXITY.items()}


def stable_rank(row):
    return hashlib.sha256(f"379:webinstruct-30k:{row['id']}".encode()).digest()


def difficulty_rank(row):
    text = row["question"]
    hints = len({word.casefold() for word in HARD_RE[row["category"]].findall(text)})
    numbers = len(re.findall(r"\b\d+(?:\.\d+)?\b", text))
    return -hints, -min(numbers, 12), -min(len(text), 1400), stable_rank(row)


def eligible_rows(rows, limit, tokenizer):
    if not limit:
        return []
    picked = []
    for start in range(0, len(rows), 128):
        examples = rows[start:start + 128]
        prompts = [make_science_prompt(row) for row in examples]
        ids = tokenizer.apply_chat_template(
            [build_messages(row, "compact") for row in prompts], tokenize=True,
            add_generation_prompt=True, enable_thinking=False, return_dict=False,
        )
        for example, prompt, tokens in zip(examples, prompts, ids, strict=True):
            if len(tokens) + CAP > CONTEXT:
                continue
            prompt["teacher_prompt_tokens"] = len(tokens)
            key = {name: example[name] for name in ("id", "answer", "answer_type")}
            picked.append((prompt, key))
            if len(picked) == limit:
                return picked
    raise ValueError(f"Could only select {len(picked)}/{limit} eligible rows")


def save_selection(directory, pairs, recipe, *, rocm_prompts=False):
    directory.mkdir()
    prompts, keys = zip(*pairs, strict=True)
    write_jsonl(directory / "train-prompts.jsonl", prompts)
    write_jsonl(directory / "train-key.jsonl", keys)
    files = ["train-prompts.jsonl", "train-key.jsonl"]
    if rocm_prompts:
        alternate = directory / "rollout-prompts.jsonl"
        alternate.hardlink_to(directory / "train-prompts.jsonl")
        files.append(alternate.name)
    write_json(directory / "plan.json", {
        **recipe, "questions": len(prompts), "by_domain": dict(Counter(row["category"] for row in prompts)),
        "by_stratum": dict(Counter(f"{row['category']}/{row['level']}" for row in prompts)),
        "prompt_tokens": numeric_stats([row["teacher_prompt_tokens"] for row in prompts]),
        "sha256": {name: digest(directory / name) for name in files},
    })


def prepare(out, model):
    from transformers import AutoTokenizer

    from qwen_v3_tonight_three_stage import UnifiedTemplateAwareHoldouts, canonical_tokens_v2

    existing, external = load_protected_indexes(PANEL_LOCK)
    holdout_hash = digest(PANEL_LOCK / "plan.json")
    nine_b = load_plan(NINE_B_SPLIT / "sft-split-plan.json")
    subval_name = "subval-300.jsonl"
    val_stems = [question(row).rsplit("\nSolution:", 1)[0]
                 for row in sealed_rows(NINE_B_SPLIT, nine_b, subval_name)]
    extra = UnifiedTemplateAwareHoldouts([
        ("9b-subval", {"questions": len(val_stems), "sha256": nine_b["sha256"][subval_name]}, val_stems),
    ])
    prior_train = {canonical_tokens_v2(question(row).rsplit("\nSolution:", 1)[0])
                   for row in sealed_rows(NINE_B_SPLIT, nine_b, "train-sft-top2.jsonl")}
    expansion = SCIENCE / "expansion-v1"
    pool = expansion / "pool"
    pool_plan = load_plan(pool / "plan.json")
    pilot = SCIENCE / "pilot-2000" / "selection"
    pilot_plan = load_plan(pilot / "plan.json")
    qualified = expansion / "qualified-pilot"
    qualification = load_plan(qualified / "qualification.json")
    if (holdout_hash != pool_plan["external_holdout_lock_sha256"]
            or holdout_hash != qualification["external_holdout_lock_sha256"]
            or qualification["pool_plan_sha256"] != digest(pool / "plan.json")):
        raise ValueError("The eligible pool and qualified pilot have different holdout receipts")
    rejected_pilot = {row["id"] for row in sealed_rows(qualified, qualification, "excluded-pilot-questions.jsonl")}
    reuse_ids = {row["id"] for row in sealed_rows(pilot, pilot_plan, "train-prompts.jsonl")
                 if row["id"] not in rejected_pilot}
    available, reuse, exclusions = defaultdict(list), defaultdict(list), Counter()
    for row in sealed_rows(pool, pool_plan, "eligible-questions.jsonl"):
        stratum = row["category"], row["level"]
        if stratum not in PLAN_QUOTAS:
            continue
        stem = row["question"]
        if match := extra.match(stem) or external.match(stem) or existing.match(stem):
            exclusions[f"{match[0]}@{match[1]}"] += 1
            continue
        if canonical_tokens_v2(stem) in prior_train:
            exclusions["9b-existing-train-canonical"] += 1
            continue
        destination = reuse if row["id"] in reuse_ids else available
        destination[stratum].append(row)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    fn, local, reused = [], [], []
    for stratum, total in PLAN_QUOTAS.items():
        candidates = available[stratum]
        fn_part = eligible_rows(sorted(candidates, key=difficulty_rank), FN_QUOTAS.get(stratum, 0), tokenizer)
        fn_ids = {row["id"] for row, _ in fn_part}
        prior = reuse[stratum]
        local_count = total - len(fn_part) - len(prior)
        if local_count < 0:
            raise ValueError(f"Too many reused examples for {stratum}")
        local.extend(eligible_rows(sorted((row for row in candidates if row["id"] not in fn_ids), key=stable_rank),
                                   local_count, tokenizer))
        fn.extend(fn_part)
        reused.extend({"id": row["id"], "category": row["category"], "level": row["level"]} for row in prior)
    selected = [row["id"] for row, _ in local + fn] + [row["id"] for row in reused]
    if len(selected) != 30_000 or len(set(selected)) != len(selected):
        raise ValueError("Selected 30k includes duplicate question IDs")
    out.mkdir(parents=True, exist_ok=False)
    # Interleave domains by a deterministic hash to balance shards and early batches.
    local.sort(key=lambda pair: stable_rank(pair[0]))
    fn.sort(key=lambda pair: stable_rank(pair[0]))
    recipe = {"context": CONTEXT, "generation_cap": CAP, "temperature": 0.7, "top_p": 0.95,
              "external_holdout_lock_sha256": holdout_hash, "holdout_policy": existing.POLICY,
              "pool_plan_sha256": digest(pool / "plan.json")}
    save_selection(out / "9b-selection", local, {
        **recipe, "teacher": "Qwen3.5-9B", "samples_per_question": 2,
        "rollout_origin": "webinstruct_9b_expansion", "model_config_sha256": digest(model / "config.json"),
    }, rocm_prompts=True)
    save_selection(out / "fn-selection", fn, {
        **recipe, "teacher": f"amd/{FN_MODEL}", "samples_per_question": 1,
        "rollout_origin": "webinstruct_9b_amd_flash_next_direct",
        "teacher_system": COMPACT_TEACHER_SYSTEM, "chat_template_kwargs": {"enable_thinking": False},
    })
    write_jsonl(out / "reused-pilot-ids.jsonl", reused)
    result = {
        **recipe, "questions": 30_000, "local_9b_new": len(local), "flash_next_direct": len(fn),
        "reused_9b_pilot": len(reused), "protected_panels": existing.panels | external.panels | extra.panels,
        "nine_b_training_sha256": nine_b["sha256"]["train-sft-top2.jsonl"], "extra_exclusions": dict(exclusions),
        "pilot_qualification_sha256": digest(qualified / "qualification.json"),
        "sha256": {name: digest(out / name) for name in ("9b-selection/plan.json", "fn-selection/plan.json",
                                                       "reused-pilot-ids.jsonl")},
    }
    write_json(out / "plan.json", result)
    print({key: result[key] for key in ("questions", "local_9b_new", "flash_next_direct", "reused_9b_pilot")}, flush=True)


def sample_api(args):
    registry = load_plan(args.out / "plan.json")
    selection = args.out / "fn-selection"
    if (registry["sha256"]["fn-selection/plan.json"] != digest(selection / "plan.json")
            or registry["external_holdout_lock_sha256"] != digest(PANEL_LOCK / "plan.json")):
        raise ValueError("API inputs no longer match the locked 30k plan")
    plan = load_plan(selection / "plan.json")
    prompts = sealed_rows(selection, plan, "train-prompts.jsonl")
    if len(prompts) != registry["flash_next_direct"] or any(
        row["partition"] != "train" or row["source_split"] != "train"
        or [m["role"] for m in row["messages"]] != ["user"] for row in prompts
    ):
        raise ValueError("Invalid train-only API selection")
    directory = args.out / "flash-next"
    directory.mkdir(exist_ok=True)
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with (directory / "run.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raw = directory / "raw.jsonl"
        try:
            complete = collect(raw, prompts, plan, args.workers, RequestPacer(args.requests_per_minute),
                               stop, defer_transient=True)
        except TemporaryAPIError as error:
            print(error, flush=True)
            raise SystemExit(75) from None
        if not complete:
            raise SystemExit(75)
        args.out = directory
        grade(args, selection, raw, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "sample-api"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--tokenizer", type=Path, default=MODEL_9B)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--requests-per-minute", type=int, default=19)
    args = parser.parse_args()
    if args.workers < 1 or args.requests_per_minute < 1:
        parser.error("Workers and requests per minute must be positive")
    if args.mode == "prepare":
        prepare(args.out, args.tokenizer)
    else:
        sample_api(args)


if __name__ == "__main__":
    main()

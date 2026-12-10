"""Sample Flash-Next on deduplicated WebInstruct questions missed by the 9B pilot."""

import argparse
import fcntl
import hashlib
import signal
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from threading import Event

from experiment import write_json
from qwen_math_cot_api_rollout import API_PATH, COMPACT_TEACHER_SYSTEM, HOST, MODEL, RequestPacer, collect
from qwen_math_cot_v2 import sanitize_inline_breaks
from qwen_math_cot_v3 import load_plan, question, sealed_rows
from qwen_webinstruct_rollout import CAP, PANEL_LOCK, REPO, RESULTS, load_protected_indexes
from teacher_rollouts import digest, write_jsonl


SCIENCE = RESULTS / "qwen35-webinstruct-science"
NINE_B_SPLIT = RESULTS / "qwen35-9b-native-probe-20261206" / "split"
ORIGIN = "webinstruct_9b_amd_flash_next"
DOMAINS = ("physics", "chemistry", "calculus")


def prepare(out, per_domain):
    from qwen_v3_tonight_three_stage import UnifiedTemplateAwareHoldouts, canonical_tokens_v2

    existing, external = load_protected_indexes(PANEL_LOCK)
    nine_b = load_plan(NINE_B_SPLIT / "sft-split-plan.json")
    subval_name = "subval-300.jsonl"
    val_stems = [question(row).rsplit("\nSolution:", 1)[0]
                 for row in sealed_rows(NINE_B_SPLIT, nine_b, subval_name)]
    nine_b_holdout = UnifiedTemplateAwareHoldouts([
        ("9b-subval", {"questions": len(val_stems), "sha256": nine_b["sha256"][subval_name]}, val_stems),
    ])
    train_name = "train-sft-top2.jsonl"
    prior_train = {canonical_tokens_v2(question(row).rsplit("\nSolution:", 1)[0])
                   for row in sealed_rows(NINE_B_SPLIT, nine_b, train_name)}

    pilot = SCIENCE / "pilot-2000"
    selection = pilot / "selection"
    checked = pilot / "verification-v2"
    qualified = SCIENCE / "expansion-v1" / "qualified-pilot"
    selection_plan = load_plan(selection / "plan.json")
    grade_plan = load_plan(checked / "report.json")
    qualified_plan = load_plan(qualified / "qualification.json")
    panel_sha = digest(PANEL_LOCK / "plan.json")
    if (grade_plan["selection_sha256"] != digest(selection / "plan.json")
            or qualified_plan["external_holdout_lock_sha256"] != panel_sha
            or qualified_plan["initial_grade_report_sha256"] != digest(checked / "report.json")):
        raise ValueError("The prior rollout and post-dedup receipts do not match")
    prompts = {row["id"]: row for row in sealed_rows(selection, selection_plan, "train-prompts.jsonl")}
    keys = {row["id"]: row for row in sealed_rows(selection, selection_plan, "train-key.jsonl")}
    excluded = {row["id"] for row in sealed_rows(qualified, qualified_plan, "excluded-pilot-questions.jsonl")}
    accepted = {row["id"] for row in sealed_rows(qualified, qualified_plan, "answer-verified.jsonl")}
    judgments = defaultdict(list)
    for row in sealed_rows(checked, grade_plan, "audit.jsonl"):
        judgments[row["id"]].append(row)

    groups, skipped = defaultdict(list), Counter()
    for qid, traces in judgments.items():
        if (qid in excluded or qid in accepted or {t["sample"] for t in traces} != {0, 1}
                or not all(t["status"].startswith("wrong_") for t in traces)):
            continue
        prompt = prompts[qid]
        stem = question(prompt)
        if match := external.match(stem) or existing.match(stem) or nine_b_holdout.match(stem):
            rule, panel = match
            skipped[f"{rule}@{panel}"] += 1
            continue
        if canonical_tokens_v2(stem) in prior_train:
            skipped["9b-existing-train-canonical"] += 1
            continue
        if (qid.split(":")[1] != "train" or prompt["partition"] != "train" or prompt["source_split"] != "train"
                or [message["role"] for message in prompt["messages"]] != ["user"]):
            raise ValueError(f"Invalid source partition for API request: {qid}")
        groups[prompt["category"]].append(qid)

    selected, roster = [], []
    for domain in DOMAINS:
        group = sorted(groups[domain], key=lambda qid: hashlib.sha256(f"379:fn-rescue:{qid}".encode()).digest())
        if len(group) < per_domain:
            raise ValueError(f"Only {len(group)} eligible questions in {domain}")
        selected.extend(group[:per_domain])
        roster.extend({"id": qid, "category": domain} for qid in group)
    files = {"train-prompts.jsonl": [prompts[qid] for qid in selected],
             "train-key.jsonl": [keys[qid] for qid in selected], "eligible-wrong-ids.jsonl": roster}
    plan_file = out / "plan.json"
    plan = {
        "scope": "9B science self-distillation supplement, pilot questions answered incorrectly on both 9B draws",
        "external_holdout_lock_sha256": panel_sha, "holdout_policy": existing.POLICY,
        "protected_panels": existing.panels | external.panels | nine_b_holdout.panels,
        "nine_b_training_sha256": nine_b["sha256"][train_name],
        "nine_b_pilot_report_sha256": digest(checked / "report.json"),
        "eligibility": {domain: len(groups[domain]) for domain in DOMAINS},
        "extra_exclusions": dict(skipped), "pilot_questions_per_domain": per_domain,
        "endpoint": f"https://{HOST}{API_PATH}", "teacher": MODEL,
        "teacher_system": COMPACT_TEACHER_SYSTEM,
        "rollout_origin": ORIGIN, "generation_cap": CAP, "samples_per_question": 1,
        "temperature": 0.7, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": False},
    }
    if not plan_file.is_file():
        out.mkdir(exist_ok=False)
        for name, rows in files.items():
            write_jsonl(out / name, rows)
        plan["sha256"] = {name: digest(out / name) for name in files}
        write_json(plan_file, plan)
    else:
        for name in files:
            if sealed_rows(out, load_plan(plan_file), name) != files[name]:
                raise ValueError(f"The saved API queue changed: {name}")
        plan["sha256"] = {name: digest(out / name) for name in files}
        if plan != load_plan(plan_file):
            raise ValueError("The saved API recipe changed")
    return files["train-prompts.jsonl"], plan


def grade(args, selection, raw, plan):
    from transformers import AutoTokenizer

    from qwen_math_cot_v2 import read_jsonl

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = read_jsonl(raw)
    cuts = 0
    for row in rows:
        text = sanitize_inline_breaks(row["text"]).strip()
        row["text"] = text
        row["provider_completion_tokens"] = row["completion_tokens"]
        row["completion_tokens"] = len(tokenizer.encode(text, add_special_tokens=False)) + 1 if text else 0
        cuts += row["finish_reason"] == "length"
    path = args.out / "grade-input"
    path.mkdir(exist_ok=True)
    write_jsonl(path / "raw.jsonl", rows)
    write_json(path / "shard-meta.json", {
        "model": MODEL, "generation_cap": CAP, "origin": ORIGIN, "source_raw_sha256": digest(raw),
        "requests": len(rows), "samples_per_question": plan["samples_per_question"], "response_truncations": cuts,
        "provider_reasoning_reported": sum(bool(row.get("reasoning_content")) for row in rows),
        "grades_use_visible_tokens_plus_end_marker": True, "selection_plan_sha256": digest(selection / "plan.json"),
    })
    checked = args.out / "verification"
    if (checked / "report.json").is_file():
        saved = load_plan(checked / "report.json")
        if (saved["selection_sha256"] != digest(selection / "plan.json")
                or saved["shards"][0]["raw_sha256"] != digest(path / "raw.jsonl")):
            raise ValueError("Saved score report belongs to a different rollout")
        return
    subprocess.run([sys.executable, str(REPO / "qwen_webinstruct_verify.py"), "--selection", str(selection),
                    "--shards", str(path / "raw.jsonl"), "--out", str(checked), "--workers", "4"], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, default=REPO / "models/Qwen3.5-9B")
    p.add_argument("--per-domain", type=int, default=16)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--requests-per-minute", type=int, default=19)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if min(args.per_domain, args.workers, args.requests_per_minute) < 1:
        p.error("Counts and rate must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with (args.out / "run.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        selection = args.out / "selection"
        prompts, plan = prepare(selection, args.per_domain)
        print(f"Prepared {len(prompts)} pilot questions from {sum(plan['eligibility'].values())} deduplicated failures",
              flush=True)
        if args.prepare_only:
            return
        raw = args.out / "raw.jsonl"
        if not collect(raw, prompts, plan, args.workers, RequestPacer(args.requests_per_minute), stop):
            raise SystemExit(75)
        grade(args, selection, raw, plan)


if __name__ == "__main__":
    main()

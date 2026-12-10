"""Select and verify compact STEM rollouts from the WebInstruct-verified training split."""

import argparse
import hashlib
import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from experiment import write_json
from qwen_math_cot_rollout import build_messages
from qwen_math_cot_v2 import CONTROLS, DIAGRAM, make_prompt, read_jsonl, sanitize_inline_breaks
from qwen_math_cot_v3 import load_plan, question, sealed_rows
from qwen_math_cot_v3_expand import CHOICES, PROOF
from teacher_rollouts import digest, numeric_stats, write_jsonl


REPO = Path(__file__).resolve().parent
DATA = Path("/data/zhuoxu/datasets/skipllm-math-cot")
RESULTS = REPO / "results"
V4_INPUTS = RESULTS / "qwen35-v4-source-preflight-20261204"
PRIOR_SPLIT = (RESULTS / "qwen35-v3-tonight-pipeline" / "stage3-p0-and-v4-stream"
               / "v4-rebuilt-template-aware")
REVISION = "f071a521ab72b9a114a04a972297db86b113ad23"
SOURCE = DATA / "sources" / "webinstruct-verified" / REVISION / "train.parquet"
SOURCE_SHA = "e55a8e985e18e378e4cee9059442e94ed3e8d0f6280c4b3c6e0b2231982fc975"
PANEL_LOCK = DATA / "webinstruct-science-holdouts-v1"
ANSWER_TYPES = frozenset(("Integer", "Float", "Fraction", "Percentage", "Expression"))
CALCULUS = re.compile(
    r"\b(?:integrals?|integration|integrat(?:e|ing)|anti-?derivatives?|derivatives?|"
    r"differentiation|differentiate|calculus|(?:Taylor|Maclaurin) (?:series|expansion)|"
    r"gradient|Jacobian|Hessian|Laplacian|(?:divergence|Green's|Stokes'?|fundamental) theorem|"
    r"differential equations?|(?:evaluate|compute|find|determine) (?:the )?limit)\b"
    r"|\\(?:int|iint|iiint|oint|lim|partial)\b", re.I,
)
MISSING_MEDIA = re.compile(r"<img\b|\[asy\]|\[image\]|\{\s*image\s*\}", re.I)
CHOICE_KEY = re.compile(r"^\s*(?:\(?[A-E]\)?\s*[:.)]|[①②③④⑤⑥⑦⑧⑨⑩])")
CAP = 512
CONTEXT = 1024
SEED = 379
PILOT_QUOTAS = {
    ("physics", "Senior High School"): 400,
    ("physics", "University"): 400,
    ("chemistry", "Senior High School"): 300,
    ("chemistry", "University"): 300,
    ("calculus", "University"): 580,
    ("calculus", "PhD"): 20,
}


def select_domain(row):
    source = row["category"]
    if source in ("Physics", "Chemistry", "Finance"):
        return source.lower()
    if source == "Mathematics" and CALCULUS.search(row["question"] or ""):
        return "calculus"
    return None


def clean_source(text):
    return sanitize_inline_breaks(html.unescape(text).replace("{eq}", "$").replace("{/eq}", "$")).strip()


def make_science_prompt(example):
    row = make_prompt(example, "train")
    header, separator, stem = row["messages"][0]["content"].partition("\n\nQuestion: ")
    content = header + " Include the requested units for dimensional answers." + separator + stem
    row["messages"][0]["content"] = content
    row["student_prompt"] = content + "\nSolution:"
    row["answer_type"] = example["answer_type"]
    return row


def load_protected_indexes(registry):
    from qwen_v3_tonight_three_stage import UnifiedTemplateAwareHoldouts, build_all_protected_holdouts

    plan = load_plan(registry / "plan.json")
    if plan["dedup_policy"] != UnifiedTemplateAwareHoldouts.POLICY:
        raise ValueError("External holdout registry uses a different matching policy")
    sources = load_plan(registry / "sources.json")
    if digest(registry / "sources.json") != plan["sha256"]["sources.json"]:
        raise ValueError("External holdout source metadata changed")
    stems = defaultdict(list)
    for row in sealed_rows(registry, plan, "stems.jsonl"):
        stems[row["panel"]].append(row["question"])
    if {name: len(rows) for name, rows in stems.items()} != plan["external_panels"]:
        raise ValueError("External holdout registry row counts do not match the plan")
    external = UnifiedTemplateAwareHoldouts([(name, sources[name], rows) for name, rows in stems.items()])
    existing = build_all_protected_holdouts()
    historical = load_plan(PRIOR_SPLIT / "sft-split-plan.json")["protected_panels"]
    if {name: panel["questions"] for name, panel in existing.panels.items()} != historical:
        raise ValueError("Existing protected panel sizes differ from the v4 template-aware registry")
    return existing, external


def prepare(args):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    sys.path.insert(0, str(V4_INPUTS))
    from post_audit import CHOICE_REFERENCE, INLINE_LABEL, OPTION_LINE, quarantine
    from public_dedup import canonical_tokens
    from qwen_v3_tonight_three_stage import canonical_tokens_v2

    source_sha = digest(args.source)
    if source_sha != SOURCE_SHA:
        raise ValueError("WebInstruct train parquet SHA256 differs from the selected revision")
    existing, external = load_protected_indexes(args.panel_lock)
    _, quarantine_stems, quarantine_sources = quarantine(REPO, DATA)
    split_plan = load_plan(PRIOR_SPLIT / "sft-split-plan.json")
    split_name = "train-sft-top2.jsonl"
    prior = {
        canonical_tokens_v2(question(row).rsplit("\nSolution:", 1)[0])
        for row in sealed_rows(PRIOR_SPLIT, split_plan, split_name)
    }
    buckets, exclusions = defaultdict(list), defaultdict(Counter)
    source_counts, seen = Counter(), {}
    for batch in pq.ParquetFile(args.source).iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            domain = select_domain(row)
            if domain is None or row["answer_type"] not in ANSWER_TYPES:
                continue
            source_counts[domain] += 1
            stem, answer = (clean_source(row[k] or "") for k in ("question", "answer"))
            if not stem or not answer or CONTROLS.search(stem) or CONTROLS.search(answer):
                exclusions[domain]["missing_or_control"] += 1
                continue
            if MISSING_MEDIA.search(stem + "\n" + answer) or DIAGRAM.search(stem):
                exclusions[domain]["missing_media"] += 1
                continue
            options = set(INLINE_LABEL.findall(stem))
            if (CHOICE_KEY.match(answer) or CHOICES.search(stem) or CHOICE_REFERENCE.search(stem)
                    or len(options) >= 3 or len(OPTION_LINE.findall(stem)) >= 3):
                exclusions[domain]["choice"] += 1
                continue
            if PROOF.search(stem):
                exclusions[domain]["proof"] += 1
                continue
            canonical = canonical_tokens_v2(stem)
            if not canonical:
                exclusions[domain]["empty_stem"] += 1
                continue
            if match := external.match(stem) or existing.match(stem):
                rule, panel = match
                exclusions[domain][f"{rule}@{panel}"] += 1
                continue
            if canonical in prior:
                exclusions[domain]["prior_training_exact"] += 1
                continue
            if canonical_tokens(stem) in quarantine_stems:
                exclusions[domain]["quarantined_reference"] += 1
                continue
            if canonical in seen:
                previous = seen[canonical]
                if previous["answer"] != answer:
                    previous["conflicting_reference"] = True
                exclusions[domain]["duplicate_in_source"] += 1
                continue
            example = {"id": f"webinstruct-science:train:{row['id']}", "dataset": "webinstruct_science",
                       "source_split": "train", "category": domain, "level": row["difficulty"],
                       "question": stem, "answer": answer, "answer_type": row["answer_type"]}
            seen[canonical] = example
            buckets[domain, row["difficulty"]].append(example)

    eligible, prompts, keys = [], [], []
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    for stratum, candidates in sorted(buckets.items()):
        candidates.sort(key=lambda row: hashlib.sha256(f"{SEED}:{row['id']}".encode()).digest())
        quota = PILOT_QUOTAS.get(stratum, 0)
        count = 0
        for row in candidates:
            if row.get("conflicting_reference"):
                exclusions[stratum[0]]["conflicting_reference"] += 1
                continue
            eligible.append(row)
            if count >= quota:
                continue
            prompt = make_science_prompt(row)
            token_ids = tok.apply_chat_template(build_messages(prompt, "compact"), tokenize=True,
                                                add_generation_prompt=True, enable_thinking=False,
                                                return_dict=False)
            if len(token_ids) + CAP > CONTEXT:
                exclusions[stratum[0]]["pilot_prompt_too_long"] += 1
                continue
            prompt["teacher_prompt_tokens"] = len(token_ids)
            prompts.append(prompt)
            keys.append({"id": row["id"], "answer": row["answer"], "answer_type": row["answer_type"]})
            count += 1
        if count != quota:
            raise ValueError(f"Could only select {count}/{quota} questions from {stratum}")

    if len(prompts) != sum(PILOT_QUOTAS.values()) or len({row['id'] for row in eligible}) != len(eligible):
        raise ValueError("Missing pilot strata or nonunique source identifiers")
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "eligible-questions.jsonl", eligible)
    write_jsonl(args.out / "train-prompts.jsonl", prompts)
    write_jsonl(args.out / "train-key.jsonl", keys)
    report = {
        "dataset": "TIGER-Lab/WebInstruct-verified", "revision": REVISION, "source_sha256": source_sha,
        "seed": SEED, "context": CONTEXT, "max_new_tokens": CAP, "samples_per_question": 2,
        "model": str(args.model.resolve()), "source_counts": dict(source_counts),
        "eligible_counts": dict(Counter(row["category"] for row in eligible)),
        "exclusions": {group: dict(counts) for group, counts in exclusions.items()},
        "pilot_counts": {f"{domain}/{level}": count for (domain, level), count in PILOT_QUOTAS.items()},
        "teacher_prompt_tokens": numeric_stats([row["teacher_prompt_tokens"] for row in prompts]),
        "holdout_policy": existing.POLICY, "existing_holdouts": existing.panels, "external_holdouts": external.panels,
        "external_holdout_lock_sha256": digest(args.panel_lock / "plan.json"),
        "prior_training_sha256": split_plan["sha256"][split_name], "quarantine_sources": quarantine_sources,
        "sha256": {path.name: digest(path) for path in args.out.glob("*.jsonl")},
    }
    write_json(args.out / "plan.json", report)
    print(json.dumps({k: report[k] for k in ("eligible_counts", "pilot_counts", "teacher_prompt_tokens")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--model", type=Path, default=REPO / "models/Qwen3.5-9B")
    parser.add_argument("--panel-lock", type=Path, default=PANEL_LOCK)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()

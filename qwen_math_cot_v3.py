"""Prepare and verify the registered-v3 math CoT supplement to frozen v2."""

import argparse
import hashlib
import json
import re
import signal
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pyarrow as pa

from experiment import write_json
from qwen_math_cot_v2 import (
    BACKTRACK_RE,
    CONTROLS,
    DIAGRAM,
    FINAL,
    PCT_QUESTION_RE,
    install_latex_parser,
    keyed,
    last_boxed,
    make_prompt,
    normalize,
    numeric_value,
    read_jsonl,
    sanitize_inline_breaks,
    strip_math_units_and_formatting,
    verify_math,
)
from teacher_rollouts import digest, write_jsonl


SAMPLES = 4
GENERATION_CAP = 768
ACCEPTANCE_CAP = 512
STUDENT_CONTEXT = 1024
CORRECT = {"answer_verified", "duplicate_correct_trace"}
SELF_CORRECTION = re.compile(
    r"(?:(?:^|\n)[ \t]*|[,;—–-]\s*|[.!?]\s+)wait\s*(?:[,:!?—–.\n]|a\s+(?:second|minute|moment)"
    r"|let(?:'s|\s+me)\b)|\?\s*no\b|\b(?:re-?check|re-?calculate|mistake|wrong|oops|"
    r"check again|rethink|doesn['’]t match|none of the options)\b",
    re.I,
)
ALTERNATIVE = re.compile(r"\balternatively\b", re.I)
NEW_ALTERNATIVE_LINE = re.compile(r"\n[ \t]*alternatively\b", re.I)
MATH_SPACING = re.compile(r"\\[,!;:]")
WORD_LABEL = re.compile(r"\\(?:text|mathrm|mbox)\{([a-zA-Z][a-zA-Z -]*)\}")
ASSIGNMENT = re.compile(r"([A-Za-z])\s*=\s*([^=]+)")
BASE_NOTATION = re.compile(r"([0-9A-Fa-f]+)_(?:\{([0-9]+)\}|([0-9]+))")
MULTIPLE_ROOTS = re.compile(r"\b(?:roots|solutions|all (?:the )?values|solution set)\b", re.I)


def load_plan(path):
    return json.loads(path.read_text())


def stem_digest(text):
    return hashlib.sha256(normalize(sanitize_inline_breaks(text)).encode()).hexdigest()


def question(row):
    return row["messages"][0]["content"].split("\n\nQuestion: ", 1)[1]


def sealed_rows(directory, plan, name):
    path = directory / name
    if digest(path) != plan["sha256"][name]:
        raise ValueError(f"SHA256 mismatch for {path}")
    return read_jsonl(path)


def prepare(args):
    v2 = load_plan(args.v2 / "plan.json")
    train = sealed_rows(args.v2, v2, "train-prompts.jsonl")
    pilot = sealed_rows(args.v2, v2, "pilot-prompts.jsonl")
    keys = {row["id"]: row for row in sealed_rows(args.v2, v2, "train-key.jsonl")}
    forbidden = {stem_digest(question(row)) for row in train + pilot}

    # Derive the exclusion fingerprints from the pinned public sources. The
    # sealed v2 test prompt and key files are never inputs to this command.
    source_paths = {}
    for name in ("math", "mathqa", "gsm8k_test"):
        source = v2["sources"][name]
        path = Path(source["path"])
        if digest(path) != source["sha256"]:
            raise ValueError(f"Source SHA256 mismatch for {path}")
        source_paths[name] = path
    with ZipFile(source_paths["mathqa"]) as archive:
        for split in ("dev", "test"):
            forbidden.update(stem_digest(row["Problem"]) for row in json.loads(archive.read(f"{split}.json")))
    with pa.memory_map(str(source_paths["gsm8k_test"]), "r") as source:
        for batch in pa.ipc.open_stream(source):
            forbidden.update(stem_digest(stem) for stem in batch.column("question").to_pylist())

    excluded = Counter()
    levels = []
    with ZipFile(source_paths["math"]) as archive:
        members = [PurePosixPath(name) for name in sorted(archive.namelist())]
        for entry in members:
            if len(entry.parts) == 4 and entry.parts[:2] == ("MATH", "test") and entry.suffix == ".json":
                forbidden.add(stem_digest(json.loads(archive.read(str(entry)))["problem"]))
        for entry in members:
            if len(entry.parts) != 4 or entry.parts[:2] != ("MATH", "train") or entry.suffix != ".json":
                continue
            row = json.loads(archive.read(str(entry)))
            if row["level"] != "Level 5":
                continue
            stem = row["problem"].strip()
            answer, _ = last_boxed(row["solution"])
            fingerprint = stem_digest(stem)
            if DIAGRAM.search(stem):
                excluded["diagram_reference"] += 1
            elif not answer:
                excluded["missing_boxed_key"] += 1
            elif fingerprint in forbidden:
                excluded["exact_stem_overlap"] += 1
            else:
                forbidden.add(fingerprint)
                category = entry.parts[2]
                levels.append({
                    "id": f"math:train:{category}:{entry.stem}",
                    "dataset": "math",
                    "source_split": "train",
                    "category": category,
                    "level": "Level 5",
                    "question": stem,
                    "answer": answer,
                    "reference_check": "boxed_key",
                })

    legacy = defaultdict(list)
    for row in read_jsonl(args.legacy / "audit.jsonl"):
        legacy[row["id"]].append(row)
    if legacy.keys() != keys.keys() or any(sorted(r["sample"] for r in rows) != list(range(SAMPLES)) for rows in legacy.values()):
        raise ValueError("Expected a complete, matching v2 training audit")
    prompts, gold = [], []
    for row in train:
        previous = legacy[row["id"]]
        statuses = {sample["status"] for sample in previous}
        if statuses & CORRECT:
            continue
        bucket = next(iter(statuses)) if len(statuses) == 1 else "mixed"
        prompts.append({**row, "v3_pool": "unresolved_v2"})
        gold.append({**keys[row["id"]], "legacy_bucket": bucket})
    for example in levels:
        prompts.append({**make_prompt(example, "train"), "v3_pool": "math_level_5"})
        gold.append(keyed(example))

    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "rollout-prompts.jsonl", prompts)
    write_jsonl(args.out / "rollout-key.jsonl", gold)
    write_json(args.out / "plan.json", {
        "version": "registered-v3",
        "v2_plan_sha256": digest(args.v2 / "plan.json"),
        "v2_train_audit_sha256": digest(args.legacy / "audit.jsonl"),
        "v2_train_reference": str(args.v2),
        "pool_counts": dict(Counter(row["v3_pool"] for row in prompts)),
        "legacy_bucket_counts": dict(Counter(row["legacy_bucket"] for row in gold if "legacy_bucket" in row)),
        "level_5_exclusions": dict(excluded),
        "samples_per_question": SAMPLES,
        "generation_cap": GENERATION_CAP,
        "acceptance_cap": ACCEPTANCE_CAP,
        "student_context": STUDENT_CONTEXT,
        "teacher": "Qwen3.8-27B MQ4 XTS (Hipfire)",
        "temperature": 0.7,
        "top_p": 0.95,
        "per_question_epoch_weight": 1.0,
        "strict_legacy_all_wrong": True,
        "minimum_verified_samples_high_risk_mathqa": 2,
        "sha256": {name: digest(args.out / name) for name in ("rollout-prompts.jsonl", "rollout-key.jsonl")},
    })
    print(json.dumps(load_plan(args.out / "plan.json"), ensure_ascii=False))


def format_answer(answer):
    return MATH_SPACING.sub("", answer.strip().strip("$").strip()).removesuffix(".").strip()


def split_components(answer):
    parts, stack, start = [], [], 0
    for index, char in enumerate(answer):
        if char in "{([":
            stack.append(char)
        elif char in "})]":
            if not stack or stack.pop() != {"}": "{", ")": "(", "]": "["}[char]:
                return []
        elif char == "," and not stack:
            parts.append(answer[start:index].strip())
            start = index + 1
    parts.append(answer[start:].strip())
    return parts if not stack and 2 <= len(parts) <= 8 and all(parts) else []


def set_components(answer, plain):
    if answer.startswith(r"\{") and answer.endswith(r"\}"):
        answer = answer[2:-2]
    elif not plain:
        return []
    answer = re.sub(r"\\text\{\s*(?:and|or)\s*\}", " and ", answer)
    answer = re.sub(r",?\s+\band\b\s+", ",", answer)
    return split_components(answer)


def has_same_set(left, right, prompt):
    if not left or len(left) != len(right):
        return False
    remaining = right.copy()
    for a in left:
        for index, b in enumerate(remaining):
            if verify_math(a, b, prompt) is True:
                remaining.pop(index)
                break
        else:
            return False
    return True


def verify_answer(pred, gold, prompt, *, strict):
    result = verify_math(pred, gold, prompt)
    if strict or result is not None:
        return result
    a, b = format_answer(pred), format_answer(gold)
    if (a, b) != (pred, gold) and verify_math(a, b, prompt) is True:
        return True
    wa, wb = WORD_LABEL.fullmatch(a), WORD_LABEL.fullmatch(b)
    if (wa or wb) and (wa[1] if wa else a).casefold() == (wb[1] if wb else b).casefold():
        return True
    ba, bb = BASE_NOTATION.fullmatch(a), BASE_NOTATION.fullmatch(b)
    if ba and bb and (ba[1], ba[2] or ba[3]) == (bb[1], bb[2] or bb[3]):
        return True
    if a.startswith(r"\begin{") and a == b:
        return True
    xa, xb = ASSIGNMENT.fullmatch(a), ASSIGNMENT.fullmatch(b)
    if xa and xb and xa[1] == xb[1] and verify_math(xa[2], xb[2], prompt) is True:
        return True
    if bool(xa) != bool(xb):
        assigned, plain = (xa, b) if xa else (xb, a)
        var = re.escape(assigned[1])
        named = xb or re.search(rf"\$\s*{var}\s*\$|\b(?:solve for|find|value of)\s+{var}\b", prompt)
        if named and numeric_value(plain) is not None and verify_math(assigned[2], plain, prompt) is True:
            return True

    a, b = (value.replace(r"\left", "").replace(r"\right", "").strip() for value in (a, b))
    if min(len(a), len(b)) > 2 and a[0] == b[0] and a[-1] == b[-1] and a[0] in "([" and a[-1] in ")]":
        left, right = split_components(a[1:-1]), split_components(b[1:-1])
        if left and len(left) == len(right) and all(verify_math(x, y, prompt) is True for x, y in zip(left, right)):
            return True
    plain_roots = bool(MULTIPLE_ROOTS.search(prompt))
    if has_same_set(set_components(a, plain_roots), set_components(b, plain_roots), prompt):
        return True

    if re.search(r"\bratio\b", prompt, re.I) and a.count(":") == b.count(":") == 1:
        terms = [numeric_value(term) for term in (*a.split(":"), *b.split(":"))]
        if all(term is not None and term > 0 for term in terms) and terms[0] * terms[3] == terms[1] * terms[2]:
            return True
    return None


def check_trace(row, prompt, gold, *, strict, max_tokens=ACCEPTANCE_CAP):
    finish = row["finish_reason"]
    body, _, last = row["text"].strip().rpartition("\n")
    final = FINAL.fullmatch(last.strip())
    if finish == "length":
        return "truncated", None
    if finish not in ("stop", "eos"):
        return "incomplete", None
    if (not isinstance(row.get("completion_tokens"), int) or row["completion_tokens"] < 1):
        return "missing_length", None
    if row["completion_tokens"] > max_tokens:
        return f"over_{max_tokens}", None
    if CONTROLS.search(row["text"]) or row.get("reasoning_content"):
        return "chat_control_in_completion", None
    if not final or not body.strip() or "####" in body:
        return "invalid_final_line", None
    if SELF_CORRECTION.search(body):
        return "self_correction", None
    answer = final[1].strip()
    result = verify_answer(answer, gold, prompt, strict=strict)
    if result is not True:
        return ("wrong_answer" if result is False else "review_final_answer"), None
    alternatives = list(ALTERNATIVE.finditer(body))
    if alternatives:
        split = NEW_ALTERNATIVE_LINE.search(body)
        if len(alternatives) != 1 or not split:
            return "review_alternative", None
        primary = body[:split.start()].rstrip()
        # Trim only a distinct second derivation after a primary calculation
        # already ending in the verified result.
        rhs = primary.rsplit("\n", 1)[-1].rsplit("=", 1)
        if len(rhs) != 2 or verify_answer(format_answer(rhs[1]), gold, prompt, strict=strict) is not True:
            return "review_alternative", None
        body = primary
    return "answer_verified", body.rstrip() + "\n#### " + answer


def numeric_consensus(answers, strip_pct):
    if len(answers) != SAMPLES or not all(answers):
        return None
    values = {numeric_value(strip_math_units_and_formatting(answer, strip_pct=strip_pct)) for answer in answers}
    return values.pop() if len(values) == 1 else None


def reference_conflicts(new_rows, legacy_rows, prompt, gold):
    strip_pct = "%" in gold or bool(PCT_QUESTION_RE.search(prompt))
    previous = numeric_consensus([row.get("final_answer") for row in legacy_rows], strip_pct)
    if previous is None:
        return False
    reference = numeric_value(strip_math_units_and_formatting(gold, strip_pct=strip_pct))
    if reference is None or previous == reference:
        return False
    finals = []
    for row in new_rows:
        if row["finish_reason"] not in ("eos", "stop") or CONTROLS.search(row["text"]):
            return False
        final = FINAL.fullmatch(row["text"].strip().rsplit("\n", 1)[-1].strip())
        if final is None:
            return False
        finals.append(final[1])
    return numeric_consensus(finals, strip_pct) == previous


def verify(args):
    from transformers import AutoTokenizer

    plan = load_plan(args.data / "plan.json")
    rollout_origin = plan.get("rollout_origin", "v3_27b")
    cap = plan.get("acceptance_cap", ACCEPTANCE_CAP)
    if type(cap) is not int or cap < 1:
        raise ValueError("Acceptance cap must be a positive integer")
    prompts = {row["id"]: row for row in sealed_rows(args.data, plan, "rollout-prompts.jsonl")}
    keys = {row["id"]: row for row in sealed_rows(args.data, plan, "rollout-key.jsonl")}
    excluded_name = "excluded-questions.jsonl"
    excluded = {}
    if excluded_name in plan["sha256"]:
        excluded = {row["id"]: row["reason"] for row in sealed_rows(args.data, plan, excluded_name)}
    if prompts.keys() != keys.keys() or excluded.keys() & keys.keys():
        raise ValueError("The locked prompts, keys, and exclusions disagree")
    by_id = defaultdict(list)
    excluded_samples = Counter()
    for path in args.raw:
        for row in read_jsonl(path):
            if row["id"] in excluded:
                excluded_samples[excluded[row["id"]]] += 1
            else:
                by_id[row["id"]].append(row)
    if not by_id.keys() <= keys.keys():
        raise ValueError("Completion belongs to a question outside the locked supplement")
    if args.raw and not args.allow_partial:
        allowed = (list(range(plan["samples_per_question"])),)
        if "targeted_max_samples_per_question" in plan:
            allowed += (list(range(plan["targeted_max_samples_per_question"])),)
        if by_id.keys() != keys.keys() or any(sorted(r["sample"] for r in rows) not in allowed for rows in by_id.values()):
            raise ValueError("Expected complete samples for every locked v3 question")
    legacy_audit = defaultdict(list)
    if args.legacy:
        old_audit = args.legacy / "audit.jsonl"
        if digest(old_audit) != plan["v2_train_audit_sha256"]:
            raise ValueError("v2 audit SHA256 mismatch")
        legacy_status = {}
        for row in read_jsonl(old_audit):
            if row["id"] in keys:
                legacy_audit[row["id"]].append(row)
                legacy_status[row["id"], row["sample"]] = row["status"]
        review_ids = {qid for qid, key in keys.items() if key.get("legacy_bucket") == "review_final_answer"}
        for row in read_jsonl(args.legacy / "raw.jsonl"):
            ident = row["id"], row["sample"]
            if row["id"] in review_ids or legacy_status.get(ident) == "backtracking_filtered":
                by_id[row["id"]].append({**row, "origin": "v2_9b_recovery"})

    backend = install_latex_parser()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos is None or tokenizer.convert_ids_to_tokens(eos) != "<|im_end|>":
        raise ValueError("Student tokenizer lacks the required stop token")

    def deadline(*_):
        raise TimeoutError

    old_handler = signal.signal(signal.SIGALRM, deadline)
    audit, accepted, conflicts = [], [], []
    try:
        for qid, rows in sorted(by_id.items()):
            prompt, key = prompts[qid], keys[qid]
            strict = key.get("legacy_bucket") == "wrong_answer"
            is_high_risk = strict and prompt["dataset"] == "mathqa"
            new_rows = [row for row in rows if row.get("origin", rollout_origin) == rollout_origin]
            if is_high_risk:
                if qid not in legacy_audit:
                    raise ValueError("High-risk MathQA verification requires the registered v2 audit")
                if sorted(row["sample"] for row in new_rows) != list(range(SAMPLES)):
                    audit.extend({"id": qid, "sample": row["sample"], "origin": rollout_origin,
                                  "status": "incomplete_mathqa_panel", "completion_tokens": row["completion_tokens"]}
                                 for row in new_rows)
                    continue
                if reference_conflicts(new_rows, legacy_audit[qid], question(prompt), key["answer"]):
                    conflicts.append(qid)
                    audit.extend({"id": qid, "sample": row["sample"], "origin": rollout_origin,
                                  "status": "reference_conflict", "completion_tokens": row["completion_tokens"]}
                                 for row in new_rows)
                    continue
            candidates, seen = [], set()
            p_len = len(tokenizer.apply_chat_template(prompt["messages"], tokenize=True, return_dict=False,
                                                     add_generation_prompt=True, enable_thinking=False))
            for row in rows:
                origin = row.get("origin", rollout_origin)
                ident = origin, row["sample"]
                if ident in seen:
                    raise ValueError(f"Repeated completion {qid}/{ident}")
                seen.add(ident)
                signal.alarm(3)
                try:
                    status, completion = check_trace(
                        row, question(prompt), key["answer"], strict=strict, max_tokens=cap,
                    )
                except TimeoutError:
                    status, completion = "review_timeout", None
                finally:
                    signal.alarm(0)
                audit_row = {"id": qid, "sample": row["sample"], "origin": origin, "status": status,
                             "completion_tokens": row["completion_tokens"]}
                if completion:
                    length = len(tokenizer.encode(completion, add_special_tokens=False))
                    if p_len + length + 1 > STUDENT_CONTEXT:
                        audit_row["status"] = "over_student_context"
                    else:
                        candidates.append((length, completion, audit_row))
                audit.append(audit_row)
            if is_high_risk and len(candidates) < 2:
                for _, _, audit_row in candidates:
                    audit_row["status"] = "insufficient_mathqa_agreement"
                continue
            signatures = set()
            for length, completion, audit_row in sorted(candidates, key=lambda entry: entry[:2]):
                signature = normalize(completion)
                if signature in signatures or len(signatures) == 2:
                    continue
                signatures.add(signature)
                accepted.append({**prompt, **audit_row, "completion": completion, "student_completion_tokens": length,
                                 "reference_check": key["reference_check"]})
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "audit.jsonl", audit)
    write_jsonl(args.out / "answer-verified.jsonl", accepted)
    summary = {"latex_backend": backend, "acceptance_cap": cap, "questions_seen": len(by_id),
               "questions_accepted": len({r["id"] for r in accepted}), "kept_traces": len(accepted),
               "excluded_raw_samples": dict(excluded_samples),
               "registry_plan_sha256": digest(args.data / "plan.json"),
               "answer_verified_sha256": digest(args.out / "answer-verified.jsonl"),
               "quarantined_reference_conflicts": conflicts,
               "by_origin": {source: dict(Counter(r["status"] for r in audit if r["origin"] == source))
                             for source in sorted({r["origin"] for r in audit})},
               "raw_sha256": {str(path): digest(path) for path in args.raw}}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--v2", type=Path, required=True)
    prep.add_argument("--legacy", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.set_defaults(run=prepare)
    check = commands.add_parser("verify")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--legacy", type=Path)
    check.add_argument("--raw", nargs="*", type=Path, default=[])
    check.add_argument("--allow-partial", action="store_true", help="Audit a sampling snapshot")
    check.add_argument("--tokenizer", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    check.set_defaults(run=verify)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""Build the train-only registered-v3 expansion and its 1024-token replay bank."""

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pyarrow.parquet as pq

from adaptive29_data import QuestionFilter
from experiment import write_json
from qwen_math_cot_v2 import (
    DIAGRAM,
    keyed,
    last_boxed,
    make_prompt,
    mathqa_open_example,
    numeric_value,
    read_jsonl,
    strip_math_units_and_formatting,
)
from qwen_math_cot_v3 import load_plan, question, sealed_rows, stem_digest
from teacher_rollouts import digest, numeric_stats, write_jsonl


WORD = re.compile(r"[\u3400-\u9fff]|\\[a-z]+|\d+(?:\.\d+)?|[^\W\d_]+|[^\s\w]", re.I)
PROOF = re.compile(r"\b(?:prove|show that|demonstrate that)\b|证明", re.I)
CHOICES = re.compile(r"\b(?:which of the following|select (?:the|an|one) option|multiple choice)\b|[①②③④⑤⑥⑦⑧⑨⑩]", re.I)
OPTION = re.compile(r"(?:^|\n|\s{2,})\s*\(?([A-Ea-e])\s*[).:]\s+")
SOURCE_NUMINA = {"synthetic_math", "cn_k12", "amc_aime"}
REPLAY_TRAIN = "fineweb-train-1024.u32"
REPLAY_DEV = "fineweb-dev-1024.u32"


def grams8(text):
    words = WORD.findall(unicodedata.normalize("NFKC", text).casefold())
    return zip(words, words[1:], words[2:], words[3:], words[4:], words[5:], words[6:], words[7:])


class Holdouts:
    def __init__(self, root, sft_splits):
        self.exact = set()
        self.grams = set()
        self.panels = {}
        for version, part in (("registered-v1", "pilot"), ("registered-v2", "pilot"), ("registered-v2", "test")):
            directory = root / version
            plan = load_plan(directory / "plan.json")
            prompt_name = f"{part}-prompts.jsonl"
            key_name = f"{part}-key.jsonl"
            panel = sealed_rows(directory, plan, prompt_name)
            key_sha = digest(directory / key_name)
            if key_sha != plan["sha256"][key_name]:
                raise ValueError(f"Sealed key changed: {directory / key_name}")
            self.panels[f"{version}/{part}"] = {
                "questions": len(panel), "prompts_sha256": plan["sha256"][prompt_name], "keys_sha256": key_sha,
            }
            for row in panel:
                # v1 and v2 use different open/choice prompt templates. For
                # v1 MathQA remove only the option lines from the stem index.
                raw = question(row).rsplit("\nSolution:", 1)[0]
                if version == "registered-v1" and row["dataset"] == "mathqa":
                    raw = re.split(r"\nA\)\s", raw, maxsplit=1)[0]
                self.add(raw)
        subval = sft_splits / "subval-300.jsonl"
        subval_sha = digest(subval)
        if subval_sha != load_plan(sft_splits / "sft-split-plan.json")["sha256"][subval.name]:
            raise ValueError(f"Frozen sub-val changed: {subval}")
        subval_rows = read_jsonl(subval)
        self.panels["sft-subval"] = {"questions": len(subval_rows), "sha256": subval_sha}
        for row in subval_rows:
            self.add(question(row))

    def add(self, text):
        self.exact.add(stem_digest(text))
        self.grams.update(grams8(text))

    def overlap(self, text, fingerprint=None):
        if (fingerprint or stem_digest(text)) in self.exact:
            return "heldout_exact"
        if any(gram in self.grams for gram in grams8(text)):
            return "heldout_8gram"
        return None


def read_source(root):
    info = load_plan(root / "source.json")
    files = []
    for record in info["files"]:
        path = root / record["name"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"SHA256 mismatch for {path}")
        files.append(path)
    return info, files


def mathqa_inventory(root, used, holdouts):
    source = load_plan(root / "registered-v2" / "plan.json")["sources"]["mathqa"]
    archive_path = Path(source["path"])
    if digest(archive_path) != source["sha256"]:
        raise ValueError("MathQA archive SHA256 mismatch")
    templates = QuestionFilter()
    with ZipFile(archive_path) as archive:
        for split in ("test", "dev"):
            for row in json.loads(archive.read(f"{split}.json")):
                templates.add(row["Problem"], check=False)
        train = json.loads(archive.read("train.json"))
    reasons, candidates = Counter(), []
    for index, row in enumerate(train):
        example, reason = mathqa_open_example(row, "train", index, strict_eval_unit_safety=False)
        if reason:
            reasons[reason] += 1
            continue
        text = example["question"]
        fingerprint = stem_digest(text)
        words = re.findall(r"[a-z]+|#", re.sub(r"\d+(?:[.,]\d+)*", "#", text.lower()))
        grams = set(zip(words, words[1:], words[2:], words[3:]))
        hits = Counter(i for gram in grams for i in templates.index.get(gram, ()))
        if fingerprint in used:
            reasons["already_registered"] += 1
        elif not grams or any(n >= 0.6 * (len(grams) + len(templates.grams[i]) - n) for i, n in hits.items()):
            reasons["heldout_mathqa_4gram_template"] += 1
        elif reason := holdouts.overlap(text, fingerprint):
            reasons[reason] += 1
        else:
            candidates.append(example)
    return candidates, dict(reasons)


def plain_key(answer):
    if not isinstance(answer, str) or not answer.strip():
        return None
    value = last_boxed(answer)[0] or answer.strip()
    unwrapped = re.sub(r"^\\(?:text|mathrm|mbox|textbf)\s*\{([^{}]*)\}\Z", r"\1", value.strip()).strip()
    if re.match(r"^\(?[A-Ea-e]\s*[:.)]", unwrapped) or re.search(r"[①②③④⑤⑥⑦⑧⑨⑩]", unwrapped):
        return None
    normal = strip_math_units_and_formatting(value, strip_pct=False)
    unescaped = re.sub(r"\\[a-zA-Z]+", "", normal)
    if len(normal) > 120 or re.search(r"[=<>]|\\(?:begin|end)|[\n\r]|[①②③④⑤⑥⑦⑧⑨⑩]", normal) or re.search(r"[a-zA-Z]{2,}", unescaped):
        return None
    return value if re.search(r"\d|\\pi\b|[π∞]", normal) else None


def candidate(row, source, *, normalize_boxed=None):
    subset = str(row["source"] or "").lower()
    text = str(row["problem"] or "").strip()
    key = plain_key(row.get("answer"))
    if not 10 <= len(text) <= 1800 or not key:
        return None, "missing_or_unsupported_key_or_stem"
    if DIAGRAM.search(text) or PROOF.search(text) or CHOICES.search(text) or len(set(OPTION.findall(text))) >= 3:
        return None, "diagram_proof_or_choices"
    if subset.replace("_", "") in {"math", "gsm8k"}:
        return None, "existing_benchmark_source"
    if source == "numina":
        if subset not in SOURCE_NUMINA:
            return None, "outside_numina_sources"
        flags = (str(row.get(field)).strip().lower() for field in ("problem_is_valid", "solution_is_valid"))
        if any(flag in {"false", "no", "invalid", "0"} for flag in flags):
            return None, "source_invalid"
        kind = str(row.get("question_type") or "").lower()
        if "proof" in kind or "multiple" in kind or "true/false" in kind:
            return None, "source_proof_or_choices"
        boxed = last_boxed(str(row.get("solution") or ""))[0]
        if boxed and normalize_boxed is not None:
            boxed = normalize_boxed(boxed)
        if not boxed or not plain_key(boxed):
            return None, "missing_closed_boxed_key"
        a, b = (strip_math_units_and_formatting(x, strip_pct=False) for x in (key, boxed))
        trailing_space = re.compile(r"\\[,!;:]")
        a, b = (trailing_space.sub("", x) for x in (a, b))
        av, bv = numeric_value(a), numeric_value(b)
        if a != b and (av is None or av != bv):
            return None, "source_key_box_disagree"
        metadata = {"category": str(row.get("problem_type") or subset), "source_subset": subset}
    else:
        raw_rate = row.get("llama8b_solve_rate")
        if raw_rate is None:
            return None, "missing_difficulty"
        rate = float(raw_rate)
        if rate > 1:
            rate /= 100
        if not 0.03 <= rate <= 0.70:
            return None, "outside_difficulty_band"
        domains = row.get("domain") or []
        metadata = {"category": str(domains[0] if domains else subset), "source_subset": subset, "llama8b_solve_rate": rate}
    return {"dataset": source, "source_split": "train", "question": text, "answer": key,
            "reference_check": "source_closed_key", **metadata}, None


def locked_inputs(args):
    v2 = args.root / "registered-v2"
    v3 = args.root / "registered-v3"
    registered = sealed_rows(v2, load_plan(v2 / "plan.json"), "train-prompts.jsonl")
    active = sealed_rows(v3, load_plan(v3 / "plan.json"), "rollout-prompts.jsonl")
    used = {stem_digest(question(row)) for row in registered + active}
    return Holdouts(args.root, args.sft_splits), used


def inventory(args):
    holdouts, used = locked_inputs(args)
    local, exclusions = mathqa_inventory(args.root, used, holdouts)
    report = {"mathqa_local_new": len(local), "exclusions": exclusions, "protected_panels": holdouts.panels}
    write_json(args.out, report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def prepare(args):
    holdouts, used = locked_inputs(args)
    for directory in args.prior_expansion:
        rows = sealed_rows(directory, load_plan(directory / "plan.json"), "rollout-prompts.jsonl")
        used.update(stem_digest(question(row)) for row in rows)
    local, local_exclusions = mathqa_inventory(args.root, used, holdouts)
    local_ids = {stem_digest(ex["question"]) for ex in local}
    used.update(local_ids)
    buckets, latest, rejected = {}, {}, {}
    source_roots = {"big-math": args.big_math, "numina": args.numina}
    for name, root in source_roots.items():
        if root is None:
            continue
        source, files = read_source(root)
        latest[name] = source
        rows, counts = [], Counter()
        columns = (["problem", "answer", "source", "problem_type", "question_type", "problem_is_valid", "solution_is_valid", "solution"]
                   if name == "numina" else ["problem", "answer", "source", "domain", "llama8b_solve_rate"])
        seen = set()
        for path in files:
            for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=4096):
                for row in batch.to_pylist():
                    example, reason = candidate(row, name)
                    if not reason:
                        fingerprint = stem_digest(example["question"])
                        reason = ("registered_or_source_duplicate" if fingerprint in used or fingerprint in seen
                                  else holdouts.overlap(example["question"], fingerprint))
                    if reason:
                        counts[reason] += 1
                    else:
                        seen.add(fingerprint)
                        example["id"] = f"{name}:train:{fingerprint}"
                        rows.append((fingerprint, example))
        buckets[name] = sorted(rows, key=lambda item: item[0])
        rejected[name] = dict(counts)
        print(name, "eligible", len(rows), "exclusions", dict(counts), flush=True)
    if not buckets:
        raise ValueError("Expected at least one pinned external source")

    selected = list(local)
    remaining = args.external_questions
    # Prefer Big-Math's difficulty-labelled pool when both sources are present.
    proposed = {"big-math": args.external_questions * 2 // 3, "numina": args.external_questions // 3}
    for name, rows in buckets.items():
        limit = proposed[name] if len(buckets) == 2 else remaining
        taken = 0
        for fingerprint, example in rows:
            if taken >= limit or remaining == 0:
                break
            if fingerprint not in used:
                used.add(fingerprint)
                selected.append(example)
                taken += 1
                remaining -= 1
    if remaining:
        for rows in buckets.values():
            for fingerprint, example in rows:
                if remaining and fingerprint not in used:
                    used.add(fingerprint)
                    selected.append(example)
                    remaining -= 1
    prompts, keys = [], []
    for example in sorted(selected, key=lambda row: hashlib.sha256(row["id"].encode()).digest()):
        metadata = {k: example[k] for k in ("source_subset", "llama8b_solve_rate") if k in example}
        prompts.append({**make_prompt(example, "train"), **metadata})
        keys.append(keyed(example))
    if len({r["id"] for r in prompts}) != len(prompts):
        raise ValueError("Duplicate question ID in expansion")
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "rollout-prompts.jsonl", prompts)
    write_jsonl(args.out / "rollout-key.jsonl", keys)
    counts = Counter(r["dataset"] for r in prompts)
    plan = {
        "version": "registered-v3/train-expansion", "protected_panels": holdouts.panels,
        "source_revisions": latest, "counts": dict(counts),
        "prior_expansion_plan_sha256": {str(path): digest(path / "plan.json") for path in args.prior_expansion},
        "source_subsets": dict(Counter(f"{r['dataset']}/{r.get('source_subset', 'train')}" for r in prompts)),
        "external_requested": args.external_questions, "external_shortfall": remaining,
        "exclusions": {"local_mathqa": local_exclusions, **rejected},
        "generation_cap": 512, "acceptance_cap": 512, "student_context": 1024,
        "temperature": 0.7, "top_p": 0.95, "samples_per_question": 2,
        "targeted_max_samples_per_question": 4,
        "sha256": {name: digest(args.out / name) for name in ("rollout-prompts.jsonl", "rollout-key.jsonl")},
    }
    write_json(args.out / "plan.json", plan)
    print("locked counts", dict(counts), "shortfall", remaining, flush=True)


def replay(args):
    from transformers import AutoTokenizer

    holdouts = Holdouts(args.root, args.sft_splits)
    source, files = read_source(args.finemath)
    old = load_plan(args.v2_tokenized / "sft-data-manifest.json")
    if old["context"] != 1024 or old["row_width"] != 1025:
        raise ValueError("The baseline replay bank must hold contiguous 1025-token rows")
    for name in (REPLAY_TRAIN, REPLAY_DEV):
        if digest(args.v2_tokenized / name) != old["sha256"][name]:
            raise ValueError(f"Baseline replay SHA256 mismatch: {name}")
    if args.rows < 4 or args.rows % 4:
        raise ValueError("Replay bank row count must be divisible by four")
    math_count = args.rows * 3 // 4
    web_count = args.rows - math_count
    old_train = np.memmap(args.v2_tokenized / REPLAY_TRAIN, mode="r", dtype="<u4", shape=(old["fineweb_train_rows"], 1025))
    if web_count > len(old_train):
        raise ValueError("FineWeb bank is smaller than the requested web quota")
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    math_rows, seen, exclusions = [], set(), Counter()
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=256):
            # Tokenize only plausible long documents, preserving a single
            # contiguous prefix and checking the text actually used in SFT.
            texts = [t for t in batch.column(0).to_pylist() if t and len(t) >= 1500]
            if not texts:
                continue
            examples = tok(texts, add_special_tokens=False, truncation=True, max_length=1025)["input_ids"]
            for ids, text in zip(examples, texts, strict=True):
                if len(ids) != 1025:
                    exclusions["short_document"] += 1
                    continue
                doc_hash = hashlib.blake2b(text.strip().encode(), digest_size=16).digest()
                if doc_hash[0] < 2 or doc_hash in seen:
                    exclusions["reserved_or_duplicate_document"] += 1
                    continue
                prefix = tok.decode(ids, skip_special_tokens=False)
                if reason := holdouts.overlap(prefix):
                    exclusions[reason] += 1
                    continue
                seen.add(doc_hash)
                math_rows.append(np.asarray(ids, dtype="<u4"))
                if len(math_rows) == math_count:
                    break
            if len(math_rows) == math_count:
                break
        if len(math_rows) == math_count:
            break
    if len(math_rows) != math_count:
        raise ValueError(f"Expected {math_count} protected FineMath blocks, got {len(math_rows)}")
    args.out.mkdir(parents=True, exist_ok=False)
    chosen_web = np.random.default_rng(379).choice(len(old_train), size=web_count, replace=False)
    with (args.out / REPLAY_TRAIN).open("wb") as stream:
        np.stack(math_rows).tofile(stream)
        old_train[chosen_web].tofile(stream)
    shutil.copyfile(args.v2_tokenized / REPLAY_DEV, args.out / REPLAY_DEV)
    metadata = {
        "context": 1024, "row_width": 1025, "fineweb_train_rows": args.rows,
        "fineweb_dev_rows": old["fineweb_dev_rows"], "replay_sources": {"finemath-4plus": math_count, "fineweb-edu": web_count},
        "protected_panels": holdouts.panels, "exclusions": dict(exclusions), "source": source,
        "sha256": {name: digest(args.out / name) for name in (REPLAY_TRAIN, REPLAY_DEV)},
    }
    write_json(args.out / "sft-data-manifest.json", metadata)
    print(json.dumps(metadata["replay_sources"]), flush=True)


def assemble(args):
    base = load_plan(args.sft_splits / "sft-split-plan.json")
    train_name, val_name = "train-sft-top2.jsonl", "subval-300.jsonl"
    baseline = sealed_rows(args.sft_splits, base, train_name)
    val_ids = {r["id"] for r in sealed_rows(args.sft_splits, base, val_name)}
    used = {r["id"] for r in baseline} | val_ids
    collected = {}
    for path in args.verified:
        for row in read_jsonl(path):
            if row["status"] != "answer_verified" or row["id"] in used:
                raise ValueError(f"Invalid supplemental SFT row {row['id']}")
            by_text = collected.setdefault(row["id"], {})
            by_text.setdefault(row["completion"], row)
    supplemental = []
    for by_text in collected.values():
        supplemental.extend(sorted(by_text.values(), key=lambda r: r["student_completion_tokens"])[:2])
    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / train_name, baseline + supplemental)
    shutil.copyfile(args.sft_splits / val_name, args.out / val_name)
    lengths = [r["student_completion_tokens"] for r in supplemental]
    write_json(args.out / "sft-split-plan.json", {
        "train_questions": len({r["id"] for r in baseline}) + len(collected),
        "supplemental_questions": len(collected), "supplemental_traces": len(supplemental),
        "supplemental_student_completion_tokens": numeric_stats(lengths),
        "supervision": "one verified trace per question per epoch; rotate up to two shortest distinct traces",
        "verified_input_sha256": {str(path): digest(path) for path in args.verified},
        "sha256": {name: digest(args.out / name) for name in (train_name, val_name)},
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, action in (("inventory", inventory), ("prepare", prepare), ("replay", replay), ("assemble", assemble)):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", type=Path, required=True)
        cmd.add_argument("--sft-splits", type=Path, required=True)
        if name != "assemble":
            cmd.add_argument("--root", type=Path, required=True)
        if name == "prepare":
            cmd.add_argument("--big-math", type=Path)
            cmd.add_argument("--numina", type=Path)
            cmd.add_argument("--prior-expansion", nargs="*", type=Path, default=[])
            cmd.add_argument("--external-questions", type=int, default=60000)
        if name == "replay":
            cmd.add_argument("--finemath", type=Path, required=True)
            cmd.add_argument("--v2-tokenized", type=Path, required=True)
            cmd.add_argument("--tokenizer", type=Path, required=True)
            cmd.add_argument("--rows", type=int, default=4096)
        if name == "assemble":
            cmd.add_argument("--verified", nargs="+", type=Path, required=True)
        cmd.set_defaults(run=action)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

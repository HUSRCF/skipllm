"""Prepare a Qwen math rollout pilot and verify final answers against a separate key."""

import argparse
import json
import random
import re
import signal
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache, partial
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from adaptive29_data import ARCHIVE_SHA, QuestionFilter, equations
from experiment import write_json
from teacher_rollouts import digest, numeric_stats, read_jsonl, write_jsonl


MATH_SHA = "d9b88da85e6ffa3e1057ae675238d6e192574243bdc45ca7d00a1339fc4d0874"
MATH_QA_URL = "https://math-qa.github.io/math-QA/data/MathQA.zip"
MATH_URL = "https://sail-moe.oss-cn-hangzhou.aliyuncs.com/open_data/math/MATH.zip"
OPTION = re.compile(r"(?:^|,)\s*([a-e])\s*\)\s*", re.IGNORECASE)
DIAGRAM = re.compile(r"\[asy\]|(?:figure|diagram)\s+(?:shown|below)|shown in the (?:figure|diagram)", re.I)
NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/\d+)?\Z")
FINAL = re.compile(r"####[ \t]+([^\n]+)\Z")
CONTROLS = re.compile(r"</?think>|<\|[^\n>]+\|>", re.I)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def numeric_option(text):
    text = text.strip().replace(" ", "")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    if not NUMERIC.fullmatch(text) or len(text) > 64:
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def mathqa_example(row, split, index):
    options = str(row["options"]).strip()
    labels = list(OPTION.finditer(options))
    if [m[1].lower() for m in labels] != list("abcde"):
        return None, "malformed_options"
    values = [options[label.end():labels[i + 1].start() if i < 4 else len(options)].strip()
              for i, label in enumerate(labels)]
    correct = str(row["correct"]).strip().upper()
    if correct not in tuple("ABCDE") or not all(values) or len({normalize(x) for x in values}) != 5:
        return None, "invalid_choice_key"
    numbers = [numeric_option(x) for x in values]
    gold_value = numbers[ord(correct) - ord("A")]
    if gold_value is not None and numbers.count(gold_value) != 1:
        return None, "ambiguous_numeric_choices"
    try:
        value, steps = equations(row["annotated_formula"])
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, RecursionError):
        steps = []
    if steps and gold_value is not None and value != gold_value:
        return None, "formula_disagrees_with_key"
    verified = bool(steps) and gold_value is not None
    example = dict(id=f"mathqa:{split}:{index}", dataset="mathqa", source_split=split,
                   category=str(row["category"]).strip().lower(), question=row["Problem"].strip(),
                   options=values, answer=correct, reference_check="program" if verified else "choice_key")
    if verified:
        example["reference_solution"] = "\n".join(steps)
    return example, None


def last_boxed(solution):
    boxes = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", solution))
    if boxes:
        start = boxes[-1].end()
        depth = 1
        for index in range(start, len(solution)):
            if index and solution[index - 1] == "\\":
                continue
            depth += (solution[index] == "{") - (solution[index] == "}")
            if depth == 0:
                return solution[start:index].strip(), solution[:boxes[-1].start()].strip()
    return "", ""


def math_example(row, category, basename):
    if row["level"] not in ("Level 1", "Level 2", "Level 3"):
        return None, "outside_levels_1_to_3"
    question = row["problem"].strip()
    if DIAGRAM.search(question):
        return None, "diagram_reference"
    answer, body = last_boxed(row["solution"])
    if not answer:
        return None, "missing_boxed_key"
    return dict(id=f"math:train:{category}:{basename}", dataset="math", source_split="train",
                category=category, level=row["level"], question=question, answer=answer,
                reference_check="boxed_key", reference_solution=body), None


def make_prompt(example, partition):
    opts = example.get("options", [])
    answer_type = "the single choice letter A through E" if opts else "the final number or mathematical expression"
    instruction = ("Solve the problem with a short derivation. End with one line that starts with ####, "
                   f"followed by {answer_type}. Place the derivation before that line.")
    content = f"{instruction}\n\nQuestion: {example['question']}"
    if opts:
        content += "\n" + "\n".join(f"{c}) {x}" for c, x in zip("ABCDE", opts, strict=True))
    fields = ("id", "dataset", "source_split", "category", "level")
    return {**{k: example[k] for k in fields if k in example}, "partition": partition,
            "messages": [{"role": "user", "content": content}], "student_prompt": content + "\nSolution:"}


def keyed(example):
    return {k: example[k] for k in ("id", "answer", "reference_check")}


def clean(rows, excluded, reject):
    seen = set(excluded)
    result = []
    for row in rows:
        key = normalize(row["question"])
        if not key or key in seen:
            reject["exact_stem_overlap"] += 1
            continue
        seen.add(key)
        result.append(row)
    return result


def load_sources(mathqa, math):
    qa, problems = {}, defaultdict(list)
    if digest(mathqa) != ARCHIVE_SHA or digest(math) != MATH_SHA:
        raise ValueError("Dataset archive differs from its registered hash")
    with ZipFile(mathqa) as source:
        qa = {s: json.loads(source.read(f"{s}.json")) for s in ("train", "dev", "test")}
    if [len(qa[s]) for s in ("train", "dev", "test")] != [29837, 4475, 2985]:
        raise ValueError("Unexpected MathQA split counts")
    with ZipFile(math) as source:
        for name in sorted(source.namelist()):
            path = PurePosixPath(name)
            if len(path.parts) == 4 and path.parts[0] == "MATH" and path.suffix == ".json":
                _, split, category, _ = path.parts
                problems[split].append((category, path.stem, json.loads(source.read(name))))
    if [len(problems[s]) for s in ("train", "test")] != [7500, 5000]:
        raise ValueError("Unexpected MATH split counts")
    return qa, problems


def prepare(args):
    qa, math = load_sources(args.mathqa, args.math)
    rejects = defaultdict(Counter)
    test_stems = {normalize(r["Problem"]) for r in qa["test"]}
    test_stems.update(normalize(r["problem"]) for _, _, r in math["test"])
    qa_filter = QuestionFilter()
    for r in (*qa["test"], *qa["dev"]):
        qa_filter.add(r["Problem"], check=False)

    qa_rows = defaultdict(list)
    for split in ("dev", "train"):
        counter = rejects[f"mathqa_{split}"]
        for index, row in enumerate(qa[split]):
            example, reason = mathqa_example(row, split, index)
            if reason is not None:
                counter[reason] += 1
            elif split == "train" and example["reference_check"] != "program":
                counter["program_unverified"] += 1
            elif split == "train" and not qa_filter.add(example["question"], check=True):
                counter["template_overlap"] += 1
            else:
                qa_rows[split].append(example)
    qa_dev = clean(qa_rows["dev"], test_stems, rejects["mathqa_dev"])
    excluded = test_stems | {normalize(r["Problem"]) for r in qa["dev"]}

    math_rows = []
    for category, index, row in math["train"]:
        if category not in ("algebra", "geometry"):
            continue
        example, reason = math_example(row, category, index)
        if example is None:
            rejects[f"math_{category}"][reason] += 1
        else:
            math_rows.append(example)
    math_rows = clean(math_rows, excluded, rejects["math_train"])
    rng = random.Random(args.seed)
    pilot = (rng.sample([r for r in qa_dev if r["category"] == "geometry"], 100)
             + rng.sample([r for r in qa_dev if r["category"] != "geometry"], 100)
             + rng.sample([r for r in math_rows if r["category"] == "geometry"], 60)
             + rng.sample([r for r in math_rows if r["category"] == "algebra"], 140))
    rng.shuffle(pilot)
    excluded.update(normalize(r["question"]) for r in pilot)
    train = clean(qa_rows["train"] + math_rows, excluded, rejects["training_pool"])
    if len({r["id"] for r in pilot + train}) != len(pilot) + len(train):
        raise ValueError("Question identifiers overlap")

    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for partition, group in (("pilot", pilot), ("train", train)):
        for suffix, records in (("prompts", [make_prompt(r, partition) for r in group]),
                                ("key", [keyed(r) for r in group])):
            path = args.out / f"{partition}-{suffix}.jsonl"
            write_jsonl(path, records)
            files[path.name] = digest(path)
    registration = dict(seed=args.seed, response_limit_tokens=180, samples_per_question=4,
                        sources={"mathqa": dict(url=MATH_QA_URL, sha256=ARCHIVE_SHA, path=str(args.mathqa.resolve())),
                                 "math": dict(url=MATH_URL, sha256=MATH_SHA, path=str(args.math.resolve()))},
                        pilot=dict(count=len(pilot), counts=dict(Counter(f"{r['dataset']}/{r['category']}" for r in pilot)),
                                   source_splits=dict(Counter(f"{r['dataset']}/{r['source_split']}" for r in pilot)),
                                   reference_checks=dict(Counter(r["reference_check"] for r in pilot))),
                        training_pool=dict(count=len(train), counts=dict(Counter(f"{r['dataset']}/{r['category']}" for r in train))),
                        exclusions={k: dict(v) for k, v in rejects.items()}, sha256=files)
    write_json(args.out / "plan.json", registration)
    print(json.dumps({k: registration[k] for k in ("pilot", "training_pool", "exclusions")}, indent=2))


def normalize_math(text):
    text = unicodedata.normalize("NFKC", text).strip().strip("$").strip()
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("−", "-")
    text = text.replace(r"\%", "%").replace(r"^{\circ}", r"^\circ")
    if text.startswith(("\\boxed", "\\fbox")):
        answer, prefix = last_boxed(text)
        if answer and not prefix:
            text = answer
    return re.sub(r"\s+", "", text)


@cache
def latex_parser():
    from sympy.parsing.latex import LaTeXParsingError, parse_latex

    try:
        parse_latex(r"\frac{1}{2}", strict=True)
    except ImportError:
        from lark.exceptions import LarkError

        def parse_with_lark(text):
            text = re.sub(r"(\d)(\\[a-zA-Z])", r"\1 \2", text)
            try:
                return parse_latex(text, backend="lark")
            except LarkError as exc:
                raise LaTeXParsingError(str(exc)) from exc

        return parse_with_lark
    return partial(parse_latex, strict=True)


def verify_math(pred, gold):
    from sympy import cancel
    from sympy.parsing.latex import LaTeXParsingError

    a, b = map(normalize_math, (pred, gold))
    if a == b:
        return True
    simple_a, simple_b = numeric_option(a), numeric_option(b)
    if simple_a is not None and simple_b is not None:
        return simple_a == simple_b
    if any(len(s) > 120 or re.search(r"\d{7,}|[,=<>]|\\(?:begin|end)", s) for s in (a, b)):
        return None
    try:
        parse = latex_parser()
        parsed_a, parsed_b = parse(a), parse(b)
        if parsed_a.is_finite is False or parsed_b.is_finite is False:
            return None
        if parsed_a == parsed_b:
            return True
        if max(parsed_a.count_ops(), parsed_b.count_ops()) > 24:
            return None
        symbols = parsed_a.free_symbols | parsed_b.free_symbols
        if symbols and any(not x.is_rational_function(*symbols) for x in (parsed_a, parsed_b)):
            return None
        diff = cancel(parsed_a - parsed_b)
        return diff.is_zero
    except (LaTeXParsingError, ValueError, TypeError, AttributeError, OverflowError, NotImplementedError):
        return None


def verify(args):
    plan = json.loads((args.data / "plan.json").read_text())
    prompt_file = args.data / f"{args.partition}-prompts.jsonl"
    key_file = args.data / f"{args.partition}-key.jsonl"
    if any(digest(p) != plan["sha256"][p.name] for p in (prompt_file, key_file)):
        raise ValueError("The prompt or answer key fingerprint differs")
    prompts = {r["id"]: r for r in read_jsonl(prompt_file)}
    keys = {r["id"]: r for r in read_jsonl(key_file)}
    rows = sorted(read_jsonl(args.raw), key=lambda r: (r["id"], r.get("sample", 0)))
    groups, lengths = defaultdict(Counter), defaultdict(list)
    accepted, audit, seen, solutions = [], [], set(), set()

    def deadline(_signum, _frame):
        raise TimeoutError

    old_handler = signal.signal(signal.SIGALRM, deadline)
    for row in rows:
        identifier, sample = row["id"], row.get("sample", 0)
        if identifier not in prompts or (identifier, sample) in seen:
            raise ValueError(f"Unknown or repeated completion {identifier} / {sample}")
        seen.add((identifier, sample))
        prompt, gold = prompts[identifier], keys[identifier]["answer"]
        finish = row.get("finish_reason")
        body, _, last = row["text"].strip().rpartition("\n")
        match = FINAL.fullmatch(last.strip())
        result = None
        if finish == "length":
            status = "truncated"
        elif finish not in ("eos", "stop"):
            status = "incomplete"
        elif CONTROLS.search(row["text"]):
            status = "chat_control_in_completion"
        elif not match or not body.strip() or "####" in body:
            status = "invalid_final_line"
        else:
            result = match[1].strip()
            if prompt["dataset"] == "mathqa":
                correct = result.upper() == gold
                if not re.fullmatch(r"[A-E]", result, re.I):
                    correct = None
            else:
                signal.alarm(2)
                try:
                    correct = verify_math(result, gold)
                except TimeoutError:
                    correct = None
                finally:
                    signal.alarm(0)
            signature = (identifier, normalize(row["text"]))
            if correct is None:
                status = "review_final_answer"
            elif not correct:
                status = "wrong_answer"
            elif signature in solutions:
                status = "duplicate_correct_trace"
            else:
                solutions.add(signature)
                status = "answer_verified"
                accepted.append({**prompt, "sample": sample, "completion": body.rstrip() + "\n#### " + result,
                                 "reference_check": keys[identifier]["reference_check"]})
        for group in ("all", prompt["dataset"], f"{prompt['dataset']}/{prompt['category']}"):
            groups[group][status] += 1
            if isinstance(row.get("completion_tokens"), int):
                lengths[group].append(row["completion_tokens"])
        audit.append(dict(id=identifier, sample=sample, status=status, final_answer=result))
    signal.signal(signal.SIGALRM, old_handler)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "audit.jsonl", audit)
    write_jsonl(args.out / "answer-verified.jsonl", accepted)
    summary = {group: dict(counts=dict(values), completion_tokens=numeric_stats(lengths[group]))
               for group, values in groups.items()}
    write_json(args.out / "summary.json", dict(partition=args.partition, input_sha256=digest(args.raw), summary=summary))
    print(json.dumps(summary.get("all", {}), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--mathqa", type=Path, required=True)
    prep.add_argument("--math", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=379)
    prep.set_defaults(run=prepare)
    judge = commands.add_parser("verify")
    judge.add_argument("--data", type=Path, required=True)
    judge.add_argument("--partition", choices=("pilot", "train"), default="pilot")
    judge.add_argument("--raw", type=Path, required=True)
    judge.add_argument("--out", type=Path, required=True)
    judge.set_defaults(run=verify)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

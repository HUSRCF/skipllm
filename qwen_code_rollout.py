"""Prepare and run the 2,000-question Qwen3.5-9B Python rollout pilot."""

import argparse
import ast
import doctest
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qwen_code_verify import FENCE, extract_program, function_checks, grade_program, grade_trace, normalize_stdout, smoke
from teacher_rollouts import digest, numeric_stats, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/qwen35-code-rollout/pilot-2000"
MODEL = ROOT / "models/Qwen3.5-9B"
CONTEXT = 2048
CAP = 1024
QUOTA = {"function": 1200, "stdio": 800}
FUNCTION_MIN_CASES = 6
STDIO_MIN_CASES = 5
TRAIN_SYSTEM = (
    "Solve the programming exercise in Python using the standard library. "
    "Give a brief algorithm description followed by one complete fenced Python block. "
    "End the answer after the closing fence."
)
TRACE_SYSTEM = (
    "Evaluate the given Python function call. Show a compact variable trace, then end with a line "
    "starting with #### followed by the exact Python representation of the returned value."
)
OFFENSIVE = re.compile(
    r"\b(?:shellcode|exploit(?:s|ing|ation)?|keylogger|malware|credential theft|"
    r"buffer overflow|port scan(?:ning)?|reverse shell|sql injection|ddos)\b", re.I
)
INTERACTIVE = re.compile(r"\binteractive (?:problem|judge)|\b(?:print|output) any (?:valid|correct)\b", re.I)
BACKTRACK = re.compile(r"(?:^|[.!?\n]\s*)(?:Wait[,!:]|Actually[,!:]|Oops[,!:]|On second thought[,!:]|"
                       r"Let me (?:rethink|reconsider|recheck)\b)", re.I)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def rank(text):
    return hashlib.sha256(f"379:code:{text}".encode()).hexdigest()


def tokens(text):
    return tuple(re.findall(r"[a-z]+|\d+", unicodedata.normalize("NFKC", text).casefold()))


def grams(words, size):
    return {words[i:i + size] for i in range(len(words) - size + 1)}


def case_id(case):
    return json.dumps([case["args"], case["kwargs"]], sort_keys=True)


class Holdouts:
    def __init__(self, panels):
        self.entries = set()
        self.exact = set()
        self.long = set()
        self.short = defaultdict(set)
        self.examples = defaultdict(set)
        for i, row in enumerate(panels):
            words = tokens(row["stem"])
            self.entries.update(row["entry_points"])
            self.exact.add(words)
            self.long.update(grams(words, 13))
            for signature in grams(words, 6):
                self.short[signature].add(i)
            for example in row["case_inputs"]:
                self.examples[example].add(i)
        self.panels = [grams(tokens(row["stem"]), 6) for row in panels]

    def match(self, text, key):
        if key.get("function", "").casefold() in self.entries:
            return "evalplus_entry_point"
        words = tokens(text)
        if words in self.exact or grams(words, 13) & self.long:
            return "evalplus_stem"
        shingle = grams(words, 6)
        matched = Counter(i for gram in shingle for i in self.short.get(gram, ()))
        for i, count in matched.items():
            if count >= 3 and count / min(len(shingle), len(self.panels[i])) >= 0.55:
                return "evalplus_near_stem"
        if "function" in key:
            examples = Counter(i for case in key["cases"] for i in self.examples.get(case_id(case), ()))
            if any(n >= 2 and matched[i] >= 1 for i, n in examples.items()):
                return "evalplus_test_inputs"
        return None


def parquet_rows(path, columns=None):
    import pyarrow.parquet as pq

    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=128, columns=columns):
        yield from batch.to_pylist()


def protected_rows(source_files):
    result = []
    for name, count in (("humanevalplus", 164), ("mbppplus", 378)):
        rows = list(parquet_rows(source_files[name][0]))
        if len(rows) != count or len({r["task_id"] for r in rows}) != count:
            raise ValueError(f"Unexpected {name} task roster")
        for row in rows:
            entries = {row["entry_point"]} if "entry_point" in row else set()
            examples = set()
            code_tests = list(row.get("test_list") or [])
            try:
                examples_in_prompt = doctest.DocTestParser().get_examples(row["prompt"])
            except ValueError:
                examples_in_prompt = []
            for ex in examples_in_prompt:
                code_tests.append(f"assert {ex.source.strip()} == {ex.want.strip()}")
            for test in code_tests:
                try:
                    fn, cases = function_checks([test])
                except (ValueError, SyntaxError, TypeError, RecursionError):
                    continue
                if fn:
                    entries.add(fn)
                    examples.update(case_id(c) for c in cases if len(case_id(c)) >= 16)
            result.append({"panel": name, "id": str(row["task_id"]), "stem": row["prompt"],
                           "entry_points": sorted(x.casefold() for x in entries), "case_inputs": sorted(examples)})
    return result


def as_lines(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(line, str) for line in value):
        return "\n".join(value)
    raise ValueError("unsupported stdin fixture")


def stdio_checks(text):
    if not text or len(text) > 72_000:
        return []
    data = json.loads(text)
    if not data or data.get("fn_name"):
        return []
    inputs, outputs = data.get("inputs") or [], data.get("outputs") or []
    if len(inputs) != len(outputs) or not STDIO_MIN_CASES <= len(inputs) <= 256:
        return []
    unique = {}
    for raw_in, raw_out in zip(inputs, outputs, strict=True):
        stdin = raw_in if isinstance(raw_in, str) else as_lines(raw_in) + "\n"
        expected = normalize_stdout(as_lines(raw_out))
        if stdin in unique and unique[stdin] != expected:
            raise ValueError("conflicting stdout tests")
        unique[stdin] = expected
    if len(json.dumps(list(unique.values()))) > 48_000:
        return []
    return [{"stdin": stdin, "stdout": stdout} for stdin, stdout in unique.items()]


def origin_id(url):
    if not url:
        return ""
    url = url.casefold().rstrip("/")
    match = re.search(r"codeforces\.com/(?:problemset/problem/(\d+)/|contest/(\d+)/problem/)([a-z]\d*)$", url)
    if match:
        return f"codeforces:{match[1] or match[2]}:{match[3]}"
    return re.sub(r"^https?://(?:www\.)?", "", url)


def source_rows(name, paths):
    columns = {
        "acecode": ["id", "question", "tests", "source"],
        "kodcode": ["question_id", "question", "solution", "test", "style", "gpt_difficulty", "subset",
                    "benchmark_task_id", "benchmark_similarity"],
        "taco": ["question", "solutions", "starter_code", "input_output", "difficulty", "url", "name"],
    }
    for path in paths:
        rows = read_jsonl(path) if name == "apps" else parquet_rows(path, columns[name])
        for i, row in enumerate(rows):
            source_id = str(row.get("id", row.get("question_id", row.get("url") or f"{path.stem}/{i}")))
            uid = rank(f"{name}/{source_id}")
            question = row["question"].strip()
            if not question or len(question) > 4400 or OFFENSIVE.search(question):
                continue
            try:
                if name in {"acecode", "kodcode"}:
                    if name == "acecode":
                        if row["source"] != "oss" or int(uid[:2], 16) >= 64:
                            continue
                        fn, cases = function_checks(row["tests"])
                        references = []
                    else:
                        if (row["gpt_difficulty"] not in {"easy", "medium"} or row["style"] != "instruct"
                                or row.get("benchmark_task_id") or (row.get("benchmark_similarity") or 0) >= 0.85):
                            continue
                        fn, cases = function_checks(row["test"], pytest_style=True)
                        references = [row["solution"]]
                    if (not fn or len(cases) < FUNCTION_MIN_CASES or len(json.dumps(cases)) > 48_000
                            or len({c["expected"] for c in cases}) < 2):
                        continue
                    key = {"kind": "function", "function": fn, "cases": cases}
                else:
                    if (row["difficulty"].lower() not in {"easy", "medium", "introductory", "interview"}
                            or (row.get("starter_code") or "").strip() or INTERACTIVE.search(question)):
                        continue
                    cases = stdio_checks(row["input_output"])
                    if len(cases) < STDIO_MIN_CASES or len({c["stdout"] for c in cases}) < 2:
                        continue
                    refs = json.loads(row["solutions"])
                    references = sorted((s for s in refs if isinstance(s, str) and 0 < len(s) <= 24_000), key=len)[:3]
                    if not references:
                        continue
                    key = {"kind": "stdio", "cases": cases}
            except (ValueError, SyntaxError, TypeError, AttributeError, RecursionError):
                continue
            qid = f"code:train:{name}:{uid[:20]}"
            yield uid, {"id": qid, "dataset": "code", "partition": "train", "source_split": "train",
                        "source": name, "source_id": source_id, "origin_id": origin_id(row.get("url")),
                        "category": key["kind"], "stem": question}, {**key, "id": qid}, references


def apply_template(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)


def check_reference(candidate):
    _, key, references = candidate
    for reference in references:
        if grade_program(reference, key)[0] == "pass":
            return "reference_pass"
    return "source_asserts" if not references else "reference_failed"


def seal_selection(path, prompts, keys, meta):
    if path.joinpath("plan.json").is_file():
        if load_selection(path) != (prompts, keys):
            raise ValueError(f"Existing selection differs at {path}")
        return
    path.mkdir(parents=True, exist_ok=True)
    files = {"train-prompts.jsonl": prompts, "train-key.jsonl": keys}
    for filename, rows in files.items():
        write_jsonl(path / filename, rows)
    write_json(path / "plan.json", {**meta, "questions": len(prompts), "context": CONTEXT,
                                   "sha256": {n: digest(path / n) for n in files}})


def load_selection(path):
    plan = json.loads((path / "plan.json").read_text())
    rows = []
    for name in ("train-prompts.jsonl", "train-key.jsonl"):
        if digest(path / name) != plan["sha256"][name]:
            raise ValueError(f"Selection digest mismatch for {path / name}")
        rows.append(read_jsonl(path / name))
    prompt_ids, key_ids = ([r["id"] for r in part] for part in rows)
    if prompt_ids != key_ids or len(set(prompt_ids)) != plan["questions"] or len(prompt_ids) != plan["questions"]:
        raise ValueError(f"Selection IDs disagree at {path}")
    return tuple(rows)


def prepare(out, model, workers):
    from transformers import AutoTokenizer

    inputs = out / "inputs"
    source_manifest = inputs / "sources.json"
    sources = json.loads(source_manifest.read_text())
    paths = defaultdict(list)
    for source in sources:
        path = inputs / source["local_name"]
        if path.stat().st_size != source["bytes"] or digest(path) != source["sha256"]:
            raise ValueError(f"Upstream checksum mismatch for {path}")
        paths[source["name"]].append(path)
    panels = protected_rows(paths)
    write_jsonl(inputs / "evalplus-dedup.jsonl", panels)
    holdouts = Holdouts(panels)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    counts = Counter()
    supply = {}
    for name in ("acecode", "kodcode", "apps", "taco"):
        good = []
        for uid, prompt, key, refs in source_rows(name, paths[name]):
            if reason := holdouts.match(prompt["stem"], key):
                counts[f"{name}/{reason}"] += 1
                continue
            good.append((uid, prompt, key, refs))
        if name in {"apps", "taco"}:
            good.sort(key=lambda x: (len(x[2]["cases"]) // 32, x[0]))
        else:
            good.sort(key=lambda x: x[0])
        supply[name] = iter(good)
        counts[f"{name}/eligible_before_reference"] = len(good)
        print(f"{name}: {len(good)} candidate tasks after fixture and EvalPlus filters", flush=True)

    selected = []
    used_stems, used_origins, used_ids = set(), set(), set()
    with ThreadPoolExecutor(workers) as executor:
        for name, target in (("kodcode", 300), ("acecode", 1200), ("apps", 250), ("taco", 800)):
            kind = "function" if name in {"acecode", "kodcode"} else "stdio"
            accepted = sum(p["category"] == kind for _, p, _ in selected)
            while accepted < target:
                batch = []
                while len(batch) < min(48, target - accepted):
                    item = next(supply[name], None)
                    if item is None:
                        break
                    _, prompt, key, refs = item
                    entry = key.get("function")
                    instruction = (f"Implement the function `{entry}`." if entry else
                                   "Read the input from stdin and write the answer to stdout.")
                    messages = [{"role": "system", "content": TRAIN_SYSTEM},
                                {"role": "user", "content": f"{instruction}\n\n{prompt['stem']}"}]
                    length = len(apply_template(tokenizer, messages))
                    if length > (768 if entry else 896):
                        counts[f"{name}/prompt_too_long"] += 1
                        continue
                    batch.append(({**prompt, "messages": messages, "prompt_tokens": length}, key, refs))
                if not batch:
                    break
                for (prompt, key, _), status in zip(batch, executor.map(check_reference, batch), strict=True):
                    counts[f"{name}/{status}"] += 1
                    if status == "reference_failed":
                        continue
                    stem = tokens(prompt["stem"])
                    origin = prompt["origin_id"]
                    if stem in used_stems or prompt["id"] in used_ids or (origin and origin in used_origins):
                        counts[f"{name}/train_duplicate"] += 1
                        continue
                    used_stems.add(stem)
                    used_ids.add(prompt["id"])
                    if origin:
                        used_origins.add(origin)
                    selected.append((rank(prompt["id"]), {**prompt, "test_provenance": status}, key))
                    accepted += 1
                print(f"{name}: {accepted}/{target} {kind} questions ready", flush=True)

    _, prompts, keys = zip(*sorted(selected), strict=True)
    by_kind = Counter(p["category"] for p in prompts)
    if by_kind != QUOTA:
        raise ValueError(f"Not enough eligible problems for the sealed pilot: {dict(by_kind)}")
    meta = {"teacher": "Qwen3.5-9B", "cap": CAP, "question_counts": dict(by_kind),
            "sources": dict(Counter(p["source"] for p in prompts)), "audit_counts": dict(counts),
            "protected_panels": dict(Counter(r["panel"] for r in panels)),
            "holdout_sha256": digest(inputs / "evalplus-dedup.jsonl"), "sources_sha256": digest(source_manifest),
            "model_config_sha256": digest(model / "config.json"),
            "test_counts": {k: numeric_stats([len(row["cases"]) for row in keys if row["kind"] == k]) for k in QUOTA}}
    seal_selection(out / "selection", list(prompts), list(keys), meta)
    print(json.dumps(meta, ensure_ascii=False), flush=True)


def generate(args, selection, destination, devices, *, mode, cap):
    prompts, _ = load_selection(selection)
    if not prompts:
        return []
    destination.mkdir(parents=True, exist_ok=True)
    devices = devices[:len(prompts)]
    processes = []
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
           "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "TOKENIZERS_PARALLELISM": "false"}
    try:
        for shard, device in enumerate(devices):
            command = [sys.executable, "-u", str(ROOT / "qwen_math_cot_rollout.py"), "--data", str(selection),
                       "--partition", "train", "--model", str(args.model), "--out", str(destination),
                       "--tp", "1", "--devices", str(device), "--enforce-eager", "--gpu-memory-utilization", "0.86",
                       "--max-model-len", str(CONTEXT), "--max-tokens", str(cap), "--max-num-seqs", "32",
                       "--max-num-batched-tokens", "3072", "--teacher-style", "default", "--modes", mode,
                       "--num-shards", str(len(devices)), "--shard-index", str(shard), "--raw-only", "--reuse-raw",
                       "--generation-batch-size", "96"]
            log = destination / f"gpu-{device}.log"
            with log.open("a", encoding="utf-8") as stream:
                process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
            processes.append((process, log))
        for process, log in processes:
            if status := process.wait():
                raise RuntimeError(f"Generation exited {status}. See {log}")
    finally:
        for process, _ in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    result = []
    for shard in range(len(devices)):
        path = destination / mode
        if len(devices) > 1:
            path = path / f"shard-{shard}-of-{len(devices)}"
        rows = read_jsonl(path / "raw.jsonl")
        expect = [(p["id"], 0) for p in prompts[shard::len(devices)]]
        if [(row["id"], row["sample"]) for row in rows] != expect:
            raise ValueError(f"Generation slots disagree at {path}")
        from_batches = []
        for receipt in sorted((path / "batches").glob("batch-*.meta.json")):
            meta = json.loads(receipt.read_text())
            raw = receipt.with_name(receipt.name.replace(".meta.json", ".jsonl"))
            if meta["raw_sha256"] != digest(raw):
                raise ValueError(f"Generation digest mismatch for {raw}")
            from_batches.extend(read_jsonl(raw))
        if from_batches != rows:
            raise ValueError(f"Merged output differs from the generation receipts at {path}")
        result.extend(rows)
    return result


def judge_one(item):
    raw, key = item
    if raw["finish_reason"] != "stop":
        return "truncated" if raw["finish_reason"] == "length" else "invalid_finish", 0, None
    text = raw["text"]
    if key["kind"] == "trace":
        status, tests = grade_trace(text, key)
        return status, tests, text.strip()
    try:
        source, completion = extract_program(text)
    except ValueError:
        return "invalid_format", 0, None
    status, tests = grade_program(source, key)
    return status, tests, completion


def score(stage, prompts, keys, raw, tokenizer, workers, attempt, *, context=CONTEXT):
    prompt_index = {row["id"]: row for row in prompts}
    key_index = {row["id"]: row for row in keys}
    if len(raw) != len(prompt_index) or {row["id"] for row in raw} != set(prompt_index):
        raise ValueError(f"Incomplete or duplicate generation coverage for {stage}")
    audits, passed = [], []
    jobs = [(r, key_index[r["id"]]) for r in raw]
    with ThreadPoolExecutor(workers) as executor:
        for index, (r, (status, match, completion)) in enumerate(zip(raw, executor.map(judge_one, jobs), strict=True), 1):
            prompt = prompt_index[r["id"]]
            key = key_index[r["id"]]
            if status == "pass":
                n_tokens = len(tokenizer.encode(completion, add_special_tokens=False)) + 1
                if prompt["prompt_tokens"] + n_tokens > context:
                    status = "over_context"
                else:
                    passed.append({**prompt, "completion": completion, "completion_tokens": n_tokens,
                                   "question_weight": 1.0, "rollout_origin": "qwen35_9b_code_pilot",
                                   "sample": attempt, "verified_test_count": match})
            audits.append({"id": r["id"], "source": prompt["source"], "kind": key["kind"], "attempt": attempt,
                           "status": status, "matched_tests": match, "tests": len(key.get("cases", [None])),
                           "generated_tokens": r["completion_tokens"]})
            if index % 100 == 0 or index == len(raw):
                print(f"{stage.name}: graded {index}/{len(raw)} trajectories", flush=True)
    write_jsonl(stage / "audit.jsonl", audits)
    write_jsonl(stage / "verified.jsonl", passed)
    print(f"{stage.name}: {dict(Counter(a['status'] for a in audits))}", flush=True)
    return audits, passed


def subset(path, prompts, keys, selected, parent):
    p = [r for r in prompts if r["id"] in selected]
    k = [r for r in keys if r["id"] in selected]
    seal_selection(path, p, k, {"parent_plan_sha256": digest(parent / "plan.json")})
    return p, k


def make_traces(path, verified, all_keys, tokenizer, parent, limit=300):
    keys = {row["id"]: row for row in all_keys}
    selected = []
    for row in sorted(verified, key=lambda r: rank("trace/" + r["id"])):
        if row["category"] != "function":
            continue
        program, _ = extract_program(row["completion"])
        tree = ast.parse(program)
        if not any(isinstance(n, (ast.If, ast.For, ast.While, ast.comprehension)) for n in ast.walk(tree)):
            continue
        key = keys[row["id"]]
        for case in sorted(key["cases"], key=lambda c: rank(case_id(c))):
            args = case["args"] + [f"{name}={value}" for name, value in case["kwargs"].items()]
            call = f"{key['function']}({', '.join(args)})"
            if len(call) > 180 or len(case["expected"]) > 120:
                continue
            body = f"```python\n{program}\n```\n\nEvaluate `{call}`."
            messages = [{"role": "system", "content": TRACE_SYSTEM}, {"role": "user", "content": body}]
            length = len(apply_template(tokenizer, messages))
            if length > 896:
                continue
            qid = "code:train:trace:" + rank(row["id"])[:20]
            selected.append(({"id": qid, "category": "trace", "dataset": "code", "partition": "train",
                              "source_split": "train", "source": row["source"], "parent_id": row["id"],
                              "prompt_tokens": length, "messages": messages},
                             {"id": qid, "kind": "trace", "expected": case["expected"]}))
            break
        if len(selected) == limit:
            break
    p, k = (list(part) for part in zip(*selected, strict=True)) if selected else ([], [])
    seal_selection(path, p, k, {"parent_plan_sha256": digest(parent / "plan.json"), "cap": 384})
    return p, k


def curate_training(out, programs, traces):
    rows, rejected = [], []
    for row in [*programs, *traces]:
        block = FENCE.search(row["completion"])
        prose = row["completion"][:block.start()] if block else row["completion"]
        if BACKTRACK.search(prose):
            rejected.append({"id": row["id"], "kind": row["category"], "reason": "explicit_backtracking"})
        else:
            rows.append(row)
    result = sorted(rows, key=lambda row: row["id"])
    output = out / "train-sft-top2.jsonl"
    audit = out / "training-quality-audit.jsonl"
    write_jsonl(output, result)
    write_jsonl(audit, rejected)
    return {"training_rows": len(result), "training_by_kind": dict(Counter(r["category"] for r in result)),
            "training_quality_exclusions": dict(Counter(r["reason"] for r in rejected)),
            "training_completion_tokens": numeric_stats([r["completion_tokens"] for r in result]),
            "training_traces_sha256": digest(output), "training_quality_audit_sha256": digest(audit)}


def run(args):
    from transformers import AutoTokenizer

    selection = args.out / "selection"
    if (args.out / "complete.json").is_file():
        complete = json.loads((args.out / "complete.json").read_text())
        if digest(args.out / "train-sft-top2.jsonl") != complete["training_traces_sha256"]:
            raise ValueError("Output digest differs from the completed pilot")
        print(json.dumps(complete), flush=True)
        return
    prompts, keys = load_selection(selection)
    plan = json.loads((selection / "plan.json").read_text())
    if (Counter(p["category"] for p in prompts) != QUOTA or
            digest(args.out / "inputs/evalplus-dedup.jsonl") != plan["holdout_sha256"] or
            digest(args.model / "config.json") != plan["model_config_sha256"]):
        raise ValueError("The locked pilot inputs have changed")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    smoke_ids = {r["id"] for kind in QUOTA for r in [p for p in prompts if p["category"] == kind][:12]}
    smoke_selection = args.out / "smoke-selection"
    p, k = subset(smoke_selection, prompts, keys, smoke_ids, selection)
    print(f"Starting {len(p)}-question end-to-end smoke", flush=True)
    first_smoke = generate(args, smoke_selection, args.out / "smoke", args.devices[:1], mode="greedy", cap=CAP)
    score(args.out / "smoke", p, k, first_smoke, tokenizer, args.workers, 0)

    first_selection = args.out / "first-selection"
    subset(first_selection, prompts, keys, {p["id"] for p in prompts} - smoke_ids, selection)
    print(f"Generating {len(prompts) - len(p)} first draws", flush=True)
    first = first_smoke + generate(args, first_selection, args.out / "first", args.devices, mode="greedy", cap=CAP)
    first_audit, chosen = score(args.out / "first", prompts, keys, first, tokenizer, args.workers, 0)

    retry_ids = {a["id"] for a in first_audit if a["status"] != "pass"}
    retry_selection = args.out / "retry-selection"
    p, k = subset(retry_selection, prompts, keys, retry_ids, selection)
    retry_audit = []
    if p:
        print(f"Generating one retry for each of {len(p)} unresolved questions", flush=True)
        retry = generate(args, retry_selection, args.out / "retry", args.devices, mode="sample1", cap=CAP)
        retry_audit, passed = score(args.out / "retry", p, k, retry, tokenizer, args.workers, 1)
        chosen.extend(passed)

    trace_selection = args.out / "trace-selection"
    p, k = make_traces(trace_selection, chosen, keys, tokenizer, selection)
    trace_audit, traces = [], []
    if p:
        print(f"Generating {len(p)} execution traces from verified functions", flush=True)
        raw = generate(args, trace_selection, args.out / "trace", args.devices[:2], mode="greedy", cap=384)
        trace_audit, traces = score(args.out / "trace", p, k, raw, tokenizer, args.workers, 0)
    rows = sorted([*chosen, *traces], key=lambda row: row["id"])
    if len({r["id"] for r in rows}) != len(rows) or not {t["parent_id"] for t in traces} <= {r["id"] for r in chosen}:
        raise ValueError("Duplicate training records or unknown execution-trace parents")
    files = [folder / "audit.jsonl" for folder in (args.out / n for n in ("first", "retry", "trace"))]
    summary = {"pilot_questions": len(prompts), "first_verified": len(prompts) - len(retry_ids),
               "retry_questions": len(retry_ids), "newly_verified": len(chosen) - (len(prompts) - len(retry_ids)),
               "verified_program_questions": len(chosen), "trace_questions": len(p), "verified_execution_traces": len(traces),
               "verified_by_kind": dict(Counter(r["category"] for r in rows)),
               "first_results": dict(Counter(a["status"] for a in first_audit)),
               "retry_results": dict(Counter(a["status"] for a in retry_audit)),
               "trace_results": dict(Counter(a["status"] for a in trace_audit)),
               "completion_tokens": numeric_stats([r["completion_tokens"] for r in rows]),
               "total_length": numeric_stats([r["prompt_tokens"] + r["completion_tokens"] for r in rows]),
               "selected_sources": plan["sources"], "holdout_sha256": plan["holdout_sha256"],
               "selection_plan_sha256": digest(selection / "plan.json"),
               "audit_sha256": {str(f.relative_to(args.out)): digest(f) for f in files if f.is_file()},
               **curate_training(args.out, chosen, traces)}
    write_json(args.out / "complete.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 4])
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.devices)) != len(args.devices):
        parser.error("Use a positive worker count and distinct devices")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{args.mode}.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "prepare":
            smoke()
            prepare(args.out, args.model, args.workers)
        else:
            run(args)


if __name__ == "__main__":
    main()

"""Run the paired I/O prompt comparison and the larger, isolated code rollout."""

import argparse
import ast
import fcntl
import hashlib
import json
import re
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from qwen_code_cluster import MODEL, Worker, idle_workers, run_wave, workers
from qwen_code_rollout import (
    BACKTRACK, CAP, FENCE, INTERACTIVE, OFFENSIVE, OUT as PILOT, TRAIN_SYSTEM, Holdouts, apply_template, check_reference,
    grams, load_selection, make_traces, parquet_rows, rank, score, seal_selection, source_rows, stdio_checks, tokens, write_json,
)
from qwen_code_verify import FUNCTION_RUNNER, extract_program, sandbox_run
from teacher_rollouts import digest, numeric_stats, read_jsonl, write_jsonl


OUT = PILOT.parent / "expansion-v1"
SHORT_SYSTEM = (
    "Solve the programming exercise in Python using the standard library. Start with one short algorithm sentence "
    "of at most 20 words, then immediately give one complete fenced Python block. End at the closing fence."
)
NEW_QUOTAS = {"function": 8_000, "stdio": 4_000}
DEEP_PREFIX = re.compile(r"^Solve the following coding problem using the programming language python:\s*", re.I)


def fixture_hash(key):
    if key["kind"] != "stdio":
        return None
    cases = sorted((c["stdin"].rstrip("\r\n"), c["stdout"].strip("\n")) for c in key["cases"])
    return hashlib.sha256(json.dumps(cases).encode()).hexdigest()


class TrainDedup:
    def __init__(self):
        self.ids = set()
        self.stems = set()
        self.origins = set()
        self.fixtures = set()
        self.stdios = defaultdict(set)
        self.stdio_sizes = []

    def match(self, prompt, key):
        words = tokens(prompt["stem"])
        fingerprint = fixture_hash(key)
        if (prompt["id"] in self.ids or words in self.stems or prompt["origin_id"] in self.origins
                or fingerprint in self.fixtures):
            return True
        if key["kind"] == "stdio":
            signatures = grams(words, 13)
            matches = Counter(j for g in signatures for j in self.stdios.get(g, ()))
            return any(count >= 4 and count >= 0.65 * min(len(signatures), self.stdio_sizes[j])
                       for j, count in matches.items())
        return False

    def add(self, prompt, key):
        words = tokens(prompt["stem"])
        self.ids.add(prompt["id"])
        self.stems.add(words)
        if prompt["origin_id"]:
            self.origins.add(prompt["origin_id"])
        if key["kind"] == "stdio":
            self.fixtures.add(fixture_hash(key))
            signatures = grams(words, 13)
            j = len(self.stdio_sizes)
            self.stdio_sizes.append(len(signatures))
            for g in signatures:
                self.stdios[g].add(j)


def deepcoder_rows(paths):
    for path in paths:
        for row in parquet_rows(path, ["problem", "solutions", "tests"]):
            question = DEEP_PREFIX.sub("", row["problem"]).strip()
            tests = row["tests"] or ""
            if (not question or len(question) > 4400 or "<image>" in question or len(tests) > 85_000
                    or OFFENSIVE.search(question) or INTERACTIVE.search(question)):
                continue
            try:
                cases = json.loads(tests)
                if not isinstance(cases, list) or any(c.get("type") != "stdin_stdout" for c in cases):
                    continue
                data = json.dumps({"inputs": [c["input"] for c in cases], "outputs": [c["output"] for c in cases]})
                cases = stdio_checks(data)
                if len(cases) < 5:
                    continue
                for case in cases:
                    case["stdout"] = case["stdout"].strip("\n")
                if len({c["stdout"] for c in cases}) < 2:
                    continue
                references = []
                for text in sorted((s for s in (row["solutions"] or []) if isinstance(s, str)), key=len)[:12]:
                    if len(text) > 24_000:
                        continue
                    try:
                        code, _ = extract_program(text)
                    except ValueError:
                        continue
                    references.append(code)
                    if len(references) == 3:
                        break
                if not references:
                    continue
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            uid = rank("deepcoder/" + question)
            qid = f"code:train:deepcoder:{uid[:20]}"
            prompt = {"id": qid, "dataset": "code", "partition": "train", "source_split": "train",
                      "source": "deepcoder", "source_id": uid, "origin_id": "", "category": "stdio", "stem": question}
            yield uid, prompt, {"id": qid, "kind": "stdio", "cases": cases, "trim_outer_blank_lines": True}, references


def prepare_expansion(root, tokenizer):
    input_manifest = root / "inputs/sources.json"
    sources = json.loads(input_manifest.read_text())
    paths = defaultdict(list)
    for source in sources:
        path = Path(source["path"])
        if path.stat().st_size != source["bytes"] or digest(path) != source["sha256"]:
            raise ValueError(f"Source file differs from its pinned digest: {path}")
        paths[source["name"]].append(path)
    pilot_plan = json.loads((PILOT / "selection/plan.json").read_text())
    sealed_holdout = PILOT / "inputs/evalplus-dedup.jsonl"
    if digest(sealed_holdout) != pilot_plan["holdout_sha256"]:
        raise ValueError("EvalPlus decontamination roster has changed")
    holdouts = Holdouts(read_jsonl(sealed_holdout))
    dedup = TrainDedup()
    prompts, keys = load_selection(PILOT / "selection")
    for p, k in zip(prompts, keys, strict=True):
        dedup.add(p, k)

    for kind, targets in (("function", (("acecode", 2_700), ("kodcode", NEW_QUOTAS["function"]))),
                          ("stdio", (("taco", 2_000), ("deepcoder", NEW_QUOTAS["stdio"])) )):
        directory = root / f"selection-{kind}"
        if (directory / "plan.json").is_file():
            p, k = load_selection(directory)
            for prompt, key in zip(p, k, strict=True):
                dedup.add(prompt, key)
            continue
        selected, audit = [], Counter()
        with ThreadPoolExecutor(36) as executor:
            for name, goal in targets:
                rows = deepcoder_rows(paths[name]) if name == "deepcoder" else source_rows(name, paths[name])
                candidates = []
                for uid, prompt, key, refs in rows:
                    if reason := holdouts.match(prompt["stem"], key):
                        audit[f"{name}/{reason}"] += 1
                    elif dedup.match(prompt, key):
                        audit[f"{name}/duplicate"] += 1
                    else:
                        priority = (len(key["cases"]) // 32 if kind == "stdio" else 0, uid)
                        candidates.append((priority, prompt, key, refs))
                candidates.sort(key=lambda item: item[0])
                audit[f"{name}/candidates"] = len(candidates)
                print(f"{name}: {len(candidates)} eligible before reference checks", flush=True)
                pending = iter(candidates)
                while len(selected) < goal:
                    batch = []
                    while len(batch) < min(144, goal - len(selected)):
                        item = next(pending, None)
                        if item is None:
                            break
                        _, prompt, key, refs = item
                        if dedup.match(prompt, key):
                            audit[f"{name}/duplicate"] += 1
                            continue
                        entry = key.get("function")
                        instruction = (f"Implement the function `{entry}`." if entry else
                                       "Read the input from stdin and write the answer to stdout.")
                        messages = [{"role": "system", "content": TRAIN_SYSTEM},
                                    {"role": "user", "content": f"{instruction}\n\n{prompt['stem']}"}]
                        length = len(apply_template(tokenizer, messages))
                        if length > (768 if entry else 896):
                            audit[f"{name}/prompt_too_long"] += 1
                            continue
                        batch.append(({**prompt, "messages": messages, "prompt_tokens": length}, key, refs))
                    if not batch:
                        break
                    for (p, k, _), verdict in zip(batch, executor.map(check_reference, batch), strict=True):
                        audit[f"{name}/{verdict}"] += 1
                        if verdict == "reference_failed" or dedup.match(p, k):
                            continue
                        dedup.add(p, k)
                        selected.append((rank(p["id"]), {**p, "test_provenance": verdict}, k))
                    print(f"{kind}: {len(selected)}/{NEW_QUOTAS[kind]} ready after {name} reference checks", flush=True)
        _, p, k = zip(*sorted(selected), strict=True)
        result = {"target": NEW_QUOTAS[kind], "kind": kind, "sources": dict(Counter(r["source"] for r in p)),
                  "audit_counts": dict(audit), "holdout_sha256": digest(sealed_holdout),
                  "pilot_plan_sha256": digest(PILOT / "selection/plan.json"), "source_manifest_sha256": digest(input_manifest),
                  "reference_test_counts": numeric_stats([len(key["cases"]) for key in k])}
        seal_selection(directory, list(p), list(k), result)
        print(json.dumps({"sealed": len(p), **result}), flush=True)


def good_prose(row):
    block = FENCE.search(row["completion"])
    return not BACKTRACK.search(row["completion"][:block.start()] if block else row["completion"])


def shortened(prompt, tokenizer):
    messages = [{"role": "system", "content": SHORT_SYSTEM}, *prompt["messages"][1:]]
    return {**prompt, "messages": messages, "prompt_tokens": len(apply_template(tokenizer, messages)),
            "rollout_prompt_variant": "short"}


def device_plan(root, name="workers", detect=workers):
    path = root / f"{name}.json"
    if path.is_file():
        return [Worker(**row) for row in json.loads(path.read_text())]
    devices = detect()
    while not devices:
        print("Waiting for an available rollout device", flush=True)
        time.sleep(15)
        devices = detect()
    write_json(path, [vars(worker) for worker in devices])
    return devices


def probe(root, tokenizer, devices):
    phase = root / "short-io-probe"
    phase.mkdir(exist_ok=True)
    prompts, keys = load_selection(PILOT / "selection")
    p = {r["id"]: r for r in prompts if r["category"] == "stdio"}
    k = {r["id"]: r for r in keys if r["kind"] == "stdio"}
    first = {r["id"]: r["status"] for r in read_jsonl(PILOT / "first/audit.jsonl") if r["kind"] == "stdio"}
    retry = {r["id"]: r["status"] for r in read_jsonl(PILOT / "retry/audit.jsonl") if r["kind"] == "stdio"}
    hard = sorted((qid for qid in p if first[qid] == retry.get(qid) == "truncated"), key=rank)
    control_pass = sorted((qid for qid in p if first[qid] == "pass"), key=rank)[:90]
    control_other = sorted(set(p) - set(hard) - {qid for qid in p if first[qid] == "pass"}, key=rank)[:90]
    group = {qid: name for name, ids in (("double_truncated", hard), ("prior_pass", control_pass),
                                        ("other_unresolved_or_recovered", control_other)) for qid in ids}
    grouped, expected = [], []
    for qid in sorted(group, key=rank):
        pair = []
        variants = [("original", p[qid]), ("short", shortened(p[qid], tokenizer))]
        if int(rank(qid)[-1], 16) % 2:
            variants.reverse()
        for variant, prompt in variants:
            vid = f"{qid}|{variant}"
            pair.append({**prompt, "id": vid, "base_id": qid, "rollout_prompt_variant": variant, "probe_group": group[qid]})
            expected.append({**k[qid], "id": vid})
        grouped.append(pair)
    all_prompts = [p for pair in grouped for p in pair]
    selection = phase / "selection"
    seal_selection(selection, all_prompts, expected, {
        "generation_cap": CAP, "paired_questions": len(group), "groups": dict(Counter(group.values())),
        "pilot_plan_sha256": digest(PILOT / "selection/plan.json"), "short_system": SHORT_SYSTEM,
    })
    report_path = phase / "comparison.json"
    if report_path.is_file():
        result = json.loads(report_path.read_text())
        if result["rescued_sha256"] != digest(phase / "rescued.jsonl"):
            raise ValueError("The saved prompt-comparison rescue file has changed")
        return result
    raw = run_wave(root, "short-io-probe", grouped, devices)
    write_jsonl(phase / "raw.jsonl", raw)
    audit, verified = score(phase, all_prompts, expected, raw, tokenizer, 32, 0)
    outcomes = {r["id"]: r for r in audit}
    owners = {r["id"]: r["rollout_worker"] for r in raw}
    if any(owners[f"{qid}|short"] != owners[f"{qid}|original"] for qid in group):
        raise ValueError("A paired comparison moved across inference devices")
    slices = {}
    for name in ("all", *sorted(set(group.values()))):
        ids = [qid for qid, cohort in group.items() if name in ("all", cohort)]
        totals = {"questions": len(ids)}
        for variant in ("original", "short"):
            part = [outcomes[f"{qid}|{variant}"] for qid in ids]
            totals[variant] = {"pass": sum(r["status"] == "pass" for r in part),
                               "truncated": sum(r["status"] == "truncated" for r in part),
                               "completion_tokens": numeric_stats([r["generated_tokens"] for r in part])}
        totals["short_only"] = sum(outcomes[f"{qid}|short"]["status"] == "pass" and
                                  outcomes[f"{qid}|original"]["status"] != "pass" for qid in ids)
        totals["original_only"] = sum(outcomes[f"{qid}|short"]["status"] != "pass" and
                                     outcomes[f"{qid}|original"]["status"] == "pass" for qid in ids)
        slices[name] = totals
    primary = slices["all"]
    selected = (primary["short"]["pass"] >= primary["original"]["pass"] and
                primary["short"]["truncated"] < primary["original"]["truncated"])
    existing = {r["id"] for r in read_jsonl(PILOT / "train-sft-top2.jsonl")}
    rescued = []
    for row in verified:
        if row["base_id"] in existing or not good_prose(row) or row["rollout_prompt_variant"] != "short":
            continue
        rescued.append({**row, "id": row["base_id"], "rollout_worker": owners[row["id"]],
                        "rollout_origin": "qwen35_9b_short_io_probe"})
        existing.add(row["base_id"])
    write_jsonl(phase / "rescued.jsonl", rescued)
    result = {"slices": slices, "short_selected_for_expansion": selected, "rescued_questions": len(rescued),
              "workers": dict(Counter(r["rollout_worker"] for r in raw)), "raw_sha256": digest(phase / "raw.jsonl"),
              "rescued_sha256": digest(phase / "rescued.jsonl"), "selection_sha256": digest(selection / "plan.json")}
    write_json(report_path, result)
    print(json.dumps(result), flush=True)
    return result


def wait_for(path, producer):
    while not path.is_file():
        if producer.is_file() and producer.read_text().strip() != "0":
            raise RuntimeError(f"Required stage failed. See {producer.with_suffix('.log')}")
        time.sleep(12)


def rescue_remaining_io(root, tokenizer):
    phase = root / "remaining-io-rescue"
    phase.mkdir(exist_ok=True)
    report = phase / "complete.json"
    if report.is_file():
        return
    comparison = root / "short-io-probe/comparison.json"
    wait_for(comparison, root / "probe.exit")
    prompts, keys = load_selection(PILOT / "selection")
    existing = {r["id"] for path in (PILOT / "train-sft-top2.jsonl", root / "short-io-probe/rescued.jsonl")
                for r in read_jsonl(path)}
    k_index = {key["id"]: key for key in keys}
    pending = [shortened(p, tokenizer) for p in prompts if p["category"] == "stdio" and p["id"] not in existing]
    keys = [k_index[p["id"]] for p in pending]
    seal_selection(phase / "selection", pending, keys, {"source": "unresolved pilot stdin questions",
                                                       "prompt_comparison_sha256": digest(comparison)})
    def released_gcds():
        return [w for w in idle_workers() if w.host == "DiamondHill" and w.device < 4]

    devices = device_plan(root, "devices-remaining-io", detect=released_gcds)
    raw = run_wave(root, "remaining-io-rescue", [[p] for p in pending], devices, mode="sample1")
    owners = {r["id"]: r["rollout_worker"] for r in raw}
    audit, passed = score(phase, pending, keys, raw, tokenizer, 24, 2)
    rescued = [{**r, "rollout_origin": "qwen35_9b_remaining_io_rescue", "rollout_worker": owners[r["id"]]}
               for r in passed if good_prose(r)]
    export = phase / "accepted.jsonl"
    write_jsonl(export, rescued)
    result = {"questions": len(pending), "verified": len(passed), "accepted": len(rescued),
              "workers": dict(Counter(owners.values())), "status": dict(Counter(r["status"] for r in audit)),
              "accepted_sha256": digest(export)}
    write_json(report, result)
    print(json.dumps(result), flush=True)


def prefill_io(root):
    selection = root / "selection-stdio"
    wait_for(selection / "plan.json", root / "prepare.exit")
    phase = root / "early-stdio"
    phase.mkdir(exist_ok=True)
    report = phase / "complete.json"
    if report.is_file():
        return
    prompts, _ = load_selection(selection)
    devices = device_plan(root, "devices-early-stdio", detect=idle_workers)
    count = min(len(prompts) // 4, max(64, round(96 * sum(w.weight for w in devices))))
    chosen = [{**p, "rollout_prompt_variant": "original"} for p in prompts[:count]]
    raw = run_wave(root, "early-stdio", [[p] for p in chosen], devices)
    export = phase / "raw.jsonl"
    write_jsonl(export, raw)
    result = {"questions": len(raw), "workers": dict(Counter(r["rollout_worker"] for r in raw)),
              "raw_sha256": digest(export), "selection_sha256": digest(selection / "plan.json")}
    write_json(report, result)
    print(json.dumps(result), flush=True)


def program_wave(root, kind, tokenizer, use_short):
    phase = root / f"rollout-{kind}"
    phase.mkdir(exist_ok=True)
    report = phase / "complete.json"
    export = phase / "accepted.jsonl"
    if report.is_file():
        result = json.loads(report.read_text())
        if digest(export) != result["accepted_sha256"]:
            raise ValueError(f"Verified export has changed for {kind}")
        return read_jsonl(export), result
    selection = root / f"selection-{kind}"
    prompts, keys = load_selection(selection)
    prompts = [{**p, "rollout_prompt_variant": "original"} for p in prompts]
    p_index = {p["id"]: p for p in prompts}
    k_index = {k["id"]: k for k in keys}
    accepted, stats = [], {}
    need = list(p_index)
    for turn, mode in ((0, "greedy"), (1, "sample1")):
        if not need:
            break
        part = phase / mode
        part.mkdir(exist_ok=True)
        p, k = [p_index[qid] for qid in need], [k_index[qid] for qid in need]
        if kind == "stdio" and turn == 1 and use_short:
            p = [shortened(prompt, tokenizer) for prompt in p]
        raw = []
        if kind == "stdio" and turn == 0 and (root / "prefill-io.pid").is_file():
            early = root / "early-stdio"
            wait_for(early / "complete.json", root / "prefill-io.exit")
            receipt = json.loads((early / "complete.json").read_text())
            if digest(early / "raw.jsonl") != receipt["raw_sha256"] or digest(selection / "plan.json") != receipt["selection_sha256"]:
                raise ValueError("Early I/O shard differs from the sealed source")
            raw = read_jsonl(early / "raw.jsonl")
        generated = {r["id"] for r in raw}
        remaining = [[r] for r in p if r["id"] not in generated]
        if remaining:
            devices = device_plan(root, f"devices-{kind}-{mode}", detect=idle_workers)
            raw.extend(run_wave(root, f"{kind}-{mode}", remaining, devices, mode=mode))
        owners = {r["id"]: r["rollout_worker"] for r in raw}
        audit, verified = score(part, p, k, raw, tokenizer, 36, turn)
        clean = [{**r, "rollout_origin": "qwen35_9b_code_expansion", "rollout_worker": owners[r["id"]]}
                 for r in verified if good_prose(r)]
        accepted.extend(clean)
        passed = {r["id"] for r in clean}
        need = [qid for qid in need if qid not in passed]
        stats[mode] = {"statuses": dict(Counter(r["status"] for r in audit)), "accepted": len(clean),
                       "explicit_backtracking": len(verified) - len(clean), "workers": dict(Counter(owners.values())),
                       "audit_sha256": digest(part / "audit.jsonl")}
    if len({r["id"] for r in accepted}) != len(accepted):
        raise ValueError(f"Duplicate accepted {kind} trajectories")
    write_jsonl(export, sorted(accepted, key=lambda r: r["id"]))
    result = {"questions": len(prompts), "accepted": len(accepted), "rounds": stats, "accepted_sha256": digest(export),
              "selection_sha256": digest(selection / "plan.json")}
    write_json(report, result)
    return accepted, result


def replay_trace_case(item, parents):
    prompt, key = item
    call = prompt["messages"][1]["content"].rsplit("\n\nEvaluate `", 1)[1].removesuffix("`.")
    node = ast.parse(call, mode="eval").body
    args = [repr(ast.literal_eval(n)) for n in node.args]
    kwargs = {kw.arg: repr(ast.literal_eval(kw.value)) for kw in node.keywords}
    code, _ = extract_program(parents[prompt["parent_id"]]["completion"])
    with tempfile.TemporaryDirectory(prefix="skipllm-code-trace-") as directory:
        path = Path(directory) / "solution.py"
        path.write_text(code, encoding="utf-8")
        status, output = sandbox_run(path, ["-c", FUNCTION_RUNNER], json.dumps([node.func.id, [[args, kwargs]]]))
    if status != "ok":
        return None
    try:
        expected, = json.loads(output)
        ast.literal_eval(expected)
    except (SyntaxError, ValueError, TypeError):
        return None
    return prompt, {**key, "expected": expected}


def trace_wave(root, functions, tokenizer):
    phase = root / "rollout-trace"
    phase.mkdir(exist_ok=True)
    selection = root / "selection-function"
    _, keys = load_selection(selection)
    p, k = make_traces(phase / "candidates", functions, keys, tokenizer, selection, limit=2000)
    parents = {r["id"]: r for r in functions}
    with ThreadPoolExecutor(32) as pool:
        accepted = [item for item in pool.map(lambda item: replay_trace_case(item, parents), zip(p, k, strict=True))
                    if item is not None]
    if not accepted:
        return [], {"questions": 0, "accepted": 0}
    prompts, keys = map(list, zip(*accepted, strict=True))
    seal_selection(phase / "selection", prompts, keys, {"oracle": "actual isolated Python return values", "cap": 384})
    devices = device_plan(root, "devices-trace", detect=idle_workers)
    raw = run_wave(root, "trace-greedy", [[r] for r in prompts], devices, cap=384)
    audit, verified = score(phase, prompts, keys, raw, tokenizer, 32, 0)
    clean = [{**r, "rollout_origin": "qwen35_9b_code_expansion_trace"} for r in verified if good_prose(r)]
    return clean, {"oracle_replayed": len(prompts), "accepted": len(clean),
                   "statuses": dict(Counter(r["status"] for r in audit)), "audit_sha256": digest(phase / "audit.jsonl")}


def run_expansion(root, tokenizer):
    report = root / "complete.json"
    output = root / "train-sft-top2.jsonl"
    if report.is_file():
        if digest(output) != json.loads(report.read_text())["training_traces_sha256"]:
            raise ValueError("Completed expansion export changed")
        return
    comparison = root / "short-io-probe/comparison.json"
    wait_for(comparison, root / "probe.exit")
    probe_result = json.loads(comparison.read_text())
    recovered = root / "short-io-probe/rescued.jsonl"
    pilot = PILOT / "train-sft-top2.jsonl"
    if (digest(recovered) != probe_result["rescued_sha256"] or
            digest(pilot) != json.loads((PILOT / "complete.json").read_text())["training_traces_sha256"]):
        raise ValueError("Pilot or prompt comparison accepted data changed")
    batches, summaries = [], {}
    for kind in ("function", "stdio"):
        print(f"Waiting for sealed {kind} expansion inputs", flush=True)
        wait_for(root / f"selection-{kind}/plan.json", root / "prepare.exit")
        batch, summaries[kind] = program_wave(root, kind, tokenizer, probe_result["short_selected_for_expansion"])
        batches.append(batch)
    traces, summaries["trace"] = trace_wave(root, batches[0], tokenizer)
    additional = []
    if (root / "io-rescue.pid").is_file():
        more = root / "remaining-io-rescue"
        wait_for(more / "complete.json", root / "io-rescue.exit")
        summaries["pilot_io_rescue"] = json.loads((more / "complete.json").read_text())
        if digest(more / "accepted.jsonl") != summaries["pilot_io_rescue"]["accepted_sha256"]:
            raise ValueError("Supplemental I/O rescue export changed")
        additional = read_jsonl(more / "accepted.jsonl")
    all_rows = sorted([*read_jsonl(pilot), *read_jsonl(recovered), *additional, *batches[0], *batches[1], *traces],
                      key=lambda r: r["id"])
    if len({r["id"] for r in all_rows}) != len(all_rows) or any(
        r["prompt_tokens"] + r["completion_tokens"] > 2048 or r["question_weight"] != 1.0 for r in all_rows
    ):
        raise ValueError("Expanded training IDs, context or weights failed validation")
    write_jsonl(output, all_rows)
    result = {"stages": summaries, "pilot_rows": len(read_jsonl(pilot)), "probe_rescued": len(read_jsonl(recovered)),
              "io_prompt_policy": "original_first_short_retry" if probe_result["short_selected_for_expansion"] else "original",
              "training_questions": len(all_rows),
              "training_by_kind": dict(Counter(p["category"] for p in all_rows)),
              "training_tokens": numeric_stats([p["completion_tokens"] for p in all_rows]),
              "training_traces_sha256": digest(output)}
    write_json(report, result)
    print(json.dumps(result), flush=True)


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("probe", "prepare", "scale", "io-rescue", "prefill-io"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{args.mode}.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        if args.mode == "prepare":
            prepare_expansion(args.out, tokenizer)
        elif args.mode == "scale":
            run_expansion(args.out, tokenizer)
        elif args.mode == "io-rescue":
            rescue_remaining_io(args.out, tokenizer)
        elif args.mode == "prefill-io":
            prefill_io(args.out)
        else:
            probe(args.out, tokenizer, device_plan(args.out))


if __name__ == "__main__":
    main()

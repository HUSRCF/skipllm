"""Calibrate an online route on development prompts, then evaluate the frozen pair."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from native_reader_gpu_availability import TIMING_GPU_BUSY, TIMING_GPU_ENV, TimingGPUOccupied, check_timing_gpu
from native_reader_qwen35_pilot_diagnostics import (
    Batches, average_ranks, collect, development_rows, generate, load_inputs, predict, score_policy,
    signed_gain, top, write_json,
)
from native_reader_qwen35_route_boundary import fit


QA_DEMONSTRATIONS = {
    "SQuAD": (
        "Context: The robotics club held its final meeting in the library.\nQuestion: Where was its final meeting?\nAnswer: the library",
        "Context: Lina recorded the temperature on Tuesday morning.\nQuestion: Who recorded the temperature?\nAnswer: Lina",
        "Context: The workshop begins in April and ends in June.\nQuestion: When does the workshop begin?\nAnswer: April",
        "Context: Each box contains six colored pencils.\nQuestion: How many pencils are in each box?\nAnswer: six",
    ),
    "PopQA": (
        "Question: What is the chemical symbol for gold?\nAnswer: Au",
        "Question: What is the smallest prime number?\nAnswer: 2",
        "Question: Which planet is closest to the Sun?\nAnswer: Mercury",
        "Question: What is an angle of exactly 90 degrees called?\nAnswer: a right angle",
    ),
}


def measure(models, prompts, thresholds, length, seed, heads=None):
    results = {name: [] for name in thresholds}
    arms = list(thresholds)
    order = np.random.default_rng(seed)
    dynamic = models["dynamic"]
    original = dynamic.route
    try:
        for row in prompts:
            check_timing_gpu()
            for name in order.permutation(arms):
                model = models["static18" if name == "static18" else "dynamic"]
                if heads is not None and name in heads:
                    dynamic.route = heads[name]
                results[name].append(generate(model, row[None], thresholds[name], length))
        check_timing_gpu()
    finally:
        dynamic.route = original
    return {name: dict(total_ms=float(np.mean([trial["total_ms"] for trial in trials])),
                       mean_layers=18 if name == "static18" else
                       15 + 9 * sum(t["deep_tokens"] for t in trials) / (len(trials) * length), samples=trials)
            for name, trials in results.items()}


def normalize(text):
    lowered = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", lowered).split())


def answer_metrics(prediction, answers):
    pred = normalize(prediction)
    words = pred.split()
    scores = []
    for answer in answers:
        gold = normalize(answer)
        target = gold.split()
        shared = sum((Counter(words) & Counter(target)).values())
        f1 = 2 * shared / (len(words) + len(target)) if shared else float(words == target)
        scores.append((float(pred == gold), f1))
    return max(x[0] for x in scores), max(x[1] for x in scores)


def qa_examples(root, tokenizer, count, *, prompt_style="chat"):
    manifest = json.loads((root / "manifest.json").read_text())
    for entry in manifest.values():
        if hashlib.sha256((root / entry["file"]).read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("Question answering data differs from the registered source")
    with (root / manifest["PopQA"]["file"]).open() as stream:
        pop = [(record["id"], record["question"], None, json.loads(record["possible_answers"]))
               for record in csv.DictReader(stream, delimiter="\t")]
    squad = [(qa["id"], qa["question"], paragraph["context"], [answer["text"] for answer in qa["answers"]])
             for article in json.loads((root / manifest["SQuAD"]["file"]).read_text())["data"]
             for paragraph in article["paragraphs"] for qa in paragraph["qas"]]
    selected = {}
    for name, examples in (("PopQA", pop), ("SQuAD", squad)):
        chosen = []
        for index in np.random.default_rng(401).permutation(len(examples)):
            identifier, question, context, answers = examples[index]
            instruction = (f"Answer with only a short answer.\nQuestion: {question}" if context is None else
                           f"Answer by copying only the short answer span from the passage.\n"
                           f"Passage: {context}\nQuestion: {question}")
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if 2 <= len(tokens) <= 512 and answers:
                # Select the same question IDs under either prompt style.
                if prompt_style == "plain-four-shot":
                    target = f"Question: {question}\nAnswer:"
                    if context is not None:
                        target = f"Context: {context}\n{target}"
                    prompt = "\n\n".join((*QA_DEMONSTRATIONS[name], target))
                    tokens = tokenizer.encode(prompt, add_special_tokens=False)
                chosen.append((identifier, tokens, answers))
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Too few eligible questions in {name}")
        selected[name] = chosen
    return selected, manifest


@torch.inference_mode()
def answer(model, prompt_tokens, threshold, eos, max_new, *, forced=None, newline_tokenizer=None):
    prompt = torch.tensor([prompt_tokens], device="cuda")
    cache = model.reader.make_cache()
    token = prompt[:, -1:]
    generated = []
    routes = []
    targets = torch.tensor(forced, device="cuda") if forced is not None else None
    nll = torch.zeros((), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        model.reader.write(prompt[:, :-1], cache=cache)
        for index in range(max_new):
            logits, short = model.decode(token, cache, len(prompt_tokens) - 1 + index, threshold)
            routes.append(int(not short))
            if targets is None:
                token = logits[:, -1].argmax(-1, keepdim=True)
                position = int(token.item())
            else:
                token = targets[index:index + 1].reshape(1, 1)
                scores = logits[:, -1].float()
                nll += (scores.logsumexp(-1) - scores.gather(1, token).flatten()).sum()
                position = forced[index]
            generated.append(position)
            if targets is None and (position in eos or (newline_tokenizer is not None and
                                                       "\n" in newline_tokenizer.decode(generated))):
                break
        torch.cuda.synchronize()
    return generated, routes, (time.perf_counter() - tick) * 1000, float(nll) / math.log(2) if forced else None


@torch.inference_mode()
def teacher_answer(teacher, prompt, eos, max_new, *, newline_tokenizer=None):
    token = torch.tensor([prompt], device="cuda")
    cache = None
    result = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(max_new):
            output = teacher(input_ids=token, past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            token = F.linear(output.last_hidden_state[:, -1], teacher.embed_tokens.weight).argmax(-1, keepdim=True)
            value = int(token.item())
            result.append(value)
            if value in eos or (newline_tokenizer is not None and "\n" in newline_tokenizer.decode(result)):
                break
    return result


def decode_answer(tokenizer, emitted, *, first_line=False):
    text = tokenizer.decode(emitted, skip_special_tokens=True)
    return (text.partition("\n")[0] if first_line else text).strip()


@torch.inference_mode()
def teacher_answer_bits(teacher, prompt, forced):
    inputs = torch.tensor([prompt + forced[:-1]], device="cuda")
    targets = torch.tensor(forced, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = teacher(input_ids=inputs, use_cache=False).last_hidden_state[0, -len(forced):]
        logits = F.linear(hidden, teacher.embed_tokens.weight).float()
    return float(F.cross_entropy(logits, targets, reduction="sum")) / math.log(2)


def emitted_roles(tokenizer, emitted, aliases, eos):
    matched = set()
    for alias in aliases:
        forms = {alias, alias.lower()}
        for text in forms | {f" {form}" for form in forms}:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if not tokens:
                continue
            for offset in range(len(emitted) - len(tokens) + 1):
                if tokens == emitted[offset:offset + len(tokens)]:
                    matched.update(range(offset, offset + len(tokens)))
    return ["stop" if value in eos else "answer_alias" if index in matched else
            "outside_matched_alias" if matched else "unmatched_output" for index, value in enumerate(emitted)]


def route_counts(rows):
    counts, deep = Counter(), Counter()
    for row in rows:
        for role, routed in zip(row["generated_roles"], row["generated_routes"]):
            counts[role] += 1
            deep[role] += routed
        counts["forced_answer"] += len(row["forced_routes"])
        deep["forced_answer"] += sum(row["forced_routes"])
    return {role: dict(tokens=n, deep=deep[role], fraction=deep[role] / n) for role, n in counts.items()}


def compare_answers(rows, reference, ids):
    by_id = {row["id"]: row for row in rows}
    paired = [(row, by_id[row["id"]]) for row in reference if ids is None or row["id"] in ids]
    if not paired:
        return dict(count=0)
    draws = np.random.default_rng(129).integers(len(paired), size=(4096, len(paired)))
    result = {"count": len(paired)}
    for metric in ("em", "f1", "nll_bits"):
        a, b = (np.asarray([pair[index][metric] for pair in paired]) for index in (0, 1))
        delta = b - a
        result[metric] = dict(static18_mean=float(a.mean()), dynamic_mean=float(b.mean()),
                              dynamic_minus_static=float(delta.mean()),
                              paired_ci95=np.quantile(delta[draws].mean(-1), [.025, .975]).tolist())
    wins, losses = (sum(a["em"] < b["em"] for a, b in paired), sum(a["em"] > b["em"] for a, b in paired))
    n = wins + losses
    probability = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / (2 ** n)) if n else 1.
    result["discordant_em"] = dict(dynamic_only=wins, static_only=losses, mcnemar_exact_p=probability)
    return result


def run_qa(models, teacher, args, threshold, head):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    style = getattr(args, "qa_prompt_style", "chat")
    first_line = style == "plain-four-shot"
    stop = tokenizer if first_line else None
    tests, sources = qa_examples(args.qa, tokenizer, args.examples, prompt_style=style)
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
           tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    choices = {"static18": (models["static18"], None),
               "dynamic-online": (models["dynamic"], threshold), "dynamic-full": (models["dynamic"], None)}
    data = {}
    order = np.random.default_rng(123)
    for task, examples in tests.items():
        trials = {name: [] for name in choices}
        teacher_rows = []
        for identifier, prompt, valid in examples:
            target = " " + valid[0].lstrip() if first_line else valid[0]
            canonical = tokenizer.encode(target, add_special_tokens=False)
            if not canonical:
                raise ValueError(f"Empty canonical answer for {task} {identifier}")
            for name in order.permutation(list(choices)):
                model, limit = choices[name]
                emitted, generated_routes, wall, _ = answer(model, prompt, limit, eos, args.answer_tokens,
                                                            newline_tokenizer=stop)
                _, forced_routes, _, bits = answer(model, prompt, limit, eos, len(canonical), forced=canonical)
                decoded = decode_answer(tokenizer, emitted, first_line=first_line)
                exact, f1 = answer_metrics(decoded, valid)
                row = dict(id=identifier, prediction=decoded, em=exact, f1=f1, tokens=len(emitted),
                           nll_bits=bits, canonical_tokens=len(canonical), total_ms=wall,
                           mean_layers=18 if name == "static18" else 15 + 9 * sum(generated_routes) / len(emitted))
                if name == "dynamic-online":
                    row.update(generated_routes=generated_routes, generated_roles=emitted_roles(tokenizer, emitted, valid, eos),
                               forced_routes=forced_routes)
                trials[name].append(row)
            if task == "PopQA" or first_line:
                emitted = teacher_answer(teacher, prompt, eos, args.answer_tokens, newline_tokenizer=stop)
                decoded = decode_answer(tokenizer, emitted, first_line=first_line)
                exact, f1 = answer_metrics(decoded, valid)
                teacher_rows.append(dict(id=identifier, prediction=decoded, em=exact, f1=f1,
                                         nll_bits=teacher_answer_bits(teacher, prompt, canonical)))
        arms = {name: dict(count=len(rows), **{metric: float(np.mean([row[metric] for row in rows]))
                     for metric in ("em", "f1", "nll_bits")}, samples=rows) for name, rows in trials.items()}
        data[task] = dict(arms=arms, primary_metric="nll_bits" if task == "PopQA" else "em",
                          route_counts=route_counts(trials["dynamic-online"]),
                          paired=compare_answers(trials["dynamic-online"], trials["static18"], None))
        if teacher_rows:
            solved = {row["id"] for row in teacher_rows if row["em"] == 1}
            data[task].update(teacher=teacher_rows, teacher_solved_count=len(solved),
                              teacher_solved_paired=compare_answers(trials["dynamic-online"], trials["static18"], solved))
        print(f"completed {task} on {len(examples)} paired prompts", flush=True)
    write_json(args.out / "qa.json", dict(sources=sources, head=head, threshold=threshold, results=data,
        prompt_style=style, stop_text="\n" if first_line else None,
        demonstrations=QA_DEMONSTRATIONS if first_line else {},
        token_regions="Emitted answer aliases use token matches. Out-of-alias positions are reported only on matched outputs. "
                      "Forced answer tokens use the first registered alias with the same prefix and route threshold."))


def spearman(score, gain):
    a, b = average_ranks(score), average_ranks(gain)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None


def calibrate(models, heads, scores, stats, n_cal, prompts, args):
    thresholds = {"static18": None}
    policy_heads = {}
    policy_probe = {}
    for head, probe in heads.items():
        candidates = [float(np.quantile(scores[head][:n_cal], 1 - p, method="higher"))
                      for p in (.10, .20, .30, .40, .50, .60, .70, .80)]
        for index, candidate in enumerate(sorted(set(candidates) | {1e9})):
            name = f"{head}-{index}" if candidate < 1e9 else f"{head}-all-short"
            thresholds[name] = candidate
            policy_heads[name] = probe
            policy_probe[name] = head
    model = models["dynamic"]
    original = model.route
    for probe in heads.values():
        model.route = probe
        generate(model, prompts[:1], 1e9, min(12, args.new_tokens))
        generate(model, prompts[:1], None, min(12, args.new_tokens))
    model.route = original
    generate(models["static18"], prompts[:1], None, min(12, args.new_tokens))
    timing = measure(models, prompts, thresholds, args.new_tokens, 239, heads=policy_heads)
    limit = timing["static18"]["total_ms"]
    for key, head in policy_probe.items():
        goes_deep = scores[head][:n_cal] > thresholds[key]
        timing[key].update(head=head, cal_depth_rate=float(goes_deep.mean()),
                           cal_ce=float(np.where(goes_deep, stats["deep"][:n_cal], stats["short"][:n_cal]).mean()))
    eligible = [key for key in policy_heads if timing[key]["total_ms"] <= limit and
                timing[key]["mean_layers"] <= args.mean_layers]
    selected = min(eligible, key=lambda key: (timing[key]["cal_ce"], -timing[key]["mean_layers"])) if eligible else "joint-all-short"
    return selected, policy_probe[selected], thresholds, timing, bool(eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "weights", "qa", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cal-prompts", type=int, default=16)
    parser.add_argument("--test-prompts", type=int, default=36)
    parser.add_argument("--quality-rows", type=int, default=368)
    parser.add_argument("--probe-data", type=Path)
    parser.add_argument("--benchmarks", type=Path)
    parser.add_argument("--qa-prompt-style", choices=("chat", "plain-four-shot"), default="chat")
    parser.add_argument("--probe-rows", type=int, default=2048)
    parser.add_argument("--examples", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--answer-tokens", type=int, default=24)
    parser.add_argument("--mean-layers", type=float, default=17.77)
    parser.set_defaults(batch=2, chunk=128)
    args = parser.parse_args()
    if min(args.cal_prompts, args.test_prompts, args.quality_rows, args.examples, args.new_tokens,
           args.answer_tokens, args.probe_rows) < 1:
        parser.error("Evaluation sizes must be positive")
    if not 15 < args.mean_layers < 24:
        parser.error("The mean layer budget must allow both paths")
    source, models, data, info = load_inputs(args)
    cal, heldout = development_rows(len(data["dev"]))
    audit_rows = heldout[:args.quality_rows]
    context = info["context"]
    probe_data = args.probe_data or args.data
    manifest_bytes = (probe_data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["context"] != context:
        raise ValueError("Probe data and development context lengths differ")
    train = Batches(probe_data, manifest["row_length"], manifest["splits"]["train"]).rows
    train_ids = np.random.default_rng(5028).choice(len(train), args.probe_rows, replace=False)
    dynamic = models["dynamic"]
    rate = (args.mean_layers - 15) / 9
    source.cuda()
    fit_features, fit_stats = collect(source, dynamic, train, train_ids, args)
    dev_features, stats = collect(source, dynamic, data["dev"], np.concatenate([cal, audit_rows]), args, models["static18"])
    fit_features = fit_features.cuda()
    gain = signed_gain(fit_stats, "teacher_to_")
    refit, _ = fit(fit_features, gain, rate, 3, boundary=True)
    heads = {"joint": dynamic.route, "refit": refit}
    predictions = {"joint": stats["original"], "refit": predict(refit, dev_features.cuda())}
    fit_spearman = {"joint": spearman(fit_stats["original"], gain), "refit": spearman(predict(refit, fit_features), gain)}
    torch.save({key: value.cpu() for key, value in refit.state_dict().items()}, args.out / "probe-refit.pt")
    del fit_features, dev_features
    torch.cuda.empty_cache()
    n_cal = len(cal) * context
    prompts = torch.as_tensor(data["dev"][cal[:args.cal_prompts], :128].astype(np.int64), device="cuda")
    chosen, head, policies, calibration, eligible = calibrate(models, heads, predictions, stats, n_cal, prompts, args)
    threshold = policies[chosen]
    dynamic.route = heads[head]
    prompts = torch.as_tensor(data["dev"][heldout[:args.test_prompts], :128].astype(np.int64), device="cuda")
    timing = measure(models, prompts, {"static18": None, "dynamic-online": threshold, "dynamic-full": None},
                     args.new_tokens, 719)
    audit = {name: value[n_cal:] for name, value in stats.items()}
    counts = np.random.default_rng(739).integers(len(audit_rows), size=(2048, len(audit_rows)))
    quality = score_policy(predictions[head][n_cal:] > threshold, audit, context, counts)
    expected = signed_gain(stats, "teacher_to_")
    comparisons = {}
    for name, score in predictions.items():
        take = top(score[n_cal:], math.floor(rate * len(audit["deep"])))
        comparisons[name] = dict(fit_spearman=fit_spearman[name], calibration_spearman=spearman(score[:n_cal], expected[:n_cal]),
                                 audit_spearman=spearman(score[n_cal:], expected[n_cal:]),
                                 exact_audit_budget=score_policy(take, audit, context, counts))
    write_json(args.out / "paired-evaluation.json", dict(
        **info, gpu_uuid=os.environ.get(TIMING_GPU_ENV), target_mean_layers=args.mean_layers,
        selected=chosen, head=head, threshold=threshold, calibration=calibration,
        calibration_thresholds=policies, calibration_met_both_limits=eligible, timing=timing, routed_ce=quality,
        probe_fit_tokens=len(train_ids) * context, probe_data_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        calibration_tokens=n_cal, audit_tokens=len(audit_rows) * context, probe_comparisons=comparisons,
        full_path_ce={name: float(audit[name].mean()) for name in ("deep", "short", "static18", "teacher")},
    ))
    run_qa(models, source, args, threshold, head)
    if args.benchmarks is not None:
        from native_reader_qwen35_choice_eval import run_choice_tasks

        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        run_choice_tasks(models, source, tokenizer, args.benchmarks, threshold, args.out)


if __name__ == "__main__":
    try:
        main()
    except TimingGPUOccupied as error:
        print(error, flush=True)
        raise SystemExit(TIMING_GPU_BUSY) from error

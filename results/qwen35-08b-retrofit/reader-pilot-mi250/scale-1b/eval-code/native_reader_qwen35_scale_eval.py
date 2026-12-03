"""Calibrate an online route on development prompts, then evaluate the frozen pair."""

import argparse
import csv
import hashlib
import json
import re
import string
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from native_reader_qwen35_pilot_diagnostics import (
    collect, development_rows, generate, load_inputs, score_policy, write_json,
)


def measure(models, prompts, thresholds, length, seed):
    results = {name: [] for name in thresholds}
    arms = list(thresholds)
    order = np.random.default_rng(seed)
    for row in prompts:
        for name in order.permutation(arms):
            model = models["static18" if name == "static18" else "dynamic"]
            results[name].append(generate(model, row[None], thresholds[name], length))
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


def qa_examples(root, tokenizer, count):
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
                chosen.append((identifier, tokens, answers))
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Too few eligible questions in {name}")
        selected[name] = chosen
    return selected, manifest


@torch.inference_mode()
def answer(model, prompt_tokens, threshold, eos, max_new):
    prompt = torch.tensor([prompt_tokens], device="cuda")
    cache = model.reader.make_cache()
    token = prompt[:, -1:]
    generated = []
    deep = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        tick = time.perf_counter()
        model.reader.write(prompt[:, :-1], cache=cache)
        for index in range(max_new):
            logits, short = model.decode(token, cache, len(prompt_tokens) - 1 + index, threshold)
            token = logits[:, -1].argmax(-1, keepdim=True)
            deep += int(not short)
            position = int(token.item())
            generated.append(position)
            if position in eos:
                break
        torch.cuda.synchronize()
    return generated, deep, (time.perf_counter() - tick) * 1000


def run_qa(models, args, threshold):
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tests, sources = qa_examples(args.qa, tokenizer, args.examples)
    eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>"),
           tokenizer.convert_tokens_to_ids("<|endoftext|>")}
    choices = {"static18": (models["static18"], None),
               "dynamic-online": (models["dynamic"], threshold), "dynamic-full": (models["dynamic"], None)}
    data = {}
    order = np.random.default_rng(123)
    for task, examples in tests.items():
        trials = {name: [] for name in choices}
        for identifier, prompt, valid in examples:
            for name in order.permutation(list(choices)):
                model, limit = choices[name]
                emitted, deep, wall = answer(model, prompt, limit, eos, args.answer_tokens)
                decoded = tokenizer.decode(emitted, skip_special_tokens=True).strip()
                exact, f1 = answer_metrics(decoded, valid)
                trials[name].append(dict(id=identifier, prediction=decoded, em=exact, f1=f1, tokens=len(emitted),
                                         total_ms=wall, mean_layers=18 if name == "static18" else 15 + 9 * deep / len(emitted)))
        data[task] = {name: dict(count=len(rows), em=float(np.mean([r["em"] for r in rows])),
                                 f1=float(np.mean([r["f1"] for r in rows])), samples=rows)
                      for name, rows in trials.items()}
        print(f"completed {task} on {len(examples)} paired prompts", flush=True)
    write_json(args.out / "qa.json", dict(sources=sources, threshold=threshold, results=data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "weights", "qa", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--cal-prompts", type=int, default=16)
    parser.add_argument("--test-prompts", type=int, default=36)
    parser.add_argument("--quality-rows", type=int, default=368)
    parser.add_argument("--examples", type=int, default=256)
    parser.add_argument("--new-tokens", type=int, default=48)
    parser.add_argument("--answer-tokens", type=int, default=24)
    parser.add_argument("--mean-layers", type=float, default=17.77)
    parser.set_defaults(batch=2, chunk=128)
    args = parser.parse_args()
    if min(args.cal_prompts, args.test_prompts, args.quality_rows, args.examples, args.new_tokens, args.answer_tokens) < 1:
        parser.error("Evaluation sizes must be positive")
    source, models, data, info = load_inputs(args)
    cal, heldout = development_rows(len(data["dev"]))
    audit_rows = heldout[:args.quality_rows]
    source.cuda()
    _, stats = collect(source, models["dynamic"], data["dev"], np.concatenate([cal, audit_rows]), args, models["static18"])
    source.cpu()
    torch.cuda.empty_cache()
    n_cal = len(cal) * info["context"]
    scores = stats["original"][:n_cal]
    candidates = [float(np.quantile(scores, 1 - p, method="higher")) for p in (.10, .20, .30, .40, .50, .60, .70, .80)]
    policies = {"static18": None, **{f"route-{i}": threshold for i, threshold in enumerate(candidates)}, "all-short": 1e9}
    prompts = torch.as_tensor(data["dev"][cal[:args.cal_prompts], :128].astype(np.int64), device="cuda")
    for name in ("static18", "all-short", "route-7"):
        generate(models["static18" if name == "static18" else "dynamic"], prompts[:1], policies[name], min(12, args.new_tokens))
    calibration = measure(models, prompts, policies, args.new_tokens, 239)
    limit = calibration["static18"]["total_ms"]
    eligible = [key for key, row in calibration.items() if key != "static18" and
                row["total_ms"] <= limit and row["mean_layers"] <= args.mean_layers]
    chosen = max(eligible, key=lambda key: calibration[key]["mean_layers"]) if eligible else "all-short"
    threshold = policies[chosen]
    prompts = torch.as_tensor(data["dev"][heldout[:args.test_prompts], :128].astype(np.int64), device="cuda")
    timing = measure(models, prompts, {"static18": None, "dynamic-online": threshold, "dynamic-full": None},
                     args.new_tokens, 719)
    audit = {name: value[n_cal:] for name, value in stats.items()}
    counts = np.random.default_rng(739).integers(len(audit_rows), size=(2048, len(audit_rows)))
    quality = score_policy(audit["original"] > threshold, audit, info["context"], counts)
    write_json(args.out / "paired-evaluation.json", dict(
        **info, target_mean_layers=args.mean_layers, selected=chosen, threshold=threshold, calibration=calibration,
        calibration_thresholds=policies, calibration_met_both_limits=bool(eligible), timing=timing, routed_ce=quality,
        full_path_ce={name: float(audit[name].mean()) for name in ("deep", "short", "static18", "teacher")},
    ))
    run_qa(models, args, threshold)


if __name__ == "__main__":
    main()

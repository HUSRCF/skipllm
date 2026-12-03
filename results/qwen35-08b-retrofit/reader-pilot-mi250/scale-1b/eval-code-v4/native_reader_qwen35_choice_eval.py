"""Score the Qwen teacher and both ReaderLM arms on shared plain-text tasks."""

import hashlib
import json
from functools import partial

import torch
from torch.nn import functional as F

from native_reader_eval_choices import TASKS, answer_batch, choice_cases, choice_summary, encode_requests
from native_reader_qwen35_pilot import write_json


@torch.inference_mode()
def score_choices(model, records, threshold=None, *, is_teacher=False, measure_routes=False):
    if measure_routes and (is_teacher or threshold is None):
        raise ValueError("Route counts require a student and the locked threshold")
    order = sorted(range(len(records)), key=lambda index: len(records[index][0]))
    results = [None] * len(records)
    for start in range(0, len(order), 8):
        indices = order[start:start + 8]
        batch = [records[index] for index in indices]
        tokens, targets, mask = answer_batch(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if is_teacher:
                hidden = model(input_ids=tokens, use_cache=False).last_hidden_state[mask]
                weight = model.embed_tokens.weight
            else:
                deep, short, scores = model(tokens, dual=threshold is not None)
                hidden = deep[mask]
                if threshold is not None:
                    routes = scores > threshold
                    hidden = torch.where(routes[mask].unsqueeze(-1), hidden, short[mask])
                weight = model.reader.embed.weight
            nll, exact = [], []
            for features, labels in zip(hidden.split(256), targets[mask].split(256), strict=True):
                logits = F.linear(features, weight).float()
                nll.append(F.cross_entropy(logits, labels, reduction="none"))
                exact.append(logits.argmax(-1) == labels)
        losses, hits = torch.cat(nll).cpu(), torch.cat(exact).cpu()
        if measure_routes:
            context = mask.cumsum(dim=1) == 0
            route_counts = torch.stack(((routes & mask).sum(1), (routes & context).sum(1)), dim=1).tolist()
        offset = 0
        for row, (index, (ids, prefix)) in enumerate(zip(indices, batch, strict=True)):
            count = len(ids) - 1 - prefix
            span = slice(offset, offset + count)
            case = dict(nll=float(losses[span].sum()), exact=bool(hits[span].all()))
            if measure_routes:
                answer_deep, context_deep = route_counts[row]
                case.update(answer_count=count, answer_deep=answer_deep, context_count=prefix,
                            context_deep=context_deep)
            results[index] = case
            offset += count
    return results


def run_choice_tasks(models, teacher, tokenizer, directory, threshold, out):
    manifest = json.loads((directory / "manifest.json").read_text())
    encode = partial(tokenizer.encode, add_special_tokens=False)
    for task in TASKS:
        path = directory / f"{task}.parquet"
        source = manifest[task]
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"Registered benchmark changed for {task}")
        records, truth, characters, bytes_utf8 = encode_requests(task, path, encode, tokenizer.eos_token_id, 1024)
        cases = {}
        for name, model, cut, is_teacher in (
            ("static18", models["static18"], None, False),
            ("dynamic-full", models["dynamic"], None, False),
            ("dynamic-online", models["dynamic"], threshold, False),
            ("teacher", teacher, None, True),
        ):
            measure_routes = task == "lambada" and name == "dynamic-online"
            predictions = score_choices(model, records, cut, is_teacher=is_teacher, measure_routes=measure_routes)
            cases[name] = choice_cases(task, truth, characters, bytes_utf8, predictions)
            print(task, name, choice_summary({name: cases[name]})[name], flush=True)
        summary = choice_summary(cases)
        if task == "lambada":
            rows = cases["dynamic-online"]
            counts = {}
            for region in ("answer", "context"):
                tokens = sum(row[f"{region}_count"] for row in rows)
                deep_tokens = sum(row[f"{region}_deep"] for row in rows)
                counts[region] = dict(tokens=tokens, deep_tokens=deep_tokens,
                                      deep_rate=deep_tokens / tokens if tokens else None)
            summary["dynamic-online"]["routes_by_region"] = counts
            print(task, "dynamic-online routing", counts, flush=True)
        write_json(out / f"{task}.json", dict(count=len(truth), max_context_tokens=1024, source=source,
                    threshold=threshold, summary=summary, paired_cases=cases))

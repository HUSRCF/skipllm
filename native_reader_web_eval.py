"""Lock one natural-text route threshold on dev before paired held-out evaluation."""

import argparse
import fcntl
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from native_reader_eval_choices import TASKS, answer_batch, choice_cases, choice_summary, encode_requests
from native_reader_gpu_availability import (
    TIMING_GPU_BUSY, TIMING_GPU_ENV, TimingGPUOccupied, check_timing_gpu, run_on_idle_4090,
)
from native_reader_web_latency import MeasuredRouter, generation, load_model
from native_reader_web_pair import qwen_ready, read
from native_reader_web_train import PackedRows, WebReader, make_router, shape_for, write_json


FUNCTION_WORDS = frozenset(("a an the to of in on at for by with from as and or but if so that this it is "
                           "was were be can could would will should may might not he she they we you i "
                           "his her its their our your my me them him us ").split())


def load_losses(checkpoint, data, depth):
    model = WebReader(shape_for(depth, data.vocab, data.meta["context"]), depth == 36)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)["model"]
    model.load_state_dict(state)
    return model.to(device="cuda", dtype=torch.bfloat16).eval()


def eval_rows(data, split):
    count = data.meta["target_rows"][split]
    return np.memmap(data.directory / f"{split}-000000.u16", mode="r", dtype="<u2", shape=(count, data.width))


@torch.no_grad()
def panel(model, rows, head=None, save_features=False):
    values = {}
    for start in range(0, len(rows), 4):
        tokens = torch.from_numpy(rows[start:start + 4].astype(np.int64)).cuda()
        targets = tokens[:, 1:].contiguous().flatten()
        deep, short, writer = model.hidden_paths(tokens[:, :-1].contiguous(), model.router is not None)
        outputs = {"deep": model.path_losses(deep, targets), "labels": targets}
        if short is not None:
            outputs["short"] = model.path_losses(short, targets)
            outputs["score"] = (model.router if head is None else head)(writer).flatten().float()
        if save_features:
            outputs["writer"] = writer.flatten(0, 1)
        for name, value in outputs.items():
            values.setdefault(name, []).append(value.cpu())
    return {name: torch.cat(tensors) for name, tensors in values.items()}


@torch.enable_grad()
def refit(features, gain, rate):
    head = make_router(features.shape[-1]).cuda()
    features = features.cuda()
    selected = torch.zeros_like(gain)
    indices = gain.topk(round(rate * gain.numel()), sorted=False).indices
    selected[indices] = (gain[indices] > 0).float()
    selected = selected.cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, fused=True)
    torch.manual_seed(379)
    for _ in range(3):
        for batch in torch.randperm(len(features), device="cuda").split(2048):
            optimizer.zero_grad(set_to_none=True)
            score = head(features[batch].float()).flatten()
            F.binary_cross_entropy_with_logits(score, selected[batch]).backward()
            optimizer.step()
    return head.to(dtype=torch.bfloat16).eval()


def cutoff(scores, deep_rate):
    return float(torch.quantile(scores, 1 - deep_rate))


def routed(deep, short, scores, threshold):
    return torch.where(scores >= threshold, deep, short)


@torch.no_grad()
def calibrate(model, data, rate):
    rows = eval_rows(data, "dev")
    fit_end, choose_end = len(rows) // 2, 3 * len(rows) // 4
    fit = panel(model, rows[:fit_end], save_features=True)
    head = refit(fit.pop("writer"), (fit["short"] - fit["deep"]).clamp_min(0), rate)
    held = panel(model, rows[fit_end:], save_features=True)
    n = (choose_end - fit_end) * model.s.max_seq
    scores = {"joint": held["score"], "refit": torch.cat([head(x.cuda()).flatten().float().cpu()
                                                        for x in held.pop("writer").split(8192)])}
    metrics = {}
    for name, values in scores.items():
        threshold = cutoff(values[n:], rate)
        metrics[name] = {"select_ce": float(routed(held["deep"][:n], held["short"][:n], values[:n], threshold).mean()),
                         "select_deep_rate": float((values[:n] >= threshold).float().mean()), "initial_threshold": threshold}
    best = min(metrics, key=lambda name: metrics[name]["select_ce"])
    return (head if best == "refit" else model.router), scores[best][n:], {"chosen_head": best, "heads": metrics}


def time_models(models, prompts, thresholds, *, count=64):
    cases = [(name, model, None) for name, model in models.items() if name != "dynamic"]
    cases.extend((name, models["dynamic"], threshold) for name, threshold in thresholds.items())
    records = {name: [] for name, _, _ in cases}
    for index, ids in enumerate(prompts):
        check_timing_gpu()
        prompt = torch.from_numpy(np.asarray(ids).astype(np.int64))[None].cuda()
        offset = index % len(cases)
        for name, model, threshold in cases[offset:] + cases[:offset]:
            route = MeasuredRouter(model, threshold, None, count, index) if threshold is not None else None
            result = generation(model, prompt, count, route)
            if index:
                records[name].append(result)
    check_timing_gpu()
    timing = {name: {"median_ms": statistics.median(row["ms"] for row in rows),
                     "mean_ms": statistics.mean(row["ms"] for row in rows), "requests": rows}
              for name, rows in records.items()}
    shape = models["dynamic"].s
    skipped_layers = len(shape.short_skip())
    for name in thresholds:
        rows = records[name]
        generated_tokens = count * len(rows)
        deep_tokens = sum(row["deep_tokens"] for row in rows)
        deep_rate = deep_tokens / generated_tokens
        timing[name].update(generated_tokens=generated_tokens, deep_tokens=deep_tokens,
                            deep_rate=deep_rate, mean_layers=shape.layers - skipped_layers * (1 - deep_rate))
    return timing


def corpus_scores(models, data, head, threshold):
    rows = eval_rows(data, "test")
    sizes = torch.from_numpy(np.fromfile(data.directory / "token_bytes.u16", dtype="<u2").astype(np.int32))
    output = {}
    for name, model in models.items():
        values = panel(model, rows, head=head)
        valid = sizes[values["labels"]] > 0
        nbytes = int(sizes[values["labels"]].sum())
        scale = nbytes * math.log(2)
        if name == "dynamic":
            scores = values["score"]
            output["dynamic_deep"] = {"bpb": float(values["deep"][valid].double().sum() / scale)}
            output["dynamic_short"] = {"bpb": float(values["short"][valid].double().sum() / scale)}
            losses = routed(values["deep"], values["short"], scores, threshold)
        else:
            losses = values["deep"]
        output[name] = {"bpb": float(losses[valid].double().sum() / scale), "bytes": nbytes,
                        "scored_tokens": int(valid.sum())}
        if name == "dynamic":
            gain = values["short"][valid] - values["deep"][valid]
            correlation = float(spearmanr(scores[valid].numpy(), gain.numpy()).statistic)
            output[name].update(deep_rate=float((scores >= threshold).float().mean()),
                                signed_ce_gain_spearman=correlation if math.isfinite(correlation) else None)
    return output


def requests(task, dataset, tokenizer, context):
    return encode_requests(task, dataset, tokenizer.encode_ordinary, tokenizer.eot_token, context)[:3]


@torch.inference_mode()
def score_requests(model, records, head=None, threshold=None, function_words=None):
    model_outputs = []
    for start in range(0, len(records), 16):
        batch = records[start:start + 16]
        ids, observed, answer = answer_batch(batch)
        width = ids.size(1)
        deep, short, writer = model.hidden_paths(ids, head is not None)
        hidden = deep[answer]
        target_deep = context_deep = context_count = None
        function_count = function_deep = None
        if head is not None:
            routes = head(writer).squeeze(-1) >= threshold
            hidden = torch.where(routes[answer].unsqueeze(-1), hidden, short[answer])
            target_deep = routes[answer].cpu()
            context = torch.arange(width, device="cuda")[None] < torch.tensor([p for _, p in batch], device="cuda")[:, None]
            context_deep = (routes & context).sum(-1).tolist()
            context_count = context.sum(-1).tolist()
            if function_words is not None:
                function = function_words[observed] & context
                function_count = function.sum(-1).tolist()
                function_deep = (routes & function).sum(-1).tolist()
        logits = F.linear(model.final(hidden), model.embed.weight).float()
        labels = observed[answer]
        losses = F.cross_entropy(logits, labels, reduction="none").cpu()
        exact = (logits.argmax(-1) == labels).cpu()
        offset = 0
        for i, (tokens, prefix) in enumerate(batch):
            length = len(tokens) - 1 - prefix
            sl = slice(offset, offset + length)
            result = {"nll": float(losses[sl].sum()), "exact": bool(exact[sl].all())}
            if target_deep is not None:
                result.update(answer_count=length, answer_deep=int(target_deep[sl].sum()),
                              context_count=context_count[i], context_deep=context_deep[i])
            if function_deep is not None:
                result.update(function_count=function_count[i], function_deep=function_deep[i])
            model_outputs.append(result)
            offset += length
    return model_outputs


def task_results(models, data, directory, head, threshold, *, limit=0):
    import tiktoken

    os.environ["TIKTOKEN_CACHE_DIR"] = str(data.directory / "tokenizer")
    tokenizer = tiktoken.get_encoding("gpt2")
    word_mask = torch.tensor([tokenizer.decode_single_token_bytes(i).decode("utf-8", errors="ignore").strip().lower()
                              in FUNCTION_WORDS for i in range(tokenizer.n_vocab)], device="cuda")
    for task in TASKS:
        records, truth, characters, bytes_utf8 = encode_requests(task, directory / f"{task}.parquet",
            tokenizer.encode_ordinary, tokenizer.eot_token, data.meta["context"], limit=limit)
        cases = {}
        for name, model in models.items():
            rows = score_requests(model, records, head if name == "dynamic" else None, threshold,
                                  word_mask if task == "lambada" else None)
            cases[name] = choice_cases(task, truth, characters, bytes_utf8, rows)
        summary = choice_summary(cases)
        if task == "lambada":
            online = cases["dynamic"]
            summary["dynamic"].update({f"{key}_deep_rate": sum(row[f"{key}_deep"] for row in online) /
                                       max(1, sum(row[f"{key}_count"] for row in online))
                                       for key in ("answer", "context", "function")})
        yield task, {"count": len(truth), "threshold": threshold, "summary": summary, "paired_cases": cases}


def wait_for_pair(root):
    deadline = time.monotonic() + 30 * 3600
    while time.monotonic() < deadline:
        if list(root.glob("*.failed.json")):
            raise RuntimeError("A native training arm failed")
        fork = read(root / "static-iso-wall-plan.json")
        complete = (root / "dynamic/done.json").exists() and (root / "static-iso-data/done.json").exists()
        if complete and fork is not None and ("skip" in fork or (root / "static-iso-wall/done.json").exists()):
            return
        time.sleep(30)
    raise TimeoutError("The training pair did not finish")


def evaluate(args, root, plan):
    data = PackedRows(Path(plan["data"]))
    output = root / "evaluation"
    output.mkdir(exist_ok=True)
    checkpoints = {"dynamic": root / "dynamic/resume.pt", "static26_iso_data": root / "static-iso-data/resume.pt"}
    if (root / "static-iso-wall/done.json").exists():
        checkpoints["static26_iso_wall"] = root / "static-iso-wall/resume.pt"
    models = {name: load_losses(path, data, 36 if name == "dynamic" else 26) for name, path in checkpoints.items()}
    head, scores, calibration = calibrate(models["dynamic"], data, plan["deep_rate"])
    engines = {name: load_model(36 if name == "dynamic" else 26, data.vocab, 576, path)
               for name, path in checkpoints.items()}
    engines["dynamic"].router = head
    dev_rates = [plan["deep_rate"] * scale for scale in (0.6, 0.8, 1.0, 1.2, 1.4)]
    thresholds = {f"rate-{rate:.5f}": cutoff(scores, rate) for rate in dev_rates}
    rng = np.random.default_rng(379)
    dev = eval_rows(data, "dev")[rng.permutation(data.meta["target_rows"]["dev"])[-9:], :512]
    timings = time_models({name: engines[name] for name in ("static26_iso_data", "dynamic")}, dev, thresholds)
    baseline = timings["static26_iso_data"]["median_ms"]
    acceptable = [key for key in thresholds if timings[key]["median_ms"] <= baseline]
    selected = (min(acceptable, key=lambda key: baseline - timings[key]["median_ms"]) if acceptable else
                min(thresholds, key=lambda key: timings[key]["median_ms"]))
    threshold = thresholds[selected]
    locked = {**calibration, "threshold": threshold, "dev_timing": timings, "target_covered": bool(acceptable),
              "gpu_uuid": os.environ.get(TIMING_GPU_ENV),
              "checkpoints": {name: str(path) for name, path in checkpoints.items()}}
    write_json(output / "locked-dev.json", locked)
    torch.save(head.state_dict(), output / "locked-router.pt")
    print(f"Locked {calibration['chosen_head']} at {threshold:g} before held-out scoring", flush=True)
    held = eval_rows(data, "test")[rng.permutation(data.meta["target_rows"]["test"])[:17], :512]
    write_json(output / "timing-4090-heldout.json", time_models(engines, held, {"dynamic": threshold}))
    del engines
    write_json(output / "fineweb-heldout.json", corpus_scores(models, data, head, threshold))
    for task, result in task_results(models, data, args.benchmarks, head, threshold, limit=args.task_limit):
        write_json(output / f"{task}.json", result)
        print(task, result["summary"], flush=True)
    write_json(output / "done.json", {"checkpoint_paths": locked["checkpoints"], "threshold": threshold})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--fallback-gpus", type=int, nargs="*", default=(4, 5, 6, 7))
    parser.add_argument("--task-limit", type=int, default=0)
    args = parser.parse_args()
    plan = read(args.plan)
    root = args.plan.parent
    if os.environ.get(TIMING_GPU_ENV):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            evaluate(args, root, plan)
        return
    with (root / "evaluation.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        wait_for_pair(root)
        run_on_idle_4090([sys.executable, "-u", *sys.argv], (args.gpu, *args.fallback_gpus), os.environ,
                         queue_seconds=7200, run_seconds=5400, ready=lambda: not qwen_ready(plan))


if __name__ == "__main__":
    try:
        main()
    except TimingGPUOccupied as error:
        print(error, flush=True)
        raise SystemExit(TIMING_GPU_BUSY) from error

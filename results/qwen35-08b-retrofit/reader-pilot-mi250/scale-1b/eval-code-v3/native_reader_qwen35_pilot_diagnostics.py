"""Full-vocabulary teacher gain, frozen probes, and cached batch-one pilot timing."""

import argparse
import hashlib
import json
import math
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import Batches, Student, average_ranks, configure_delta_kernel, write_json


def load_inputs(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).model.language_model.eval().requires_grad_(False)
    kernel = configure_delta_kernel(source, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"The original FLA kernel was unavailable: {kernel}")
    manifest_bytes = (args.data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    checks = (hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
              hashlib.sha256(manifest_bytes).hexdigest())
    models, budgets = {}, {}
    for arm in ("dynamic", "static18"):
        state = torch.load(args.weights / f"{arm}.pt", map_location="cpu", weights_only=True, mmap=True)
        design = state["design"]
        if design["arm"] != arm or (design["config_sha256"], design["data_manifest_sha256"]) != checks:
            raise ValueError(f"Data, teacher config, or arm differs for {arm}")
        model = Student(source, arm)
        model.load_state_dict(state["model"])
        models[arm] = model.eval().requires_grad_(False).to(device="cuda", dtype=torch.float32)
        budgets[arm] = state["step"] * design["context"] * design["batch"] * design["accumulate"] * design["world"]
    if budgets["dynamic"] != budgets["static18"]:
        raise ValueError("The weights have different training token counts")
    data = {name: Batches(args.data, manifest["row_length"], manifest["splits"][name]).rows
            for name in ("train", "dev")}
    return source, models, data, dict(training_tokens=budgets["dynamic"], context=manifest["context"],
                                      kernel=kernel, torch=str(torch.__version__),
                                      device=torch.cuda.get_device_name(0), data_manifest_sha256=checks[1])


def development_rows(count):
    pilot_panel = np.linspace(0, count - 1, 16, dtype=np.int64)
    order = np.random.default_rng(2318).permutation(np.setdiff1d(np.arange(count), pilot_panel))
    return order[:128], order[128:]


def token_losses(logits, labels, distribution=None):
    z = logits.logsumexp(-1)
    hard = z - logits.gather(1, labels[:, None]).squeeze(1)
    expected = z - (logits * distribution).sum(-1) if distribution is not None else None
    return hard, expected


@torch.inference_mode()
def collect(source, model, rows, indices, args, fixed=None, *, layers=(), short16=False):
    captured = {}
    with ExitStack() as hooks:
        for layer in sorted(set(layers) | ({13} if short16 else set())):
            if layer == 12:
                continue
            block = model.reader.writer[layer - 1] if layer < 12 else model.reader.middle[layer - 13]

            def capture(_block, _inputs, output, layer=layer):
                captured[layer] = output

            handle = block.register_forward_hook(capture)
            hooks.callback(handle.remove)
        return collect_features(source, model, rows, indices, args, fixed, layers, captured, short16)


def collect_features(source, model, rows, indices, args, fixed, layers, captured, short16):
    context = rows.shape[1] - 1
    width = source.config.hidden_size
    n_tokens = context * len(indices)
    features = torch.empty((n_tokens, width), dtype=torch.bfloat16)
    earlier = {layer: torch.empty_like(features) for layer in layers if layer != 12}
    names = ("deep", "short", "teacher", "teacher_to_deep", "teacher_to_short", "original")
    if short16:
        names += ("short16", "teacher_to_short16")
    if fixed is not None:
        names += ("static18",)
    values = {name: np.empty(n_tokens, dtype=np.float32) for name in names}
    for start in range(0, len(indices), args.batch):
        picked = rows[indices[start:start + args.batch]]
        batch = torch.as_tensor(picked.astype(np.int64), device="cuda")
        inputs = batch[:, :-1]
        labels = batch[:, 1:].reshape(-1)
        base = start * context
        section = slice(base, base + labels.numel())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = model.reader.write(inputs)
            writer = state[0].flatten(0, 1)
            deep = model.reader.read(*state).flatten(0, 1)
            short = model.reader.read(*state, short=True).flatten(0, 1)
            target = source(inputs, use_cache=False).last_hidden_state.flatten(0, 1)
            static = fixed(inputs, dual=False)[0].flatten(0, 1) if fixed is not None else None
            values["original"][section] = model.route(writer).flatten().float().cpu().numpy()
            features[section].copy_(writer.to(device="cpu", dtype=torch.bfloat16))
            for layer, storage in earlier.items():
                storage[section].copy_(captured[layer].flatten(0, 1).to(device="cpu", dtype=torch.bfloat16))
            paths = [("deep", deep), ("short", short)]
            if short16:
                extended = model.reader.read(captured[13], *state[1:], short=True).flatten(0, 1)
                paths.append(("short16", extended))
            for offset in range(0, labels.numel(), args.chunk):
                chunk = slice(offset, offset + args.chunk)
                dst = slice(base + chunk.start, base + min(chunk.stop, labels.numel()))
                gold = labels[chunk]
                probabilities = F.linear(target[chunk], source.embed_tokens.weight).float()
                nll, _ = token_losses(probabilities, gold)
                values["teacher"][dst] = nll.cpu().numpy()
                probabilities.sub_(probabilities.logsumexp(-1, keepdim=True)).exp_()
                for path, hidden in paths:
                    logits = model.reader.logits(hidden[chunk]).float()
                    hard, expected = token_losses(logits, gold, probabilities)
                    values[path][dst] = hard.cpu().numpy()
                    values[f"teacher_to_{path}"][dst] = expected.cpu().numpy()
                if static is not None:
                    hard, _ = token_losses(fixed.reader.logits(static[chunk]).float(), gold)
                    values["static18"][dst] = hard.cpu().numpy()
        if start % 128 == 0:
            print(f"collected {start + len(picked)}/{len(indices)} rows", flush=True)
    if layers:
        return {12: features, **earlier}, values
    return features, values


def fit_probe(features, target, epochs, lr, initial):
    torch.manual_seed(3417)
    width = features.shape[1]
    probe = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)).cuda()
    if initial is not None:
        probe.load_state_dict(initial)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, betas=(.9, .95), fused=True)
    target = torch.as_tensor(target, device="cuda")
    for _ in range(epochs):
        order = torch.randperm(len(features), device="cuda")
        for part in order.split(2048):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = probe(features[part]).flatten().float()
                loss = F.smooth_l1_loss(score, target[part])
            loss.backward()
            opt.step()
    return probe.eval()


@torch.inference_mode()
def predict(probe, features):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return torch.cat([probe(x).flatten().float().cpu() for x in features.split(4096)]).numpy()


def top(scores, count):
    picked = np.zeros(len(scores), dtype=bool)
    if count:
        picked[np.argsort(-scores, kind="stable")[:count]] = True
    return picked


def signed_gain(values, prefix=""):
    return values[prefix + "short"] - values[prefix + "deep"]


def score_policy(mask, audit, context, bootstrap):
    hard = np.where(mask, audit["deep"], audit["short"])
    expected = np.where(mask, audit["teacher_to_deep"], audit["teacher_to_short"])
    diff = (hard - audit["static18"]).reshape(-1, context).mean(-1)
    return dict(deep_rate=float(mask.mean()), mean_layers=15 + 9 * mask.mean(), hard_ce=float(hard.mean()),
                teacher_expected_ce=float(expected.mean()), delta_vs_static18=float(diff.mean()),
                delta_vs_static18_ci95=np.quantile(diff[bootstrap].mean(-1), [.025, .975]).tolist())


def audit(args):
    source, models, data, info = load_inputs(args)
    source.cuda()
    train_ids = np.random.default_rng(5028).choice(len(data["train"]), args.train_rows, replace=False)
    cal_ids, eval_ids = development_rows(len(data["dev"]))
    dynamic = models["dynamic"]
    train_x, train = collect(source, dynamic, data["train"], train_ids, args)
    dev_x, dev = collect(source, dynamic, data["dev"], np.concatenate([cal_ids, eval_ids]), args, models["static18"])
    train_x = train_x.cuda()
    dev_x = dev_x.cuda()
    train_hard = signed_gain(train)
    train_expected = signed_gain(train, "teacher_to_")
    targets = dict(hard_positive=np.maximum(train_hard, 0), hard_signed=train_hard,
                   teacher_positive=np.maximum(train_expected, 0), teacher_signed=train_expected)
    heads = args.weights / "probes"
    heads.mkdir(exist_ok=True)
    scores = {"original": dev["original"]}
    initial = dynamic.route.state_dict() if args.warm_start else None
    for name, target in targets.items():
        if args.warm_start:
            name = f"warm_{name}"
        probe = fit_probe(train_x, target, args.epochs, args.probe_lr, initial)
        scores[name] = predict(probe, dev_x)
        torch.save({k: v.cpu() for k, v in probe.state_dict().items()}, heads / f"{name}.pt")
        print(f"fit {name}", flush=True)

    context = info["context"]
    n_cal = len(cal_ids) * context
    result = {name: value[n_cal:] for name, value in dev.items()}
    hard_gain = signed_gain(result)
    expected_gain = signed_gain(result, "teacher_to_")
    bootstrap = np.random.default_rng(739).integers(len(eval_ids), size=(2048, len(eval_ids)))
    scoring = {}
    for name, prediction in scores.items():
        selected = prediction[n_cal:]
        if not np.all(np.isfinite(prediction)) or not np.std(prediction):
            raise ValueError(f"Invalid probe scores for {name}")
        points = []
        for rate in (.15, .20, .25, .30, 1 / 3, .38, .50):
            threshold = float(np.quantile(prediction[:n_cal], 1 - rate, method="higher"))
            mask = selected > threshold
            exact = top(selected, math.floor(len(selected) * rate))
            points.append(dict(target_deep_rate=rate, threshold=threshold,
                               locked=score_policy(mask, result, context, bootstrap),
                               exact_rank_budget=score_policy(exact, result, context, bootstrap)))
        scoring[name] = dict(
            hard_positive_spearman=float(np.corrcoef(average_ranks(selected), average_ranks(np.maximum(hard_gain, 0)))[0, 1]),
            teacher_signed_spearman=float(np.corrcoef(average_ranks(selected), average_ranks(expected_gain))[0, 1]),
            points=points,
        )
    ref = scoring["original"]["points"][4]["locked"]
    count = round(ref["deep_rate"] * len(expected_gain))
    r = ref["deep_rate"]
    oracle = score_policy(top(expected_gain, count), result, context, bootstrap)
    hindsight = score_policy(top(hard_gain, count), result, context, bootstrap)
    random = dict(deep_rate=r, hard_ce=float(result["short"].mean() - r * hard_gain.mean()),
                  teacher_expected_ce=float(result["teacher_to_short"].mean() - r * expected_gain.mean()))
    write_json(args.out / "teacher-audit.json", dict(
        **info, fit_tokens=len(train_ids) * context, fit_epochs=args.epochs, fit_lr=args.probe_lr,
        fit_initialization="original probe" if args.warm_start else "random", calibration_tokens=n_cal,
        audit_tokens=len(eval_ids) * context, vocabulary_size=source.config.vocab_size,
        full_path_ce={key: float(value.mean()) for key, value in result.items() if key != "original"},
        probe=scoring, equal_observed_deep_rate=dict(original=ref, random=random, teacher_oracle=oracle, hindsight=hindsight),
        method="Teacher oracle uses full-vocabulary teacher expected CE gain, sorted with no realized labels",
    ))


@torch.inference_mode()
def generate(model, prompt, threshold, new_tokens, *, no_probe_short=False):
    cache = model.reader.make_cache()
    token = prompt[:, -1:]
    offset = prompt.shape[1] - 1
    deep_count = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.reader.write(prompt[:, :-1], cache=cache)
        torch.cuda.synchronize()
        prefill = time.perf_counter() - start
        for index in range(new_tokens):
            if no_probe_short:
                state = model.reader.write(token, cache=cache, start=offset + index)
                logits, short = model.reader.logits(model.reader.read(*state, short=True)[:, -1:]), True
            else:
                logits, short = model.decode(token, cache, offset + index, threshold)
            token = logits[:, -1].argmax(-1, keepdim=True)
            deep_count += int(not short)
        torch.cuda.synchronize()
        total = time.perf_counter() - start
    return dict(prefill_ms=1000 * prefill, decode_ms=1000 * (total - prefill), total_ms=1000 * total,
                deep_tokens=deep_count)


def timing(args):
    _, models, data, info = load_inputs(args)
    dynamic = models["dynamic"]
    fixed = models["static18"]
    report = json.loads(args.audit.read_text())
    if report["training_tokens"] != info["training_tokens"] or report["data_manifest_sha256"] != info["data_manifest_sha256"]:
        raise ValueError("Calibration and timing inputs differ")
    _, eval_ids = development_rows(len(data["dev"]))
    ids = eval_ids[args.prompt_offset:args.prompt_offset + args.prompts]
    inputs = torch.as_tensor(data["dev"][ids, :args.prompt_length].astype(np.int64), device="cuda")
    original = dynamic.route
    heads = {"original": original}
    options = {"static18": (fixed, None, None, False)}
    if not args.threshold:
        options.update({"always-short": (dynamic, "original", math.inf, False),
                        "always-deep": (dynamic, "original", -math.inf, False),
                        "short-no-probe": (dynamic, "original", None, True)})
    for name in args.probe:
        if name != "original":
            width = original[0].in_features
            head = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)).cuda().eval()
            head.load_state_dict(torch.load(args.weights / "probes" / f"{name}.pt", weights_only=True))
            heads[name] = head
        if not args.threshold:
            for point in report["probe"][name]["points"]:
                rate = point["target_deep_rate"]
                options[f"{name}:{rate:.3f}"] = (dynamic, name, point["threshold"], False)
    for candidate in args.threshold or ():
        name, value = candidate.split("=", 1)
        if name not in heads:
            raise ValueError(f"Unknown probe in {candidate}")
        options[candidate] = (dynamic, name, float(value), False)

    def run_trial(name, prompt, length):
        model, head, threshold, no_probe_short = options[name]
        if head is not None:
            dynamic.route = heads[head]
        return generate(model, prompt, threshold, length, no_probe_short=no_probe_short)

    for name in options:
        run_trial(name, inputs[:1], min(12, args.new_tokens))
    trials = {name: [] for name in options}
    generator = np.random.default_rng(689)
    for index, row in enumerate(inputs):
        for name in generator.permutation(list(options)):
            trials[name].append(run_trial(name, row[None], args.new_tokens))
        print(f"timed prompt {index + 1}/{len(inputs)}", flush=True)
    results = {}
    for name, samples in trials.items():
        rate = sum(s["deep_tokens"] for s in samples) / (len(samples) * args.new_tokens)
        mean_ms = statistics.mean(s["total_ms"] for s in samples)
        paired = [fixed_run["total_ms"] - sample["total_ms"] for fixed_run, sample in zip(trials["static18"], samples)]
        results[name] = dict(
            mean_layers=18 if name == "static18" else 15 + 9 * rate,
            deep_rate=None if name == "static18" else rate, total_ms=mean_ms,
            prefill_ms=statistics.mean(s["prefill_ms"] for s in samples),
            decode_ms=statistics.mean(s["decode_ms"] for s in samples),
            speed_ratio_vs_static18=statistics.mean(s["total_ms"] for s in trials["static18"]) / mean_ms,
            static_minus_dynamic_ms=statistics.mean(paired), samples=samples,
        )
    write_json(args.out / "batch1-timing.json", dict(
        **info, prompts=ids.tolist(), prompt_tokens=args.prompt_length, new_tokens=args.new_tokens, results=results,
        method="Interleaved eager greedy rollout, shared Writer prefill, live router, identical decode lengths",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    commands = parser.add_subparsers(dest="task", required=True)
    a = commands.add_parser("audit")
    a.add_argument("--batch", type=int, default=2)
    a.add_argument("--chunk", type=int, default=128)
    a.add_argument("--epochs", type=int, default=4)
    a.add_argument("--train-rows", type=int, default=1024)
    a.add_argument("--probe-lr", type=float, default=3e-4)
    a.add_argument("--warm-start", action="store_true")
    t = commands.add_parser("timing")
    t.add_argument("--audit", type=Path, required=True)
    t.add_argument("--probe", nargs="+", default=["original", "teacher_signed"])
    t.add_argument("--threshold", nargs="+", help="Optional explicit NAME=VALUE thresholds for a timing confirmation")
    t.add_argument("--prompt-length", type=int, default=128)
    t.add_argument("--new-tokens", type=int, default=48)
    t.add_argument("--prompts", type=int, default=12)
    t.add_argument("--prompt-offset", type=int, default=0)
    args = parser.parse_args()
    (audit if args.task == "audit" else timing)(args)


if __name__ == "__main__":
    main()

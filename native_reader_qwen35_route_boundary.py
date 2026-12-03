"""Compare frozen Writer/Reader probes at the measured routing budget."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from native_reader_qwen35_pilot_diagnostics import (
    average_ranks, collect, development_rows, load_inputs, predict, score_policy, signed_gain, top, write_json,
)


def fit(features, gain, rate, epochs, *, boundary, initial=None):
    torch.manual_seed(3417)
    width = features.shape[1]
    probe = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)).cuda()
    if initial is not None:
        probe.load_state_dict(initial)
    learning_rate = 3e-5 if initial is not None else 3e-4
    opt = torch.optim.AdamW(probe.parameters(), lr=learning_rate, betas=(.9, .95), fused=True)
    target = torch.as_tensor(gain, device="cuda")
    tau = float(np.quantile(gain, 1 - rate))
    if boundary:
        weight = (target - tau).abs()
        weight /= weight.mean()
        target = (target > tau).float()
    for _ in range(epochs):
        permutation = torch.randperm(len(features), device="cuda")
        for batch in permutation.split(2048):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = probe(features[batch]).flatten().float()
                if boundary:
                    ce = F.binary_cross_entropy_with_logits(prediction, target[batch], reduction="none")
                    loss = (ce * weight[batch]).mean()
                else:
                    loss = F.smooth_l1_loss(prediction, target[batch])
            loss.backward()
            opt.step()
    return probe.eval(), tau


def ranking(scores, expected, tau):
    order, truth = average_ranks(scores), average_ranks(expected)
    positives = expected > tau
    count = int(positives.sum())
    return dict(spearman=float(np.corrcoef(order, truth)[0, 1]),
                auc=float((order[positives].mean() - .5 * count) / (len(scores) - count)))


def at_budget(mask, data, context, bootstrap, floor):
    report = score_policy(mask, data, context, bootstrap)
    report["mean_layers"] = floor + (24 - floor) * report["deep_rate"]
    return report


def panel_comparison(dev, ids, context, n_original, n_cal):
    depths = (dev["static18"] - dev["deep"]).reshape(-1, context).mean(-1)
    old = depths[:n_original]
    heldout = depths[n_cal:]
    midpoint = len(ids) // 2
    corpus = ids >= midpoint
    old_mask, audit_mask = corpus[:n_original], corpus[n_cal:]
    count = [int((old_mask == source).sum()) for source in (False, True)]
    samples = [heldout[audit_mask == source] for source in (False, True)]
    rng = np.random.default_rng(2318)
    resampled = np.concatenate([rng.choice(values, size=(8192, n), replace=True)
                               for values, n in zip(samples, count)], axis=1).mean(-1)
    return dict(context=context, original_rows=len(old), audit_rows=len(heldout), original_gap=float(old.mean()),
                audit_gap=float(heldout.mean()), original_corpus_rows=count,
                audit_corpus_rows=[len(values) for values in samples],
                audit_gap_by_corpus=[float(values.mean()) for values in samples],
                audit_gap_with_original_mix=float(np.average([v.mean() for v in samples], weights=count)),
                audit_16row_stratified_gap_interval=np.quantile(resampled, [.025, .975]).tolist(),
                probability_of_gap_no_larger_than_original=float((resampled <= old.mean()).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--mean-layers", type=float, default=17.77)
    args = parser.parse_args()
    if not 16 < args.mean_layers < 24:
        parser.error("Mean depth must permit both short paths")

    source, models, data, info = load_inputs(args)
    source.cuda()
    layers = (10, 11, 12, 13, 14)
    dynamic = models["dynamic"]
    train_ids = np.random.default_rng(5028).choice(len(data["train"]), args.train_rows, replace=False)
    cal_ids, eval_ids = development_rows(len(data["dev"]))
    original_ids = np.linspace(0, len(data["dev"]) - 1, 16, dtype=np.int64)
    dev_ids = np.concatenate((original_ids, cal_ids, eval_ids))
    train_x, train = collect(source, dynamic, data["train"], train_ids, args, layers=layers, short16=True)
    dev_x, dev = collect(source, dynamic, data["dev"], dev_ids, args, models["static18"], layers=layers, short16=True)
    context = info["context"]
    calibration = slice(context * len(original_ids), context * (len(original_ids) + len(cal_ids)))
    audit = {k: v[calibration.stop:] for k, v in dev.items()}
    bootstrap = np.random.default_rng(739).integers(len(eval_ids), size=(2048, len(eval_ids)))
    rate = (args.mean_layers - 15) / 9
    rate16 = (args.mean_layers - 16) / 8
    expected_train = signed_gain(train, "teacher_to_")
    expected_audit = signed_gain(audit, "teacher_to_")
    audit16 = dict(audit, short=audit["short16"], teacher_to_short=audit["teacher_to_short16"])
    oracle = {}
    for floor, portion, subset in ((15, rate, audit), (16, rate16, audit16)):
        count = math.floor(portion * len(expected_audit))
        mask = top(signed_gain(subset, "teacher_to_"), count)
        oracle[str(floor)] = dict(full_short_ce=float(subset["short"].mean()),
                                 teacher_oracle=at_budget(mask, subset, context, bootstrap, floor))

    def evaluate(score, subset, portion, floor):
        selected = score[calibration.stop:]
        threshold = float(np.quantile(score[calibration], 1 - portion, method="higher"))
        mask = top(selected, math.floor(len(selected) * portion))
        return dict(locked_threshold=threshold, locked=at_budget(selected > threshold, subset, context, bootstrap, floor),
                    exact=at_budget(mask, subset, context, bootstrap, floor))

    probes = {"original": evaluate(dev["original"], audit, rate, 15)}
    for layer in layers:
        fit_x = train_x[layer].cuda()
        eval_x = dev_x[layer].cuda()
        recipes = [("weighted_bce", True, None, expected_train, rate, audit, 15)]
        if layer == 12:
            recipes.extend((
                ("smooth_l1", False, None, expected_train, rate, audit, 15),
                ("original_init_bce", True, dynamic.route.state_dict(), expected_train, rate, audit, 15),
            ))
        if layer == 13:
            recipes.append(("weighted_bce_short16", True, None, train["teacher_to_short16"] - train["teacher_to_deep"],
                            rate16, audit16, 16))
        for name, boundary, initial, gain, portion, subset, floor in recipes:
            probe, tau = fit(fit_x, gain, portion, args.epochs, boundary=boundary, initial=initial)
            score = predict(probe, eval_x)
            results = evaluate(score, subset, portion, floor)
            results.update(tau=tau, train=ranking(predict(probe, fit_x), gain, tau),
                           audit=ranking(score[calibration.stop:], signed_gain(subset, "teacher_to_"), tau))
            probes[f"L{layer}-{name}"] = results
            print(f"L{layer} {name} exact CE {results['exact']['hard_ce']:.5f}", flush=True)
        del fit_x, eval_x

    write_json(args.out / "route-boundary.json", dict(
        **info, target_mean_layers=args.mean_layers, layers=layers, train_tokens=len(train_ids) * context,
        calibration_tokens=len(cal_ids) * context, audit_tokens=len(eval_ids) * context,
        static_ce=float(audit["static18"].mean()), full_deep_ce=float(audit["deep"].mean()), frozen_oracles=oracle,
        validation_panels=panel_comparison(dev, dev_ids, context, len(original_ids), len(original_ids) + len(cal_ids)),
        probes=probes, method="Probes for L10–14 share the 15L target except the named L13 16L counterfactual",
    ))


if __name__ == "__main__":
    main()

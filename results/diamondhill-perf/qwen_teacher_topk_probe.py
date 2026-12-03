"""Measure the exact teacher projection targets and compiled normalization on real tokens."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import Qwen3_5ForConditionalGeneration

import native_reader_qwen35_pilot as pilot
from gemm_probe import time_operator


def finish(logits, indices, gold):
    logits = logits.float()
    targets, norm = pilot.grouped_log_probs(logits, indices)
    ce = norm - logits.gather(1, gold.unsqueeze(1)).squeeze(1)
    mass = (-targets[:, -1].expm1()).mean()
    return targets, ce, mass


def log_normalizer(logits):
    return logits.float().logsumexp(-1)


def guarded_finish(logits, indices, gold, normalizer):
    norm = normalizer(logits)
    values = logits.gather(1, indices).float()
    # Subtraction from one amplifies rounding error when the top-k mass is close to one.
    sensitive = (values - norm[:, None]).exp().sum(1).gt(.99).nonzero(as_tuple=True)[0]
    norm[sensitive] = log_normalizer(logits.index_select(0, sensitive))
    top = values - norm[:, None]
    tail = torch.log1p(-top.exp().sum(1).clamp(max=1 - 1e-7))
    targets = torch.cat((top, tail[:, None]), dim=1)
    ce = norm - logits.gather(1, gold.unsqueeze(1)).squeeze(1).float()
    return targets, ce, (-tail.expm1()).mean()


def targets(logits, gold, bf16_topk, normalize):
    scores = logits if bf16_topk else logits.float()
    indices = scores.topk(64, sorted=False).indices
    return indices, *normalize(scores, indices, gold)


def difference(reference, candidate):
    a, b = reference[0], candidate[0]
    same_rows = (a == b).all(dim=1)
    set_match = (a.sort(dim=1).values == b.sort(dim=1).values).all(dim=1)
    # Compare individual probabilities only for identical ordered vocab indices.
    matched = same_rows
    target_difference = ((reference[1][matched] - candidate[1][matched]).abs().max()
                         if matched.any().item() else torch.tensor(0.0))
    return {"ordered_topk_exact_rows": int(same_rows.sum()), "unordered_topk_exact_rows": int(set_match.sum()),
            "max_same_order_logprob_delta": float(target_difference),
            "max_ce_delta": float((reference[2] - candidate[2]).abs().max()),
            "topk_mass_delta": float(candidate[3] - reference[3])}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guarded-normalization", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    manifest = (args.data / "manifest.json").read_bytes()
    meta = json.loads(manifest)
    batches = pilot.Batches(args.data, meta["row_length"], meta["splits"]["train"])
    teacher = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).model.language_model.eval().requires_grad_(False).to("cuda")
    kernel = pilot.configure_delta_kernel(teacher, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected native FLA, got {kernel}")
    if args.guarded_normalization:
        fused = torch.compile(log_normalizer, fullgraph=True, dynamic=False)

        def guarded(logits, indices, gold):
            return guarded_finish(logits, indices, gold, fused)

        cases = (("bf16-topk-eager", True, finish), ("bf16-topk-guarded-normalization", True, guarded))
    else:
        compiled = torch.compile(finish, fullgraph=True, dynamic=False)
        cases = (("fp32-topk-eager", False, finish), ("bf16-topk-eager", True, finish),
                 ("fp32-topk-compiled", False, compiled), ("bf16-topk-compiled", True, compiled))
    report = {"data_sha256": hashlib.sha256(manifest).hexdigest(), "rows_per_batch": 4096, "batches": []}
    for step in (0, 3, 11, 37):
        words = batches.train(step, 8, 1, 0, torch.device("cuda"))
        hidden = teacher(words[:, :-1], use_cache=False).last_hidden_state.flatten(0, 1)
        gold = words[:, 1:].flatten()
        logits = F.linear(hidden, teacher.embed_tokens.weight)
        if logits.dtype != torch.bfloat16 or logits.shape != (4096, 248320):
            raise RuntimeError(f"Unexpected teacher logits {logits.shape} {logits.dtype}")
        expected = targets(logits, gold, False, finish)
        measurements = []
        for label, bf16, normalize in cases:
            def candidate():
                return targets(logits, gold, bf16, normalize)

            measurements.append({"mode": label, **difference(expected, candidate()),
                                 "microseconds": time_operator(candidate)})
        report["batches"].append({"batch_index": step, "measurements": measurements})
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report["batches"][-1], allow_nan=False), flush=True)
    if args.guarded_normalization:
        logits = logits[:32].clone()
        gold = gold[:32]
        maximum = logits.argmax(dim=1, keepdim=True)
        logits.scatter_add_(1, maximum, logits.new_full((32, 1), 16))
        reference = targets(logits, gold, True, finish)
        report["near_saturation"] = difference(reference, targets(logits, gold, True, guarded))
    # Match the real vocabulary width, including repeated values at the kth boundary.
    positions = torch.arange(248320, device="cuda")
    for levels in (1, 3, 67):
        tied = ((positions * 17) % levels).bfloat16().expand(32, -1).contiguous()
        indices = [scores.topk(64, sorted=False).indices for scores in (tied.float(), tied)]
        if not torch.equal(*indices):
            raise ValueError(f"BF16 TopK tie order diverges for {levels} levels")
    report["stress_ties_bitwise_equal"] = True
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

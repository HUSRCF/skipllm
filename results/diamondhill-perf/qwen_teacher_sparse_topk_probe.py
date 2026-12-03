"""Screen BF16 teacher Top-64 by a prefix cutoff and verify the full-vocab fallback."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import Qwen3_5ForConditionalGeneration

from gemm_probe import time_operator
import native_reader_qwen35_pilot as pilot
from native_reader_qwen_teacher_topk import screened_top64


def compare(expected, candidate, counts, fallback, *, require_same_set=True):
    same_order = (expected == candidate).all(dim=1)
    same_set = (expected.sort(dim=1).values == candidate.sort(dim=1).values).all(dim=1)
    if require_same_set and not same_set.all().item():
        raise RuntimeError("Screened teacher Top-64 selected a different vocabulary set")
    if not same_order[fallback].all().item():
        raise RuntimeError("Full-vocabulary fallback changed the reference order")
    return {"ordered_rows": int(same_order.sum()), "matching_sets": int(same_set.sum()),
            "fallback_rows": fallback.numel(), "median_candidates": float(counts.median()),
            "max_candidates": int(counts.max())}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(8, 12, 16), default=8)
    parser.add_argument("--strict-order", action="store_true",
                        help="Require an exact match for the selected screening configuration")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    meta = json.loads((args.data / "manifest.json").read_text())
    batches = pilot.Batches(args.data, meta["row_length"], meta["splits"]["train"])
    teacher = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).model.language_model.eval().requires_grad_(False).to("cuda")
    if pilot.configure_delta_kernel(teacher, "native") != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError("Expected native FLA")
    cases = ((8192, 4096, 4096, False), (16384, 2048, 4096, False), (16384, 2048, 8192, False),
             (8192, 512, 4096, True), (16384, 256, 4096, True), (16384, 256, 8192, True))
    report = {"vocab": teacher.embed_tokens.weight.size(0), "batches": []}
    for step in (0, 3, 11):
        words = batches.train(step, args.batch, 1, 0, torch.device("cuda"))
        hidden = teacher(words[:, :-1], use_cache=False).last_hidden_state.flatten(0, 1)
        logits = F.linear(hidden, teacher.embed_tokens.weight)

        def reference():
            return logits.topk(64, sorted=False).indices

        expected = reference()
        results = []
        for sample, capacity, tile, reduce_ties in cases:
            def fast():
                return screened_top64(logits, sample, capacity, tile, reduce_ties=reduce_ties)

            outcome = fast()
            result = compare(expected, *outcome, require_same_set=not reduce_ties)
            results.append(dict(sample=sample, capacity=capacity, tile=tile, reduce_ties=reduce_ties,
                                us=time_operator(fast), **result))
        row = {"batch": step, "rows": logits.size(0), "topk_us": time_operator(reference), "screened": results}
        report["batches"].append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if args.strict_order and results[3]["ordered_rows"] != logits.size(0):
            raise RuntimeError("Screened vocabulary ids or ordering differ from torch.topk")
    stress = logits[:8].clone()
    stress[0].fill_(1)
    stress[1, :100].fill_(100)
    stress[2, 20000] = float("nan")
    stress[3, 20000:20065].fill_(100)
    stress[4:, :16384].fill_(-float("inf"))
    expected = stress.topk(64, sorted=False).indices
    report["stress"] = [compare(expected, *screened_top64(stress, sample, cap, tile, reduce_ties=ties),
                                require_same_set=not ties) for sample, cap, tile, ties in cases]
    singleton = logits[:32].clone()
    singleton[0, ::2] = 0.
    singleton[0, 1::2] = -0.
    report["singleton"] = compare(singleton.topk(64, sorted=False).indices,
                                  *screened_top64(singleton, 8192, 512, 4096, reduce_ties=True))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.strict_order and (report["stress"][3]["ordered_rows"] != stress.size(0)
                              or report["singleton"]["ordered_rows"] != singleton.size(0)):
        raise RuntimeError("Screened vocabulary ids or ordering differ on stress cases")


if __name__ == "__main__":
    main()

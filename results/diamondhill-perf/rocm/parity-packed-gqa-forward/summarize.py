"""Summarize whole-update GQA timing and numerical checks for both microbatch sizes."""

import json
from pathlib import Path
import runpy
import statistics


ROOT = Path(__file__).resolve().parent
ROCM = ROOT.parent
AUDIT = runpy.run_path(str(ROCM / "parity-dp4-rank-readiness/summarize.py"))["audit"]
BASELINE = ROCM / "parity-ffn-update-pack"


def read(path):
    return json.loads(path.read_text())


def pair(reference, candidate, rtx):
    control, variant = (read(path / "done.json") for path in (reference, candidate))
    assert (control["timed_steps"], control["tokens"]) == (variant["timed_steps"], variant["tokens"])
    dispatches = {}
    expected_dispatches = {"32": control["step"] * 39, "48": control["step"] * 390}
    fused_stack = candidate.name.endswith("native-aot-exact-stack-fused")
    fused_stack_ddp = candidate.name.endswith("native-aot-exact-stack-fused-ddp")
    exact_stack = fused_stack or candidate.name.endswith("native-aot-exact-stack")
    direct_grad = exact_stack or candidate.name.endswith("native-aot-direct-ffn-grad")
    for row in (candidate / "step.log").read_text().splitlines():
        if row.startswith('{"packed_gqa_forward_dispatches"') or row.startswith('{"split_query_dispatches"'):
            dispatches.update(json.loads(row))
        if row.startswith('{"vector_swiglu_batches"'):
            vector_counts = json.loads(row)
            assert vector_counts["vector_swiglu_batches"] == expected_dispatches
            dispatches.update(vector_counts)
        if direct_grad and row.startswith('{"gradients"'):
            direct = json.loads(row)
            assert direct == {"gradients": 66, "updates": control["step"]}
            dispatches["direct_ffn_gradient_buffers"] = direct
        if row.startswith('{"column_vocab_projections"'):
            column = json.loads(row)
            assert column == {"column_vocab_projections": control["step"] * 64,
                              "column_vocab_refreshes": control["step"]}
            dispatches["column_vocab"] = column
        if row.startswith('{"fused_vocab_rows"'):
            fused = json.loads(row)["fused_vocab_rows"]
            assert fused == {"8192": 0, "16384": control["step"] * 64}
            dispatches["fused_vocab_rows"] = fused
    for name, counts in dispatches.items():
        if name.endswith("_dispatches"):
            assert counts == expected_dispatches
    if exact_stack or fused_stack_ddp or candidate.name.endswith("native-aot-vector-swiglu"):
        assert "vector_swiglu_batches" in dispatches
    if direct_grad:
        assert "direct_ffn_gradient_buffers" in dispatches
    if exact_stack or fused_stack_ddp or candidate.name.endswith("native-aot-column-vocab"):
        assert "column_vocab" in dispatches
    if fused_stack or fused_stack_ddp or candidate.name.endswith("native-aot-vocab-fused-tail"):
        assert "fused_vocab_rows" in dispatches
    joined_counts = candidate / "joined-counts.json"
    if joined_counts.is_file():
        dispatches["joined_tail_microbatches"] = read(joined_counts)
        assert dispatches["joined_tail_microbatches"] == {"32": control["step"], "48": control["step"] * 10}
    evaluation_match = (reference / "dev.jsonl").read_bytes() == (candidate / "dev.jsonl").read_bytes()
    return {
        "reference": str(reference.relative_to(ROCM)),
        "candidate": str(candidate.relative_to(ROCM)),
        "reference_tps": control["steady_tps"], "candidate_tps": variant["steady_tps"],
        "relative_to_rtx_4090_pct": 100 * variant["steady_tps"] / rtx,
        "throughput_delta_pct": 100 * (variant["steady_tps"] / control["steady_tps"] - 1),
        "timed_steps": variant["timed_steps"],
        "peak_allocated_gib": [control["max_allocated_gib"], variant["max_allocated_gib"]],
        "dispatches": dispatches,
        "all_evaluation_records_match": evaluation_match,
        "numerics": AUDIT(reference, candidate),
    }


def main():
    rtx = read(BASELINE / "summary.json")["rtx_4090_tps"]
    pairs = {
        "init-keys32": (ROOT / "train-8-379-hip0-control", ROOT / "train-8-379-hip0-keys32"),
        "init-keys64": (ROOT / "train-8-379-hip2-control", ROOT / "train-8-379-hip2-keys64"),
        "init-matched64": (BASELINE / "update-32-379-hip6-staged", ROOT / "repeat-32-379-hip6-matched64"),
        "endpoint-matched64": (ROOT / "endpoint-8-379-hip2-control", ROOT / "endpoint-8-379-hip2-matched64"),
        "dq-split-211": (ROOT / "dq-split-8-211-hip0-control", ROOT / "dq-split-8-211-hip0-split-query"),
        "dq-split-379": (ROOT / "dq-split-8-379-hip4-control", ROOT / "dq-split-8-379-hip4-split-query"),
        "dq-split-379-32": (BASELINE / "update-32-379-hip6-staged", ROOT / "dq-split-32-379-hip6-split-query"),
        "joined-tail-379": (ROOT / "joined-repeat-8-379-hip6-control", ROOT / "joined-repeat-8-379-hip6-joined-tail"),
        "joined-ffn-211": (ROOT / "joint-ffn-8-211-hip4-control", ROOT / "joint-ffn-8-211-hip4-joined-ffn"),
        "gate-input-pitch-211": (ROOT / "gate-pitch-8-211-hip6-control", ROOT / "gate-pitch-8-211-hip6-padded-gate-input"),
        "gate-input-pitch-379": (ROOT / "gate-pitch-8-379-hip4-control", ROOT / "gate-pitch-8-379-hip4-padded-gate-input"),
        "native-dq-split-379": (ROOT / "native-split-8-379-hip0-control",
                                ROOT / "native-split-8-379-hip0-native-split-query"),
        "gate-query-long-379": (ROOT / "gate-query-long-32-379-hip6-native-split-query",
                                ROOT / "gate-query-long-32-379-hip6-padded-gate-query-mask"),
        "gate-query-long-211": (ROOT / "gate-query-long-32-211-hip4-native-split-query",
                                ROOT / "gate-query-long-32-211-hip4-padded-gate-query-mask"),
        "exact-shared-aot-379": (ROOT / "exact-shared-aot-8-379-hip0-native-split-query",
                                 ROOT / "exact-shared-aot-8-379-hip0-aot-shared-query"),
        "exact-shared-aot-211": (ROOT / "exact-shared-aot-8-211-hip4-native-split-query",
                                 ROOT / "exact-shared-aot-8-211-hip4-aot-shared-query"),
        "exact-clip-long-379": (ROOT / "gate-query-long-32-379-hip6-native-split-query",
                                ROOT / "exact-clip-long-32-379-hip6-aot-shared-query"),
        "native-aot-short-379": (ROOT / "native-aot-short-4-379-hip4-native-split-query",
                                 ROOT / "native-aot-short-4-379-hip4-native-aot-shared-query"),
        "native-aot-endpoint-379": (ROOT / "native-aot-endpoint-8-379-hip6-native-split-query",
                                    ROOT / "native-aot-endpoint-8-379-hip6-native-aot-shared-query"),
        "projection-stack-379": (ROOT / "projection-stack-8-379-hip6-native-aot-shared-query",
                                 ROOT / "projection-stack-8-379-hip6-native-aot-tuned-staged"),
        "vector-swiglu-211": (ROOT / "vector-swiglu-16-211-hip4-native-aot-shared-query",
                              ROOT / "vector-swiglu-16-211-hip4-native-aot-vector-swiglu"),
        "vector-swiglu-379": (ROOT / "vector-swiglu-r2-16-379-hip6-native-aot-shared-query",
                              ROOT / "vector-swiglu-r2-16-379-hip6-native-aot-vector-swiglu"),
        "wide56-shared-query": (ROOT / "wide56-r2-reference-8-379-hip4-native-aot-shared-query",
                                ROOT / "wide56-r2-query-8-379-hip4-native-aot-shared-query"),
        "wide64-shared-query": (ROOT / "wide64-r2-reference-8-379-hip6-native-aot-shared-query",
                                ROOT / "wide64-r2-query-8-379-hip6-native-aot-shared-query"),
        "wide56-tuned-ffn": (ROOT / "wide56-r2-query-8-379-hip4-native-aot-shared-query",
                             ROOT / "wide56-ffn-8-379-hip4-native-aot-wide-query"),
        "wide64-tuned-ffn": (ROOT / "wide64-r2-query-8-379-hip6-native-aot-shared-query",
                             ROOT / "wide64-ffn-8-379-hip6-native-aot-wide-query"),
        "direct-ffn-grad-211": (ROOT / "direct-grad-pair-8-211-hip4-native-aot-local-grad",
                                 ROOT / "direct-grad-pair-8-211-hip4-native-aot-direct-ffn-grad"),
        "direct-ffn-grad-379": (ROOT / "direct-grad-pair-8-379-hip6-native-aot-local-grad",
                                 ROOT / "direct-grad-pair-8-379-hip6-native-aot-direct-ffn-grad"),
        "vocab-column-init-211": (ROOT / "vocab-column-init-r2-8-211-hip4-native-aot-shared-query",
                                  ROOT / "vocab-column-init-r3-8-211-hip4-native-aot-column-vocab"),
        "vocab-column-endpoint-379": (ROOT / "vocab-column-end-r2-8-379-hip0-native-aot-shared-query",
                                      ROOT / "vocab-column-end-r2-8-379-hip0-native-aot-column-vocab"),
        "vocab-column-exact-379": (ROOT / "vocab-column-end-8-379-hip6-native-aot-shared-query",
                                   ROOT / "vocab-column-exact-8-379-hip6-native-aot-column-vocab"),
        "exact-stack-init-211": (ROOT / "exact-stack-init-16-211-hip0-native-aot-local-grad",
                                 ROOT / "exact-stack-init-16-211-hip0-native-aot-exact-stack"),
        "exact-stack-endpoint-379": (ROOT / "exact-stack-end-r2-16-379-hip6-native-aot-local-grad",
                                     ROOT / "exact-stack-end-r2-16-379-hip6-native-aot-exact-stack"),
        "fused-tail-endpoint-379": (ROOT / "fused-tail-end-8-379-hip4-native-aot-shared-query",
                                    ROOT / "fused-tail-end-8-379-hip4-native-aot-vocab-fused-tail"),
        "fused-stack-endpoint-379": (ROOT / "stack-fused-end-16-379-hip6-native-aot-shared-query",
                                     ROOT / "stack-fused-end-16-379-hip6-native-aot-exact-stack-fused"),
        "fused-stack-isolated-379": (ROOT / "stack-fused-isolate-16-379-hip0-native-aot-exact-stack",
                                     ROOT / "stack-fused-isolate-16-379-hip0-native-aot-exact-stack-fused"),
        "fused-stack-ddp-379": (ROOT / "stack-fused-ddp-8-379-hip0-native-aot-shared-query",
                                 ROOT / "stack-fused-ddp-8-379-hip0-native-aot-exact-stack-fused-ddp"),
        "fused-stack-ddp-long-hip0": (ROOT / "stack-fused-ddp-long-32-379-hip0-native-aot-shared-query",
                                      ROOT / "stack-fused-ddp-long-32-379-hip0-native-aot-exact-stack-fused-ddp"),
        "fused-stack-ddp-long-hip6": (ROOT / "stack-fused-ddp-long-32-379-hip6-native-aot-shared-query",
                                      ROOT / "stack-fused-ddp-long-32-379-hip6-native-aot-exact-stack-fused-ddp"),
    }
    operator = read(ROOT / "query-split-hip4.json")
    query = {}
    for row in operator:
        fastest = min((c for c in row["candidates"] if c.get("exact")), key=lambda c: c["us"])
        query[row["batch"]] = {"baseline_us": statistics.mean(row["baseline_us"]), "candidate": fastest}
    result = {
        "rtx_4090_tps": rtx,
        "baseline_tps": read(BASELINE / "update-32-379-hip6-staged/done.json")["steady_tps"],
        "endpoint": {"source_step": 9536, "source_tokens": 4999610368, "lr": 6e-5, "short_weight": .10,
                     "updates_per_arm": 8, "tokens_per_update": 524288},
        "query_split_operator": query,
        "native_query_mask_dispatch": read(ROOT / "native-query-mask-dispatch.json"),
        "pairs": {name: pair(control, candidate, rtx) for name, (control, candidate) in pairs.items()
                  if (control / "done.json").is_file() and (candidate / "done.json").is_file()},
    }
    for key, file in (("wide_gqa_operators", "wide-gqa-operators-hip6.json"),
                      ("wide_ffn_tuning", "wide-ffn-tuning-hip0.json")):
        if (ROOT / file).is_file():
            result[key] = read(ROOT / file)
    (ROOT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Verify that paired CoT runs used the same cached targets and summarize warmed throughput."""

import argparse
import json
from pathlib import Path


def read(root, warm):
    rows = list(map(json.loads, (root / "curve.jsonl").read_text().splitlines()))
    design = json.loads((root / "design.json").read_text())
    done = json.loads((root / "done.json").read_text())
    if warm < 1 or len(rows) <= warm or [row["step"] for row in rows] != list(range(1, done["step"] + 1)):
        raise ValueError(f"Incomplete benchmark or invalid warmup: {root}")
    before, after = rows[warm - 1], rows[-1]
    tokens = [row["supervised_tokens_since_start"] for row in rows]
    targets = tokens[-1] - tokens[warm - 1]
    seconds = after["wall"] - before["wall"]
    report = {"path": str(root), "gpu": design["device"], "batch": design["batch"],
              "accumulate": design["accumulate"], "effective_tokens": targets,
              "computed_writer_slots": after["computed_input_tokens_since_start"] -
              before["computed_input_tokens_since_start"],
              "effective_tokens_per_second": targets / seconds, "warm_seconds": seconds,
              "peak_reserved_gib": after["memory_gib"], "first_loss": rows[0]["loss"],
              "dev": done["dev"]}
    return design, tokens, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cross-device", action="store_true")
    parser.add_argument("--vary-chunk", action="store_true")
    parser.add_argument("--vary-vocab-loss", action="store_true")
    parser.add_argument("--vary-writer", action="store_true")
    parser.add_argument("runs", type=Path, nargs="+", help="Alternating control and candidate directories")
    args = parser.parse_args()
    if len(args.runs) % 2:
        parser.error("Supply control/candidate pairs")
    result = []
    pairs = zip(args.runs[::2], args.runs[1::2], strict=True)
    for reference, candidate in pairs:
        ref_design, ref_tokens, ref_stats = read(reference, args.warm)
        cand_design, cand_tokens, cand_stats = read(candidate, args.warm)
        if ref_tokens != cand_tokens:
            raise ValueError("Cached target counts differ by optimizer step")
        variation = {"batch", "accumulate", "cached_trim_multiple", "cached_loss_group_rows", "cached_merge_vocab"}
        if args.vary_chunk:
            variation.add("chunk")
        if args.vary_vocab_loss:
            variation.add("cached_vocab_terms")
        if args.vary_writer:
            variation.add("cached_pack_writer")
        if args.cross_device:
            variation.update(("device", "torch", "hip", "model", "init_weights"))
        if {k: v for k, v in ref_design.items() if k not in variation} != {
                k: v for k, v in cand_design.items() if k not in variation}:
            raise ValueError("Unexpected difference between run configurations")
        if ref_stats["batch"] * ref_stats["accumulate"] != cand_stats["batch"] * cand_stats["accumulate"]:
            raise ValueError("Rows per optimizer update differ")
        result.append({"warm_steps": [args.warm + 1, len(ref_tokens)], "reference": ref_stats,
                       "candidate": cand_stats, "speedup": cand_stats["effective_tokens_per_second"] /
                       ref_stats["effective_tokens_per_second"]})
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

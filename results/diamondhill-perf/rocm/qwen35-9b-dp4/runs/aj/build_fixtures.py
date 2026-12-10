"""Attach math data and construct full-width math batches for memory testing."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from qwen_math_cot_sft import build_epoch_schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--contexts", nargs="+", type=int, default=(1024, 2048))
    parser.add_argument("--stress-context", type=int, default=2048)
    parser.add_argument("--long-group-period", type=int, default=4)
    args = parser.parse_args()
    stress = f"{args.stress_context}-stress"
    doc_width = args.stress_context + 1
    docs = np.memmap(args.data / str(args.stress_context) / "fineweb-train-1024.u32",
                     mode="r", dtype="<u4", shape=(256, doc_width))
    original = torch.load(args.source / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    # Preserve the existing schedule and training labels in the paired replay comparison.
    short_panel = torch.load(args.source / "math-subval-300.pt", map_location="cpu", weights_only=False)[:32]
    cases = {}
    for name in (*(str(value) for value in args.contexts), stress):
        arm = args.data / name
        if name == stress:
            arm.mkdir()
            for split in ("dev", "train"):
                replay = f"fineweb-{split}-1024.u32"
                (arm / replay).symlink_to(Path("..") / str(args.stress_context) / replay)
        context = int(name.split("-")[0])
        groups = original
        if name == stress:
            groups = []
            for index, traces in enumerate(original[:256]):
                position = index % args.long_group_period
                if position >= 2:
                    groups.append(traces)
                    continue
                prompt_heavy = position == 0
                variants = []
                for item in traces:
                    full = item["full_ids"]
                    p = item["prompt_len"]
                    offset = 1 if prompt_heavy else p
                    length = doc_width - full.numel()
                    inserted = torch.from_numpy(docs[index, :length].copy()).to(full.dtype)
                    variants.append(dict(
                        item, full_ids=torch.cat((full[:offset], inserted, full[offset:])),
                        prompt_len=p + length if prompt_heavy else p,
                        resp_len=item["resp_len"] if prompt_heavy else item["resp_len"] + length,
                    ))
                groups.append(variants)
        if name == stress:
            torch.save(groups, arm / "math-train-grouped.pt")
        else:
            (arm / "math-train-grouped.pt").symlink_to(args.source.resolve() / "math-train-grouped.pt")
        torch.save(short_panel, arm / "math-subval-300.pt")
        files = ["math-train-grouped.pt", "math-subval-300.pt", *(f"fineweb-{s}-1024.u32" for s in ("train", "dev"))]
        manifest = dict(context=context, row_width=context + 1, train_questions=len(groups),
                        fineweb_train_rows=256, fineweb_dev_rows=16, subval_questions=len(short_panel),
                        sha256={f: hashlib.file_digest((arm / f).open("rb"), "sha256").hexdigest() for f in files})
        (arm / "sft-data-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        updates = build_epoch_schedule(groups, 1, 4, 16, 3417)[:64]
        cases[name] = [
            [[dict(length=x["full_ids"].numel()-1, supervised=x["resp_len"]) for x in batch]
             for batch in updates[i:i + 16]] for i in range(0, len(updates), 16)
        ]
        if name == stress:
            for rank in range(4):
                long = [batch[rank] for update in cases[name] for batch in update if batch[rank]["length"] == context]
                assert any(row["supervised"] < 512 for row in long)
                assert any(row["supervised"] > context - 512 for row in long)
    (args.data / "math-shape-plan.json").write_text(json.dumps(cases, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

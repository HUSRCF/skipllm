"""Replay the longest and densest Registered-v2 updates with the retained-FLA SFT stack."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from unittest.mock import patch

import qwen_native_skip_sft as sft
import sft_retained_fla


REGISTERED_ALIGNMENT = 64


def profile_schedule(schedule, world, batch_math, micros, context, alignment):
    histogram = Counter()
    profiles = []
    for offset in range(0, len(schedule), micros):
        batches = []
        for micro in schedule[offset:offset + micros]:
            if len(micro) != world * batch_math:
                raise ValueError("Incomplete registered math microbatch")
            for first in range(0, len(micro), batch_math):
                samples = micro[first:first + batch_math]
                lengths = [row["full_ids"].numel() - 1 for row in samples]
                width = min(context, ((max(lengths) + alignment - 1) // alignment) * alignment)
                labels = sum(length + 1 - row["prompt_len"] for length, row in zip(lengths, samples, strict=True))
                histogram[width] += 1
                batches.append((width, labels))
        profiles.append({
            "step": offset // micros + 1,
            "max_math_width": max(width for width, _ in batches),
            "max_math_supervised": max(labels for _, labels in batches),
            "padded_math_positions": batch_math * sum(width for width, _ in batches),
        })
    return profiles, histogram


def select_steps(profiles, epochs):
    widest = max(record["max_math_width"] for record in profiles)
    steps = {r["step"] for r in profiles if r["max_math_width"] == widest}
    for key in ("max_math_supervised", "padded_math_positions"):
        steps.update(r["step"] for r in sorted(profiles, key=lambda r: (-r[key], r["step"]))[:4])
    steps.update(len(profiles) * epoch // epochs for epoch in range(1, epochs + 1))
    return [1, 2, *sorted(steps - {1, 2})]


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--math-pad-to-multiple", type=int, default=REGISTERED_ALIGNMENT)
    parser.add_argument("--batch-math", type=int, required=True)
    args, _ = parser.parse_known_args()
    schedule = sft.build_epoch_schedule
    replay = sft.build_replay_schedule
    world = int(os.environ["WORLD_SIZE"])
    chosen = []
    total_steps = 0

    def math(train, epochs, global_micro, micros, seed):
        nonlocal total_steps
        original = schedule(train, epochs, global_micro, micros, seed)
        if len(original) % micros:
            raise ValueError("Registered schedule has an incomplete update")
        profiles, histogram = profile_schedule(original, world, args.batch_math, micros, args.context,
                                               REGISTERED_ALIGNMENT)
        total_steps = len(profiles)
        chosen[:] = select_steps(profiles, epochs)
        if args.math_pad_to_multiple != REGISTERED_ALIGNMENT:
            # Hold the update selection fixed while measuring a different padding multiple.
            profiles, histogram = profile_schedule(original, world, args.batch_math, micros, args.context,
                                                    args.math_pad_to_multiple)
        if int(os.environ["RANK"]) == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            report = {
                "seed": seed, "epochs": epochs, "world": world, "total_registered_steps": total_steps,
                "selection_alignment": REGISTERED_ALIGNMENT,
                "math_width_counts": dict(sorted(histogram.items())),
                "selected": [profiles[step - 1] for step in chosen],
            }
            (args.out / "registered-schedule.json").write_text(json.dumps(report, indent=2) + "\n")
        return [micro for step in chosen for micro in original[(step - 1) * micros:step * micros]]

    def fineweb(manifest, steps, global_batch, seed):
        if steps != len(chosen):
            raise ValueError(f"Expected all {len(chosen)} selected updates. Set --max-steps at least that high.")
        rows = replay(manifest, total_steps, global_batch, seed)
        return rows[[step - 1 for step in chosen]]

    with (patch.object(sft, "build_epoch_schedule", math),
          patch.object(sft, "build_replay_schedule", fineweb)):
        sft_retained_fla.main()


if __name__ == "__main__":
    main()

"""Inspect actual 9B math microbatch coverage before GPU pairing."""

from collections import Counter
import json
from pathlib import Path
import torch

from qwen_native_skip_sft import pair_equal_math_batches
from qwen_math_cot_sft import build_epoch_schedule


data = Path("data/4096")
context, alignment, micros, ranks, updates = 4096, 64, 16, 4, 6
train = torch.load(data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
schedule = build_epoch_schedule(train, 1, ranks, micros, 3417)[:updates * micros]
groups = pair_equal_math_batches(schedule, 1, micros, context, alignment)
assert len(groups) == updates


def width(row):
    return min(context, ((row["full_ids"].numel() - 1 + alignment - 1) // alignment) * alignment)


records = []
for step, plan in enumerate(groups, 1):
    rows = schedule[(step - 1) * micros:step * micros]
    widths = [tuple(width(row) for row in batch) for batch in rows]
    pairs = []
    for group in plan:
        if len(group) == 2:
            a, b = group
            assert widths[a] == widths[b] and max(widths[a]) <= 512
            pairs.append(dict(micros=group, lengths=widths[a]))
    available = []
    for rank in range(ranks):
        counts = Counter(row[rank] for row in widths if row[rank] <= 512)
        available.append(sum(count // 2 for count in counts.values()))
    record = dict(step=step, logical_microbatches=micros, writer_calls=len(plan), pairs=pairs,
                  per_rank_pair_upper_bound=available)
    records.append(record)

report = dict(records=records, timed_steps=list(range(3, 7)),
              timed_pairs=sum(len(r["pairs"]) for r in records[2:]),
              data_manifest=(data / "sft-data-manifest.json").resolve().as_posix())
Path("schedule.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(timed_pairs=report["timed_pairs"], calls=[r["writer_calls"] for r in records],
                      local_limits=[r["per_rank_pair_upper_bound"] for r in records])))

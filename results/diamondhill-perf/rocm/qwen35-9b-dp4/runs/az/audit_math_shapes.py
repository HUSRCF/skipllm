"""List BF16 vocabulary projection shapes in the measured math schedule."""

from collections import Counter
import json
from pathlib import Path

import torch

from qwen_math_cot_sft import build_epoch_schedule


data = Path("data/4096")
train = torch.load(data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
schedule = build_epoch_schedule(train, 1, 4, 16, 3417)
counts = Counter()
records = []
for step in range(2, 7):
    for micro, batch in enumerate(schedule[(step - 1) * 16:step * 16]):
        for rank, row in enumerate(batch):
            supervised = row["full_ids"].numel() - row["prompt_len"]
            if supervised <= 512:
                rows = [min(128, supervised - start) for start in range(0, supervised, 128)]
                counts.update({size: rows.count(size) * 3 for size in set(rows)})
                records.append(dict(step=step, micro=micro, rank=rank, supervised=supervised,
                                    chunk_rows=rows))

report = dict(chunks=dict(sorted(counts.items())), microbatches=records, total_microbatches=5 * 16 * 4)
Path("schedule.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(distinct_sizes=len(counts), full_chunks=counts[128], tail_chunks=sum(counts.values())-counts[128],
                      eligible_microbatches=len(records), total_microbatches=report["total_microbatches"])))

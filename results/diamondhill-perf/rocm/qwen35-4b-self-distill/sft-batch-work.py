"""Count input and label positions using the saved SFT recipe and schedule."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path

import numpy as np
import torch

from native_reader_qwen35_pilot import write_json
from qwen_math_cot_sft import build_epoch_schedule


def workload(design_path, data, curve_path, benchmark_path=None, vocab_chunk=None):
    design = json.loads(design_path.read_text())
    world = design["world"]
    batch_math = design["batch_math"]
    micros = design["math_micro_per_step"]
    context = design["context"]
    groups = torch.load(data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    schedule = build_epoch_schedule(groups, design["epochs"], world * batch_math, micros, design["seed"])
    count = design["total_steps"]
    math_positions, math_unpadded, math_supervised, sync_positions = [], [], [], []
    active_alignment = design.get("math_pad_to_multiple", 64)
    padding_options = tuple(sorted({64, 32, 16, 8, 1, active_alignment}, reverse=True))
    padding_totals = {align: 0 for align in padding_options}
    shapes = {align: set() for align in padding_options}
    active_lengths = []
    vocab_chunks = Counter()
    for global_batch in schedule[: count * micros]:
        lengths = [row["full_ids"].numel() - 1 for row in global_batch]
        local = [lengths[rank * batch_math : (rank + 1) * batch_math] for rank in range(world)]
        for align in padding_options:
            seq_lens = [min(context, ((max(rows) + align - 1) // align) * align) for rows in local]
            padding_totals[align] += batch_math * sum(seq_lens)
            shapes[align].update(seq_lens)
            if align == active_alignment:
                math_positions.append(batch_math * sum(seq_lens))
                sync_positions.append(world * batch_math * max(seq_lens))
                active_lengths.append(seq_lens)
        math_unpadded.append(sum(lengths))
        supervised = [length + 1 - row["prompt_len"] for length, row in zip(lengths, global_batch, strict=True)]
        math_supervised.append(sum(supervised))
        if vocab_chunk is not None:
            for first in range(0, len(supervised), batch_math):
                full, remainder = divmod(sum(supervised[first:first + batch_math]), vocab_chunk)
                vocab_chunks[vocab_chunk] += full
                if remainder:
                    vocab_chunks[remainder] += 1
    fw_positions = context * design["fineweb_rows_per_step"]
    steps = {name: np.asarray(values[: count * micros]).reshape(count, micros).sum(axis=1)
             for name, values in (("math_positions", math_positions), ("math_unpadded", math_unpadded),
                                  ("math_supervised", math_supervised), ("sync_positions", sync_positions))}
    observed = []
    if curve_path is not None:
        rows = [json.loads(line) for line in curve_path.read_text().splitlines() if line.strip()]
        cumulative_math = steps["math_supervised"].cumsum()
        for row in rows:
            n = row["step"]
            if row["math_supervised_tokens"] != cumulative_math[n - 1]:
                raise ValueError(f"Math token count disagrees with the curve at step {n}")
            if row["fineweb_supervised_tokens"] != n * fw_positions:
                raise ValueError(f"FineWeb token count disagrees with the curve at step {n}")
        for start, stop in zip(rows, rows[1:]):
            lo, hi = start["step"], stop["step"]
            elapsed = stop["wall_sec"] - start["wall_sec"]
            positions = int(steps["math_positions"][lo:hi].sum()) + (hi - lo) * fw_positions
            observed.append(dict(first_step=lo + 1, last_step=hi, seconds=elapsed,
                                 input_positions=positions, input_positions_per_second=positions / elapsed))
    sums = {name: int(values.sum()) for name, values in steps.items()}
    sums["fineweb_positions"] = count * fw_positions
    total = steps["math_positions"] + fw_positions
    padding_sweep = [{"alignment": align, "math_positions": padding_totals[align],
                      "total_positions": padding_totals[align] + sums["fineweb_positions"],
                      "distinct_math_lengths": len(shapes[align])} for align in padding_options]
    # Keep the question sets in each update. Every rank pairs the same two microbatch indices.
    pair_sweep = []
    for cap in (768, 1024, 1280, 1536):
        pairs = extra = equal_width_pairs = 0
        for first in range(0, count * micros, micros):
            eligible = [lengths for lengths in active_lengths[first : first + micros]
                        if 2 * batch_math * max(lengths) <= cap]
            equal_width_pairs += sum(n // 2 for n in Counter(map(tuple, eligible)).values())
            eligible.sort(key=lambda row: (max(row), sum(row)))
            for left, right in zip(eligible[::2], eligible[1::2]):
                pairs += 1
                extra += batch_math * sum(abs(m - n) for m, n in zip(left, right, strict=True))
        pair_sweep.append(dict(packed_positions_cap_per_rank=cap, pairs=pairs, equal_width_pairs=equal_width_pairs,
                               extra_math_positions=extra,
                               remaining_math_microbatches=count * micros - pairs))
    result = dict(design_file=str(design_path), data=str(data), steps=count, totals=sums,
                  positions_per_step_percentiles=dict(zip(("p10", "p50", "p90"),
                                                         np.percentile(total, [10, 50, 90]).tolist())),
                  curve_marks_verified=len(observed) + 1 if observed else 0,
                  active_alignment=active_alignment, padding_sweep=padding_sweep,
                  pair_sweep=pair_sweep, observed=observed)
    if vocab_chunk is not None:
        result["vocab_chunks"] = vocab_chunks.most_common()
    if benchmark_path is not None:
        benchmark = json.loads(benchmark_path.read_text())
        n = benchmark["timed_steps"]
        if not 0 < n <= count or benchmark["seconds"] <= 0:
            raise ValueError("Invalid benchmark timing window")
        expected = dict(input_tokens=int(total[-n:].sum()),
                        supervised_tokens=int(steps["math_supervised"][-n:].sum()) + n * fw_positions)
        for key, value in expected.items():
            if benchmark[key] != value or not isclose(benchmark[f"{key}_per_second"],
                                                       value / benchmark["seconds"], rel_tol=1e-9):
                raise ValueError(f"Benchmark {key} does not match the scheduled timing window")
        result["benchmark_verified"] = dict(first_step=count - n + 1, last_step=count, **benchmark)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--curve", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--vocab-chunk", type=int, help="Record the histogram for the given vocabulary chunk size")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.vocab_chunk is not None and args.vocab_chunk < 1:
        parser.error("--vocab-chunk must be positive")
    torch.set_num_threads(1)
    write_json(args.out, workload(args.design, args.data, args.curve, args.benchmark, args.vocab_chunk))

"""Time two original math Writer passes versus one batch of four sequences."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from native_reader_qwen35_pilot import configure_delta_kernel, load_text_teacher, write_json
from qwen_math_cot_sft import PAD_ID, build_epoch_schedule
from qwen_native_skip import NativeSkipLM
from qwen_native_skip_sft import collate_math_with_prompt_mask


def select_batches(train_groups, seed, cap):
    world, batch_per_rank, micros = 4, 2, 8
    schedule = build_epoch_schedule(train_groups, 1, world * batch_per_rank, micros, seed)
    selected = {}
    for first in range(0, min(64, len(schedule)), micros):
        for left, right in combinations(range(first, first + micros), 2):
            for rank in range(world):
                start = rank * batch_per_rank
                groups = [schedule[i][start:start + batch_per_rank] for i in (left, right)]
                lengths = [max(row["full_ids"].numel() - 1 for row in group) for group in groups]
                widths = [((length + 63) // 64) * 64 for length in lengths]
                if 2 * batch_per_rank * max(widths) > cap:
                    continue
                # Keep the largest equal-width and mixed-width examples under the cap.
                case = "equal" if widths[0] == widths[1] else "mixed"
                if case not in selected or sum(widths) > sum(selected[case][1]):
                    selected[case] = (groups, widths, dict(rank=rank, micros=[left, right]))
    if len(selected) != 2:
        raise ValueError("No equal-width and mixed-width math pairs at this cap")
    return selected


def compare(model, groups, metadata, repeats):
    tokens = [collate_math_with_prompt_mask(rows, 1024, "cuda")[0] for rows in groups]
    visible = [
        torch.arange(ids.size(1), device=ids.device)[None, :]
        < torch.tensor([row["full_ids"].numel() - 1 for row in rows], device=ids.device)[:, None]
        for ids, rows in zip(tokens, groups, strict=True)
    ]
    width = max(ids.size(1) for ids in tokens)
    packed = torch.cat([F.pad(ids, (0, width - ids.size(1)), value=PAD_ID) for ids in tokens])
    params = (model.embed_weight, *model.writer.parameters())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        upstream = [torch.randn_like(model.forward_writer(ids)[0]) for ids in tokens]

    def run(concat):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if concat:
                hidden = model.forward_writer(packed)[0].chunk(2, dim=0)
                outputs = tuple(h[:, :ids.size(1)] for h, ids in zip(hidden, tokens, strict=True))
            else:
                outputs = tuple(model.forward_writer(ids)[0] for ids in tokens)
        grads = torch.autograd.grad(outputs, params, grad_outputs=upstream)
        return outputs, grads

    def sample(concat):
        outputs, grads = run(concat)
        return ([h.detach()[mask].float() for h, mask in zip(outputs, visible, strict=True)],
                torch.cat([grad.flatten()[::4093].float() for grad in grads]))

    def relative(actual, reference):
        return float((actual - reference).norm() / reference.norm().clamp_min(1e-12))

    base_hidden, base_grad = sample(False)
    packed_hidden, packed_grad = sample(True)
    intervals = {False: [], True: []}
    for trial in range(repeats):
        for concat in (False, True) if trial % 2 == 0 else (True, False):
            start = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            start.record()
            run(concat)
            finish.record()
            finish.synchronize()
            intervals[concat].append(start.elapsed_time(finish))
    return {
        **metadata,
        "original_shapes": [list(ids.shape) for ids in tokens],
        "batched_shape": list(packed.shape),
        "writer_output_relative_l2": [relative(a, b) for a, b in zip(packed_hidden, base_hidden, strict=True)],
        "writer_gradient_sample_relative_l2": relative(packed_grad, base_grad),
        "original_ms": intervals[False],
        "batched_ms": intervals[True],
        "median_speedup": median(intervals[False]) / median(intervals[True]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3417)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = torch.load(args.data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    cases = select_batches(groups, args.seed, cap=1024)
    teacher = load_text_teacher(args.model)
    configure_delta_kernel(teacher, "native")
    writer = NativeSkipLM(teacher, "dyn20_32").requires_grad_(True).to("cuda").train()
    report = {name: compare(writer, rows, metadata, repeats=6)
              for name, (rows, _, metadata) in cases.items()}
    write_json(args.out, report)

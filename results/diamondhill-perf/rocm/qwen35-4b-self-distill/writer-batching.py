"""Time two original math Writer passes versus one batch of four sequences."""

import argparse
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F

from native_reader_qwen35_pilot import configure_delta_kernel, load_text_teacher, write_json
from qwen_math_cot_sft import PAD_ID, build_epoch_schedule
from qwen_native_skip import NativeSkipLM, run_layer_range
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


@torch.no_grad()
def layer_trace(model, groups):
    ids = [collate_math_with_prompt_mask(rows, 1024, "cuda")[0] for rows in groups]
    packed_ids = torch.cat(ids)

    def inputs(tokens):
        hidden = model.embed_tokens(tokens)
        positions = torch.arange(tokens.size(1), device=tokens.device)[None, :].expand_as(tokens)
        return hidden, model.rotary_emb(hidden, positions), positions

    with torch.autocast("cuda", dtype=torch.bfloat16):
        separate = [inputs(tokens) for tokens in ids]
        batched, packed_rotary, packed_positions = inputs(packed_ids)
        trace = []
        for number, block in enumerate(model.writer, start=1):
            shared_input = torch.cat([h for h, _, _ in separate])
            local = run_layer_range([block], shared_input, packed_rotary, packed_positions)
            separate = [(run_layer_range([block], h, rota, pos), rota, pos) for h, rota, pos in separate]
            batched = run_layer_range([block], batched, packed_rotary, packed_positions)
            reference = torch.cat([h for h, _, _ in separate]).float()
            norm = reference.norm().clamp_min(1e-12)
            trace.append(dict(layer=number,
                              local_relative_l2=float((local.float() - reference).norm() / norm),
                              cumulative_relative_l2=float((batched.float() - reference).norm() / norm)))
    return trace


def split_writer_projections(model, rows, metadata):
    widths = [collate_math_with_prompt_mask(group, 1024, "cpu")[0].size(1) for group in rows]
    width = max(widths)
    split_calls = 0

    def project(forward, part, original_width, flattened):
        part = part.reshape(2, width, -1)[:, :original_width]
        if flattened:
            part = part.reshape(2 * original_width, -1)
        projected = forward(part)
        if original_width != width:
            projected = F.pad(projected.reshape(2, original_width, -1), (0, 0, 0, width - original_width))
        return projected.flatten(0, 1) if flattened and original_width != width else projected

    def split(forward):
        def run(hidden):
            nonlocal split_calls
            flattened = hidden.ndim == 2 and hidden.size(0) == 4 * width
            if (hidden.ndim == 3 and hidden.size(0) == 4) or flattened:
                split_calls += 1
                return torch.cat([project(forward, part, original_width, flattened)
                                  for part, original_width in zip(hidden.chunk(2), widths, strict=True)], dim=0)
            return forward(hidden)
        return run

    with ExitStack() as stack:
        for module in model.writer.modules():
            if isinstance(module, torch.nn.Linear):
                stack.enter_context(patch.object(module, "forward", split(module.forward)))
        result = compare(model, rows, metadata, repeats=4)
    return dict(**result, split_linear_calls=split_calls)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3417)
    parser.add_argument("--localize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    groups = torch.load(args.data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    cases = select_batches(groups, args.seed, cap=1024)
    teacher = load_text_teacher(args.model)
    configure_delta_kernel(teacher, "native")
    writer = NativeSkipLM(teacher, "dyn20_32").requires_grad_(True).to("cuda").train()
    if args.localize:
        rows, _, metadata = cases["equal"]
        mixed, _, mixed_metadata = cases["mixed"]
        report = dict(layer_trace=layer_trace(writer, rows),
                      ordinary=compare(writer, rows, metadata, repeats=4),
                      split_projections=split_writer_projections(writer, rows, metadata),
                      mixed_split_projections=split_writer_projections(writer, mixed, mixed_metadata))
    else:
        report = {name: compare(writer, rows, metadata, repeats=6)
                  for name, (rows, _, metadata) in cases.items()}
    write_json(args.out, report)

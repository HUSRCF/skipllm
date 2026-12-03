"""Run a Qwen training benchmark using the retained FLA forward intermediates."""

import importlib
from contextlib import ExitStack, nullcontext
from functools import partial
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
from torch.nn import functional as F

from native_reader_qwen35 import Qwen35ReaderLM
import native_reader_qwen35_pilot as pilot
import native_reader_qwen35_pilot_speed as speed
from qwen_fla_retain_probe import make_variant


def compare_one_change(owner, name, baseline):
    """Reuse the matched-batch audit with identical losses and one patched operation."""
    compare = speed.compare_losses

    def compare_pair(model, teacher, rows, config, *args, **kwargs):
        loss_batch = pilot.loss_batch
        first = True

        def evaluate(*items, **options):
            nonlocal first
            if first:
                first = False
                with patch.object(owner, name, baseline):
                    return loss_batch(*items, **options)
            return loss_batch(*items, **options)

        with patch.object(pilot, "loss_batch", evaluate):
            return compare(model, teacher, rows, config, reference_terms=config.compiled_terms)

    return patch.object(speed, "compare_losses", compare_pair)


def join_training_tail(run):
    original = Qwen35ReaderLM.forward
    combined_batches = 0

    def forward(model, tokens, *, dual=True):
        nonlocal combined_batches
        if (not model.training or not torch.is_grad_enabled() or not dual
                or tokens.size(0) not in (8, 16, 24) or tokens.size(1) != 512):
            return original(model, tokens, dual=dual)
        writer, bank, position, mask = model.write(tokens)
        if mask is not None or any(part.size(0) != 1 for part in position):
            raise ValueError("The joint tail expects broadcast rotary positions and implicit causal attention")
        deep = writer
        for reader in model.middle:
            deep = reader(deep, bank, position, mask)
        hidden = torch.cat((deep, writer), dim=0)
        paired_bank = tuple(torch.cat((item, item), dim=0) for item in bank)
        for reader in model.tail:
            hidden = reader(hidden, paired_bank, position, mask)
        deep, short = model.norm(hidden).chunk(2, dim=0)
        combined_batches += 1
        return deep, short, writer

    with (patch.object(Qwen35ReaderLM, "forward", forward),
          compare_one_change(Qwen35ReaderLM, "forward", original)):
        run()
    if not combined_batches:
        raise RuntimeError("The joint tail was not exercised")
    print(f"joint tail batches: {combined_batches}", flush=True)


def guard_teacher_normalization(run, *, screen_topk=False, screen_wide=False):
    from qwen_teacher_topk_probe import guarded_finish, log_normalizer

    normalizer = torch.compile(log_normalizer, fullgraph=True, dynamic=False)
    original = pilot.teacher_terms
    guarded_batches = 0
    screened_batches = 0
    if screen_topk:
        from native_reader_qwen_teacher_topk import screened_top64, teacher_top64
    supported_rows = (4096, 6144, 8192) if screen_wide else (4096,)

    def teacher_terms(hidden, weight, gold, topk, *, topk_bf16=False, screened_topk=False):
        nonlocal guarded_batches, screened_batches
        if (not topk_bf16 or hidden.shape[0] not in (4096, 6144, 8192) or hidden.shape[1] != 1024
                or weight.shape != (248320, 1024) or topk != 64):
            if screened_topk:
                return original(hidden, weight, gold, topk, topk_bf16=topk_bf16, screened_topk=True)
            return original(hidden, weight, gold, topk, topk_bf16=topk_bf16)
        logits = F.linear(hidden, weight)
        if logits.dtype != torch.bfloat16:
            raise RuntimeError("Guarded teacher normalization requires BF16 logits")
        if screen_topk and logits.shape[0] in supported_rows:
            if logits.shape[0] == 8192:
                indices = screened_top64(logits, 8192, 512, 4096, reduce_ties=True)[0]
            else:
                indices = teacher_top64(logits)
            screened_batches += 1
        else:
            indices = logits.topk(topk, sorted=False).indices
        targets, ce, _ = guarded_finish(logits, indices, gold, normalizer)
        guarded_batches += 1
        return indices, targets, ce

    with (patch.object(pilot, "teacher_terms", teacher_terms),
          compare_one_change(pilot, "teacher_terms", original)):
        run()
    if not guarded_batches:
        raise RuntimeError("Guarded teacher normalization was not exercised")
    print(f"guarded teacher batches: {guarded_batches}", flush=True)
    if screen_topk:
        if screened_batches != guarded_batches:
            raise RuntimeError("A teacher vocabulary chunk did not use screened Top-64")
        print(f"screened teacher batches: {screened_batches}", flush=True)


def overlap_teacher_forward(run, *, prepare_targets=False, defer_targets=False):
    original = pilot.loss_batch
    streams = {}
    dispatches = 0

    def loss(student, model, teacher, tokens, config, short_weight, *, training, dual):
        nonlocal dispatches
        if not training:
            return original(student, model, teacher, tokens, config, short_weight, training=training, dual=dual)
        primary = torch.cuda.current_stream(tokens.device)
        if tokens.device not in streams:
            streams[tokens.device] = torch.cuda.Stream(device=tokens.device)
        auxiliary = streams[tokens.device]
        teacher_hidden = None
        cached_targets = None
        move_targets = prepare_targets and config.chunk == tokens[:, 1:].numel()
        teacher_terms = pilot.teacher_terms

        def prepare():
            gold = tokens[:, 1:].reshape(-1)
            return teacher_terms(teacher_hidden.flatten(0, 1), teacher.embed_tokens.weight,
                                 gold, config.topk, topk_bf16=config.teacher_topk_bf16)

        class Teacher:
            embed_tokens = teacher.embed_tokens

            def __call__(self, inputs, **kwargs):
                nonlocal teacher_hidden, cached_targets
                auxiliary.wait_stream(primary)
                tokens.record_stream(auxiliary)
                with torch.cuda.stream(auxiliary):
                    result = teacher(inputs, **kwargs)
                    teacher_hidden = result.last_hidden_state
                    if move_targets and not defer_targets:
                        cached_targets = prepare()
                return result

        def student_then_wait(*args, **kwargs):
            nonlocal cached_targets
            result = student(*args, **kwargs)
            if move_targets and defer_targets:
                # Submit the student before the guarded teacher loss reaches its dynamic indexing sync.
                with torch.no_grad(), torch.cuda.stream(auxiliary):
                    cached_targets = prepare()
            primary.wait_stream(auxiliary)
            teacher_hidden.record_stream(primary)
            if cached_targets is not None:
                for item in cached_targets:
                    item.record_stream(primary)
            return result

        def consume(*args, **kwargs):
            nonlocal cached_targets
            if cached_targets is None:
                raise RuntimeError("The single teacher vocabulary chunk was not prepared")
            outputs, cached_targets = cached_targets, None
            return outputs

        dispatches += 1
        scope = patch.object(pilot, "teacher_terms", consume) if move_targets else nullcontext()
        with scope:
            return original(student_then_wait, model, Teacher(), tokens, config, short_weight, training=training,
                            dual=dual)

    with patch.object(pilot, "loss_batch", loss):
        run()
    if not dispatches:
        raise RuntimeError("Overlapped teacher forward was not exercised")
    print(f"overlapped teacher batches: {dispatches}", flush=True)


def group_routing_objective(run, group_tokens):
    original = pilot.route_objective
    dispatches = 0

    def group(scores, ce, expected, deep_rate):
        nonlocal dispatches
        if scores.numel() <= group_tokens or expected is None:
            return original(scores, ce, expected, deep_rate)
        if scores.numel() % group_tokens:
            raise ValueError("The routing groups must contain the same number of tokens")
        dispatches += 1
        losses, gains = zip(*(original(
            scores.flatten()[start:start + group_tokens],
            [value[start:start + group_tokens] for value in ce],
            [value[start:start + group_tokens] for value in expected],
            deep_rate,
        ) for start in range(0, scores.numel(), group_tokens)), strict=True)
        return torch.stack(losses).mean(), torch.cat(gains)

    with patch.object(pilot, "route_objective", group):
        run()
    if not dispatches:
        raise RuntimeError("No training batch used grouped routing")
    print(f"grouped routing batches: {dispatches}", flush=True)


def use_measured_fla_schedule(run, report_path):
    from triton import Config
    from qwen_fla_schedule_probe import OPERATORS, fixed_schedule, get_tuner

    report = json.loads(Path(report_path).read_text())
    measured = report["combined"]
    if report["batch"] != 24 or not all(check["exact"] for check in measured["checks"]):
        raise ValueError("Expected the verified 24-row FLA schedule")
    with ExitStack() as scope:
        for name, schedule in measured["schedules"].items():
            tuner = get_tuner(*OPERATORS[name])
            config = Config(schedule["tile"], num_warps=schedule["warps"], num_stages=schedule["stages"])
            scope.enter_context(fixed_schedule(tuner, config))
        print(f"FLA schedule: {json.dumps(measured['schedules'])}", flush=True)
        run()


def main():
    source = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    with tempfile.TemporaryDirectory(prefix="qwen-retained-fla-") as directory:
        retained = make_variant(Path(source.__file__).read_text(), Path(directory) / "chunk_retained.py")

        def retain_fla_intermediates(teacher):
            blocks = [layer.linear_attn for layer in teacher.layers if hasattr(layer, "linear_attn")]
            if hasattr(blocks[0], "chunk_gated_delta_rule"):
                for block in blocks:
                    block.chunk_gated_delta_rule = retained
            else:
                pilot.qwen_kernels.torch_chunk_gated_delta_rule = retained

        student_loss = None
        if os.environ.get("QWEN_PROBE_SPARSE") == "1":
            from qwen_sparse_kl_train_probe import sparse_student_terms

            student_loss = sparse_student_terms
        def run():
            speed.main(student_loss=student_loss, delta_transform=retain_fla_intermediates)

        if os.environ.get("QWEN_PROBE_JOINT_TAIL") == "1":
            run = partial(join_training_tail, run)
        if os.environ.get("QWEN_PROBE_GUARDED_TEACHER") == "1":
            run = partial(guard_teacher_normalization, run,
                          screen_topk=os.environ.get("QWEN_PROBE_SCREEN_TOPK") == "1",
                          screen_wide=os.environ.get("QWEN_PROBE_SCREEN_TOPK_WIDE") == "1")
        overlap = os.environ.get("QWEN_PROBE_OVERLAP_TEACHER")
        if overlap in ("1", "targets", "deferred-targets"):
            run = partial(overlap_teacher_forward, run,
                          prepare_targets=overlap != "1", defer_targets=overlap == "deferred-targets")
        if tokens := int(os.environ.get("QWEN_PROBE_ROUTE_GROUP_TOKENS", "0")):
            if tokens < 1:
                raise ValueError("Routing groups require a positive token count")
            run = partial(group_routing_objective, run, tokens)
        if report_path := os.environ.get("QWEN_PROBE_FLA_SCHEDULE_JSON"):
            run = partial(use_measured_fla_schedule, run, report_path)
        run()


if __name__ == "__main__":
    main()

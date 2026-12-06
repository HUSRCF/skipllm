"""Replay a Registered-v2 microbatch on one GCD and time its BF16 kernels."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
import hashlib
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
from torch.cuda import tunable
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import qwen_math_cot_sft as cot_sft
import qwen_native_skip_sft as sft
from native_reader_gpu_availability import check_timing_gpu
from native_reader_qwen35_pilot import (
    configure_delta_kernel,
    configure_fla_convolution,
    grouped_log_probs,
    load_text_teacher,
    stock_forward_fla_backward,
    write_json,
)
from qwen_math_cot_sft import build_epoch_schedule
from qwen_native_skip import NativeSkipLM, run_layer_range
from qwen_native_skip_sft import collate_math_with_prompt_mask, forward_loss_native_skip
from qwen_writer_graph_probe import named_tensor_sha256, writer_graph_scope


TAIL_GUARD_MASS = 0.95


def load_batch(data, kind, seed, device, math_width=None, math_labels=None, math_occurrence=0):
    if kind == "math":
        groups = torch.load(data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
        schedule = build_epoch_schedule(groups, 1, 8, 8, seed)
        for rows in schedule:
            for start in range(0, len(rows) if math_labels is not None else 2, 2):
                batch = rows[start:start + 2]
                labels = sum(row["full_ids"].numel() - row["prompt_len"] for row in batch)
                length = max(row["full_ids"].numel() - 1 for row in batch)
                if (math_width is None or 64 * ((length + 63) // 64) == math_width) and (
                    math_labels is None or labels == math_labels
                ):
                    if math_occurrence == 0:
                        return collate_math_with_prompt_mask(batch, 1024, device)
                    math_occurrence -= 1
        raise ValueError(f"No math microbatch with width={math_width}, labels={math_labels}")
    manifest = json.loads((data / "sft-data-manifest.json").read_text())
    rows = np.memmap(data / "fineweb-train-1024.u32", dtype="<u4", mode="r",
                     shape=(manifest["fineweb_train_rows"], manifest["row_width"]))
    row = torch.as_tensor(rows[:1].astype(np.int64), device=device)
    inputs = row[:, :-1]
    prompt = torch.zeros_like(inputs, dtype=torch.bool)
    prompt[:, :128] = True
    return inputs, row[:, 1:], prompt


def replay(model, batch, kind, trace=False, router_noise=None, backward_profile=None, *,
           chunk=512, token_indices=None, active_width=None, reset_gradients=True, finish_backward=None,
           prepare_backward=None):
    if reset_gradients:
        model.zero_grad(set_to_none=True)
    selection_args = {} if token_indices is None else {"token_indices": token_indices}
    if active_width is not None:
        selection_args["active_width"] = active_width
    start, forward, finish = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    start.record()
    token_loss, route_loss, stats = forward_loss_native_skip(
        model, model, *batch, inter_weight=0.50, deep_weight=0.35, short_weight=0.15,
        route_deep_rate=0.30, use_router_for_interleave=True, chunk=chunk, training=True,
        is_math_batch=kind == "math", world=1, device=batch[0].device, router_noise=router_noise,
        **selection_args,
    )
    loss = token_loss / stats["n_valid"] + 0.05 * route_loss
    forward.record()
    if prepare_backward is not None:
        prepare_backward()
    if backward_profile is None:
        loss.backward()
    else:
        forward.synchronize()
        with backward_profile:
            loss.backward()
            torch.cuda.synchronize()
    if finish_backward is not None:
        finish_backward()
    finish.record()
    finish.synchronize()
    return {"forward_ms": start.elapsed_time(forward), "backward_ms": forward.elapsed_time(finish),
            "loss": loss.item(), "supervised": stats["n_valid"], "traced": trace,
            **{name: stats[f"{name}_ce_sum"].item() / stats["n_valid"]
               for name in ("deep", "short", "inter")}}


def compare_blas(model, batch, kind, seed):
    def snapshot(backend):
        torch.backends.cuda.preferred_blas_library(backend)
        torch.manual_seed(seed)
        active = []
        interleaved = model.forward_interleaved_from_writer

        def capture(h, rotary, position, mask):
            active.append(mask.detach())
            return interleaved(h, rotary, position, mask)

        with patch.object(model, "forward_interleaved_from_writer", capture):
            record = replay(model, batch, kind)
        gradient = torch.cat([p.grad.reshape(-1)[::4093].float() for p in model.parameters() if p.grad is not None])
        return record, active[0], gradient

    original = torch.backends.cuda.preferred_blas_library()
    baseline, reference_mask, reference_gradient = snapshot("cublaslt")
    candidate, candidate_mask, candidate_gradient = snapshot("cublas")
    trials = []
    try:
        for backend in ("cublaslt", "cublas", "cublas", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(backend)
            replay(model, batch, kind)
            torch.manual_seed(seed)
            trials.append(dict(backend=backend, **replay(model, batch, kind)))
    finally:
        torch.backends.cuda.preferred_blas_library(original)
    return dict(default_backend=str(original), trials=trials, baseline=baseline, candidate=candidate,
                differing_mask_positions=int((reference_mask != candidate_mask).sum()),
                sampled_gradient_equal=torch.equal(reference_gradient, candidate_gradient),
                sampled_gradient_relative_l2=float((reference_gradient - candidate_gradient).norm()
                                                   / reference_gradient.norm().clamp_min(1e-12)))


def compare_training(model, batch, kind, seed, select, *, measure_memory=False, candidate_chunk=512,
                     timed_repeats=1, reference_indices=None, candidate_indices=None,
                     reference_width=None, candidate_width=None, graph_audit=False,
                     observe_mask_at="forward_interleaved_from_writer", candidate_finish_backward=None,
                     candidate_prepare_backward=None):
    def run(candidate):
        select(candidate)
        torch.manual_seed(seed)
        return replay(model, batch, kind, chunk=candidate_chunk if candidate else 512,
                      token_indices=candidate_indices if candidate else reference_indices,
                      active_width=candidate_width if candidate else reference_width,
                      finish_backward=candidate_finish_backward if candidate else None,
                      prepare_backward=candidate_prepare_backward if candidate else None)

    def snapshot(tuned):
        masks = []
        interleaved = getattr(model, observe_mask_at)

        def capture(h, rotary, position, mask, **kwargs):
            masks.append(mask.detach())
            return interleaved(h, rotary, position, mask, **kwargs)

        with patch.object(model, observe_mask_at, capture):
            metrics = run(tuned)
        gradients = {name: p.grad.detach() for name, p in model.named_parameters() if p.grad is not None}
        if graph_audit:
            # Keep both exact snapshots off device while the graph owns a private pool.
            gradients = {name: gradient.cpu() for name, gradient in gradients.items()}
        return metrics, masks[0], gradients

    baseline, ref_mask, ref_grads = snapshot(False)
    replay_audit = {}
    if graph_audit:
        repeat, repeat_mask, repeat_grads = snapshot(False)
        common = ref_grads.keys() & repeat_grads.keys()
        replay_audit = dict(eager_repeat_mask_differences=int((ref_mask != repeat_mask).sum()),
                            eager_repeat_loss_difference=repeat["loss"] - baseline["loss"],
                            eager_repeat_gradient_differences=len(ref_grads.keys() ^ repeat_grads.keys())
                            + sum(not torch.equal(ref_grads[k].view(torch.int16), repeat_grads[k].view(torch.int16))
                                  for k in common))
        del repeat_grads
    candidate, act_mask, act_grads = snapshot(True)
    differences = sorted(ref_grads.keys() ^ act_grads.keys())
    differences.extend(name for name in ref_grads.keys() & act_grads.keys()
                       if not torch.equal(ref_grads[name].view(torch.int16), act_grads[name].view(torch.int16)))
    sampled_gradient_relative_l2 = 0.0
    if differences and ref_grads.keys() == act_grads.keys():
        reference = torch.cat([g.reshape(-1)[::4093].float() for g in ref_grads.values()])
        actual = torch.cat([act_grads[name].reshape(-1)[::4093].float() for name in ref_grads])
        sampled_gradient_relative_l2 = float((actual - reference).norm() / reference.norm().clamp_min(1e-12))
    elif differences:
        sampled_gradient_relative_l2 = None
    del ref_grads, act_grads
    trials = []
    for tuned in (False, True, True, False):
        run(tuned)
        if measure_memory:
            torch.cuda.reset_peak_memory_stats()
        measurements = [run(tuned) for _ in range(timed_repeats)]
        by_time = sorted(measurements, key=lambda trial: trial["forward_ms"] + trial["backward_ms"])
        measured = dict(tuned=tuned, **by_time[len(by_time) // 2])
        if timed_repeats > 1:
            measured["measurements_ms"] = [trial["forward_ms"] + trial["backward_ms"] for trial in measurements]
        if measure_memory:
            measured["allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        trials.append(measured)
    return dict(baseline=baseline, candidate=candidate,
                differing_mask_positions=int((ref_mask != act_mask).sum()),
                differing_gradients=sorted(differences), sampled_gradient_relative_l2=sampled_gradient_relative_l2,
                trials=trials, **replay_audit)


def compare_tunable(model, batch, kind, seed, table):
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(table)) or not tunable.get_results():
        raise ValueError(f"No applicable GEMM table entries in {table}")
    entries = len(tunable.get_results())
    try:
        return dict(entries=entries, **compare_training(model, batch, kind, seed, tunable.enable))
    finally:
        tunable.enable(False)


def compare_fla_recurrence(model, batch, kind, seed, settings):
    import triton
    from fla.ops.common.chunk_delta_h import (
        chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64,
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
    )

    tuners = (chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn,
              chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64.fn)
    configs = [triton.Config({"BV": bv}, num_warps=warps, num_stages=stages)
               for bv, warps, stages in (settings[:3], settings[3:])]
    baseline = [(tuner.configs, tuner.cache) for tuner in tuners]
    candidate = [([config], {}) for config in configs]
    tuned_last = False

    def select(enabled):
        nonlocal tuned_last
        if tuned_last and any(str(tuner.best_config) != str(config)
                              for tuner, config in zip(tuners, configs, strict=True)):
            raise RuntimeError("FLA did not dispatch both recurrence candidates")
        for tuner, (options, cache) in zip(tuners, candidate if enabled else baseline, strict=True):
            tuner.configs, tuner.cache = options, cache
        tuned_last = enabled

    with ExitStack() as stack:
        for tuner, (options, cache) in zip(tuners, baseline, strict=True):
            stack.enter_context(patch.object(tuner, "configs", options))
            stack.enter_context(patch.object(tuner, "cache", cache))
        return dict(configs=[str(config) for config in configs],
                    **compare_training(model, batch, kind, seed, select))


def compare_fla_pullback(model, batch, kind, seed, table, phase):
    from fla.ops.common.chunk_o import chunk_bwd_kernel_dqkwg
    from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd_kernel
    from qwen_fla_operators import gdn_pullback_config
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    full_shape = tuple(batch[0].shape)
    if phase == "query-key":
        kernel, config = chunk_bwd_kernel_dqkwg, (32, 2, 1)
        scanned_shapes = ((2, 192), (2, 256), (1, 1024))
    else:
        kernel, config = prepare_wy_repr_bwd_kernel, (64, 2, 2)
        scanned_shapes = ((2, 192),)
    if full_shape not in scanned_shapes:
        raise ValueError("Use one of the scanned dense SFT shapes")
    enabled = False
    dispatches = Counter()

    def select(value):
        nonlocal enabled
        enabled = value

    def eligible(inputs):
        return (enabled and inputs["k"].shape[:2] == full_shape
                and inputs["H"] == inputs["HV"] == 32 and inputs["K"] == inputs["V"] == 128
                and inputs["cu_seqlens"] is None and inputs["BT"] == 64
                and inputs["BK"] == inputs["BV"] == 32 and not inputs.get("STATE_V_FIRST", False))

    def count(inputs):
        dispatches[(*inputs["k"].shape[:2], inputs["H"], inputs["HV"])] += 1

    with (retained_delta_scope(model.modules()) as (retain, calls, source),
          patch.object(model, "checkpoint_middle_threshold", float("inf")),
          gdn_pullback_config(kernel, *config, eligible=eligible, count_dispatch=count)):
        retain(True)
        report = compare_training(model, batch, kind, seed, select, measure_memory=True, timed_repeats=9)
    if not calls or not dispatches:
        raise RuntimeError("The replay did not exercise the scanned retained FLA pullback")
    return dict(phase=phase, fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                retained_fla_calls=sum(calls.values()), config=dict(zip(("bv", "warps", "stages"), config)),
                tuned_dispatches=[dict(shape=shape, calls=count) for shape, count in sorted(dispatches.items())],
                **report)


def compare_fla_retention(model, batch, kind, seed):
    from qwen_fla_retain_probe import retained_delta_scope

    with retained_delta_scope(model.modules()) as (select, calls, source):
        report = compare_training(model, batch, kind, seed, select, measure_memory=True)
    if not calls:
        raise RuntimeError("FLA retention did not run on this workload")
    return dict(source_sha256=source,
                calls=[dict(shape=shape, calls=count) for shape, count in sorted(calls.items())], **report)


def compare_sparse_embedding(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope
    from qwen_sft_embedding_probe import sparse_embedding_scope

    load_gemm_table(table)
    with (retained_delta_scope(model.modules()) as (retain, calls, source),
          patch.object(model, "checkpoint_middle_threshold", float("inf")),
          sparse_embedding_scope(model.embed_tokens) as (select, dispatches)):
        retain(True)
        report = compare_training(model, batch, kind, seed, select, measure_memory=True, timed_repeats=9)
    if not calls:
        raise RuntimeError("The SFT replay did not exercise retained FLA")
    return dict(fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                retained_fla_calls=sum(calls.values()), **dispatches, **report)


def compare_fla_state(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    with (retained_delta_scope(model.modules()) as (retain_all, all_calls, source),
          retained_delta_scope(model.modules(), retention="state") as (retain_state, state_calls, state_source)):
        def select(enabled):
            if enabled:
                retain_state(True)
            else:
                retain_all(True)

        report = compare_training(model, batch, kind, seed, select, measure_memory=True, timed_repeats=5)
    if not all_calls or all_calls != state_calls or source != state_source:
        raise RuntimeError("The FLA replay arms did not cover the same recorded layer calls")
    return dict(source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                dispatches=sum(all_calls.values()), **report)


def compare_middle_checkpoints(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    threshold = model.checkpoint_middle_threshold
    if model.checkpoint_middle or model.long_seq_ckpt_threshold != float("inf") or batch[0].size(1) <= threshold:
        raise ValueError("Expected a long microbatch with checkpoints limited to its middle paths")
    forward = model.forward_interleaved_from_writer
    reports = {}
    with retained_delta_scope(model.modules()) as (retain, retention_calls, source):
        retain(True)
        for policy in ("deep-only", "none"):
            active = False
            middle_calls = Counter()

            def count_middle(_, _inputs):
                middle_calls["candidate" if active else "control"] += 1

            def select(enabled):
                nonlocal active
                active = enabled
                model.checkpoint_middle_threshold = float("inf") if active and policy == "none" else threshold

            def interleaved(*args, **kwargs):
                if active and policy == "deep-only":
                    with patch.object(model, "checkpoint_middle_threshold", float("inf")):
                        return forward(*args, **kwargs)
                return forward(*args, **kwargs)

            with (patch.object(model, "checkpoint_middle_threshold", threshold),
                  patch.object(model, "forward_interleaved_from_writer", interleaved),
                  ExitStack() as hooks):
                for layer in model.middle:
                    hooks.callback(layer.register_forward_pre_hook(count_middle).remove)
                report = compare_training(model, batch, kind, seed, select, measure_memory=True, timed_repeats=5)
            baseline, candidate = middle_calls["control"], middle_calls["candidate"]
            expected = 3 if policy == "deep-only" else 2
            if not baseline or 4 * candidate != expected * baseline:
                raise RuntimeError(f"Unexpected middle forward/recompute counts for {policy}: {middle_calls}")
            reports[policy] = dict(middle_layer_calls=dict(middle_calls), **report)
    if not retention_calls:
        raise RuntimeError("The middle checkpoint replay did not exercise the retained FLA path")
    return dict(source_sha256=source, gemm_table_entries=len(tunable.get_results()), policies=reports)


def load_gemm_table(table):
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(table)) or not tunable.get_results():
        raise ValueError(f"No applicable GEMM table entries in {table}")


def replay_gemm_table(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    width = None
    if kind == "fineweb" and labels.size(0) == 1:
        width = int(prompt.sum().item()) + sft.route_slot_count(indices[1].numel(), .30)
    model.checkpoint_middle_threshold = float("inf")
    interleaved = model.forward_interleaved_from_writer
    masks = []

    def capture(hidden, rotary, position, mask, **kwargs):
        masks.append(mask.detach().cpu())
        return interleaved(hidden, rotary, position, mask, **kwargs)

    def run():
        torch.manual_seed(seed)
        return replay(model, batch, kind, token_indices=indices, active_width=width)

    with retained_delta_scope(model.modules()) as (retain, calls, source):
        retain(True)
        for _ in range(4):
            run()
        torch.cuda.reset_peak_memory_stats()
        timings = [run() for _ in range(9)]
        peak = torch.cuda.max_memory_allocated() / 2**30
        with patch.object(model, "forward_interleaved_from_writer", capture):
            audited = run()
    if len(masks) != 1 or not calls:
        raise RuntimeError("The retained DeltaNet replay did not capture a route")
    return dict(
        table_sha256=hashlib.sha256(table.read_bytes()).hexdigest(),
        table_entries=len(tunable.get_results()), fla_source_sha256=source,
        timings=timings, total_ms=median(t["forward_ms"] + t["backward_ms"] for t in timings),
        peak_allocated_gib=peak, active_width=width,
        metrics={key: audited[key] for key in ("loss", "deep", "short", "inter", "supervised")},
        route_sha256=hashlib.sha256(masks[0].contiguous().numpy()).hexdigest(),
        gradients_sha256=named_tensor_sha256((name, p.grad) for name, p in model.named_parameters()),
    )


def compare_precomputed_token_indices(model, batch, kind, seed, table, *, known_width=False):
    from qwen_fla_retain_probe import retained_delta_scope

    class CountMaskOps(TorchDispatchMode):
        def __init__(self):
            self.count = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func in (torch.ops.aten.nonzero.default, torch.ops.aten.masked_select.default,
                        torch.ops.aten._local_scalar_dense.default):
                self.count[str(func)] += 1
            return func(*args, **(kwargs or {}))

    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    reference_indices = None
    active_width = None
    if known_width:
        if kind != "fineweb" or labels.size(0) != 1:
            raise ValueError("A known compaction width requires a single FineWeb row")
        reference_indices = indices
        active_width = int(prompt.sum().item()) + sft.route_slot_count(indices[1].numel(), .30)
    model.checkpoint_middle_threshold = float("inf")
    traces = {}
    with retained_delta_scope(model.modules()) as (retain, calls, source):
        retain(True)
        report = compare_training(model, batch, kind, seed, lambda _: None, measure_memory=True,
                                  timed_repeats=5, reference_indices=reference_indices,
                                  candidate_indices=indices, candidate_width=active_width)
        for name, selected, width in (("reference", reference_indices, None), ("precomputed", indices, active_width)):
            torch.manual_seed(seed)
            with CountMaskOps() as trace:
                replay(model, batch, kind, token_indices=selected, active_width=width)
            traces[name] = dict(trace.count)
    if not calls or not sum(traces["reference"].values()) > sum(traces["precomputed"].values()):
        raise RuntimeError("The precomputed selection did not reduce mask selection calls")
    return dict(source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                valid_tokens=indices[0].numel(), decode_tokens=indices[1].numel(), active_width=active_width,
                mask_op_calls=traces, **report)


def compare_route_width_prefetch(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope

    if kind != "math" or batch[0].size(0) < 2:
        raise ValueError("The timing probe needs a multirow math microbatch")
    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    model.checkpoint_middle_threshold = float("inf")
    with (retained_delta_scope(model.modules()) as (retain, calls, source),
          patch.object(model, "prefetch_route_width", False)):
        retain(True)
        report = compare_training(
            model, batch, kind, seed, lambda enabled: setattr(model, "prefetch_route_width", enabled),
            reference_indices=indices, candidate_indices=indices, timed_repeats=7, measure_memory=True,
        )
    if not calls:
        raise RuntimeError("The retained FLA path did not execute")
    return dict(fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()), **report)


def audit_writer_graph_updates(model, batches, seed, select):
    writer_parameters = tuple((name, param) for name, param in model.named_parameters()
                              if name.startswith(("embed_tokens.", "writer.")))
    initial = [param.detach().cpu() for _, param in writer_parameters]
    data = [(batch, sft.build_token_indices(batch[1].cpu(), batch[2].cpu(), batch[1].device))
            for batch in batches]
    if torch.equal(data[0][0][0], data[1][0][0]):
        raise ValueError("The Writer graph audit needs two different token batches")
    input_sha256 = named_tensor_sha256(enumerate(tensor for batch in batches for tensor in batch))
    optimizer = torch.optim.SGD((param for _, param in writer_parameters), lr=0.015625)
    interleaved = model.forward_interleaved_from_writer
    routes = []

    def capture(hidden, rotary, positions, mask, **kwargs):
        routes.append(mask.detach().clone())
        return interleaved(hidden, rotary, positions, mask, **kwargs)

    runs = []
    with patch.object(model, "forward_interleaved_from_writer", capture):
        for active in (False, True):
            with torch.no_grad():
                for (_, param), original in zip(writer_parameters, initial, strict=True):
                    param.copy_(original)
            select(active)
            run = []
            for update in range(2):
                model.zero_grad(set_to_none=True)
                routes.clear()
                losses = []
                for index, (batch, indices) in enumerate(data):
                    torch.manual_seed(seed + update * len(data) + index)
                    metrics = replay(model, batch, "math", token_indices=indices, reset_gradients=False)
                    losses.append({key: metrics[key] for key in ("loss", "supervised", "deep", "short", "inter")})
                gradients = named_tensor_sha256((name, param.grad) for name, param in model.named_parameters())
                optimizer.step()
                run.append(dict(losses=losses, routes=named_tensor_sha256(enumerate(routes)), gradients=gradients,
                                updated_writer=named_tensor_sha256(writer_parameters)))
            runs.append(run)
    if runs[0][0]["updated_writer"] == runs[0][1]["updated_writer"]:
        raise RuntimeError("The graph audit requires in-place parameter updates")
    inputs_unchanged = input_sha256 == named_tensor_sha256(enumerate(tensor for batch in batches for tensor in batch))
    return dict(eager=runs[0], graph=runs[1], inputs_unchanged=inputs_unchanged,
                exact=runs[0] == runs[1] and inputs_unchanged, updates=2, micros_per_update=len(data))


def compare_graphed_writer(model, batch, kind, seed, table, update_batch=None, *, guard_gradients=False,
                           capture_embedding=True):
    from qwen_fla_retain_probe import retained_delta_scope

    if table is not None:
        load_gemm_table(table)
    ids, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    model.checkpoint_middle_threshold = float("inf")
    with (ExitStack() as stack,
          retained_delta_scope(model.modules()) as (retain, calls, source),
          patch.object(model, "prefetch_route_width", kind == "math")):
        retain(True)
        _, select, stats = stack.enter_context(writer_graph_scope(
            model, ids, guard_gradients=guard_gradients, capture_embedding=capture_embedding
        ))
        if update_batch is None:
            report = compare_training(
                model, batch, kind, seed, select, reference_indices=indices, candidate_indices=indices,
                timed_repeats=7, measure_memory=True, graph_audit=True,
            )
        else:
            report = audit_writer_graph_updates(model, (batch, update_batch), seed, select)
    if not calls or stats["graph_dispatches"] == 0:
        raise RuntimeError("Expected retained FLA and CUDA Graph writer dispatches")
    return dict(fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()) if table is not None else 0,
                **stats, **report)


def compare_concurrent_readers(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope

    if kind != "math" or batch[0].size(0) < 2:
        raise ValueError("Concurrent Reader replay needs an early online route on a multirow batch")
    if getattr(model.config, "attention_dropout", 0) != 0:
        raise ValueError("The Reader replay requires attention dropout to be disabled")
    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    model.checkpoint_middle_threshold = float("inf")
    side = torch.cuda.Stream(device=labels.device)
    ready = torch.cuda.Event()
    deep_short = model.forward_from_writer
    interleaved = model.forward_interleaved_from_writer
    concurrent = False
    dispatches = 0

    def prepare(*args, **kwargs):
        if concurrent:
            ready.record(torch.cuda.current_stream(labels.device))
        return deep_short(*args, **kwargs)

    def interleave(hidden, rotary, positions, mask, *, active_width=None):
        nonlocal dispatches
        if not concurrent:
            return interleaved(hidden, rotary, positions, mask, active_width=active_width)
        if active_width is None:
            raise ValueError("Route width and mask must be ready before submitting the two Reader branches")
        main = torch.cuda.current_stream(labels.device)
        side.wait_event(ready)
        for tensor in (hidden, *rotary, positions, mask):
            tensor.record_stream(side)
        with torch.cuda.stream(side):
            result = interleaved(hidden, rotary, positions, mask, active_width=active_width)
        main.wait_stream(side)
        result.record_stream(main)
        dispatches += 1
        return result

    def select(enabled):
        nonlocal concurrent
        concurrent = enabled

    with (retained_delta_scope(model.modules()) as (retain, calls, source),
          patch.object(model, "prefetch_route_width", True),
          patch.object(model, "forward_from_writer", prepare),
          patch.object(model, "forward_interleaved_from_writer", interleave)):
        retain(True)
        report = compare_training(
            model, batch, kind, seed, select, reference_indices=indices, candidate_indices=indices,
            timed_repeats=7, measure_memory=True,
        )
    if not calls or not dispatches:
        raise RuntimeError("Both the retained FLA path and concurrent Reader scheduling must run")
    return dict(fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                concurrent_dispatches=dispatches, **report)


def compare_vocab_chunk(model, batch, kind, seed, chunk, table):
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    with retained_delta_scope(model.modules()) as (select, calls, source):
        select(True)
        report = compare_training(model, batch, kind, seed, lambda _: None,
                                  measure_memory=True, candidate_chunk=chunk, timed_repeats=5)
    if not calls:
        raise RuntimeError("FLA retention did not run on this workload")
    return dict(control_chunk=512, candidate_chunk=chunk, gemm_table_entries=len(tunable.get_results()),
                retention_dispatches=sum(calls.values()), fla_source_sha256=source, **report)


def compare_sparse_short_kl(model, batch, kind, seed, table, *, precomputed=False):
    from qwen_fla_retain_probe import retained_delta_scope
    from qwen_sparse_kl_train_probe import sparse_short_terms

    load_gemm_table(table)
    original = sft.short_kl_terms
    supervised_shapes = Counter()
    token_indices = None
    active_width = None
    if precomputed:
        _, labels, prompt = batch
        token_indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
        model.checkpoint_middle_threshold = float("inf")
        if kind == "fineweb" and labels.size(0) == 1:
            active_width = int(prompt.sum().item()) + sft.route_slot_count(token_indices[1].numel(), .30)

    def candidate(hidden, weight, indices, target, gold):
        if hidden.dtype != torch.bfloat16 or weight.size(0) != 248320 or indices.size(1) != 64:
            raise ValueError("The sparse short-path replay requires the BF16 4B grouped KL layout")
        supervised_shapes[hidden.size(0)] += 1
        return sparse_short_terms(hidden, weight, indices, target, gold)

    def select(enabled):
        sft.short_kl_terms = candidate if enabled else original

    with (retained_delta_scope(model.modules()) as (retain, calls, source),
          patch.object(sft, "short_kl_terms", original)):
        retain(True)
        report = compare_training(model, batch, kind, seed, select, measure_memory=True, timed_repeats=5,
                                  reference_indices=token_indices, candidate_indices=token_indices,
                                  reference_width=active_width, candidate_width=active_width)
    if not calls or not supervised_shapes:
        raise RuntimeError("The retained FLA or sparse short-path probe did not run")
    return dict(gemm_table_entries=len(tunable.get_results()), retention_dispatches=sum(calls.values()),
                fla_source_sha256=source, sparse_kl_rows=dict(supervised_shapes),
                precomputed_token_indices=precomputed, active_width=active_width, **report)


class PairedGateUp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, gate, up, packed):
        ctx.save_for_backward(hidden, gate, up)
        if packed is None:
            return F.linear(hidden, gate), F.linear(hidden, up)
        return F.linear(hidden, packed).split(gate.size(0), dim=-1)

    @staticmethod
    def backward(ctx, dgate, dup):
        hidden, gate, up = ctx.saved_tensors
        gate_gradient = dgate.reshape(-1, gate.size(0))
        up_gradient = dup.reshape(-1, up.size(0))
        d_hidden = (up_gradient @ up + gate_gradient @ gate).view_as(hidden)
        joint_gradient = torch.cat((gate_gradient, up_gradient), dim=-1)
        d_gate, d_up = (joint_gradient.T @ hidden.reshape(-1, hidden.size(-1))).split(gate.size(0))
        return d_hidden, d_gate, d_up, None


def compare_paired_gate_up(model, batch, kind, seed, mode):
    modules = [module for module in model.modules()
               if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn"))]
    if not modules:
        raise RuntimeError("No SwiGLU projections found in the loaded model")
    calls = Counter()

    def candidate(module, packed):
        def forward(hidden):
            calls[tuple(hidden.shape)] += 1
            gate, up = PairedGateUp.apply(hidden, module.gate_proj.weight, module.up_proj.weight, packed)
            return module.down_proj(module.act_fn(gate) * up)
        return forward

    forwards = []
    for module in modules:
        gate, up = module.gate_proj, module.up_proj
        if gate.bias is not None or up.bias is not None or gate.weight.shape != up.weight.shape:
            raise ValueError("Paired Gate/Up requires equal bias-free projections")
        packed = None
        if mode == "forward-and-weight":
            with torch.no_grad():
                packed = torch.cat((gate.weight, up.weight))
                gate_storage, up_storage = packed.split(gate.out_features)
                gate.weight.set_(gate_storage)
                up.weight.set_(up_storage)
        forwards.append((module, module.forward, candidate(module, packed)))

    def select(enabled):
        for module, reference, alternate in forwards:
            module.forward = alternate if enabled else reference

    with ExitStack() as stack:
        for module, reference, _ in forwards:
            stack.enter_context(patch.object(module, "forward", reference))
        report = compare_training(model, batch, kind, seed, select)
    if not calls:
        raise RuntimeError("The replay did not exercise the paired Gate/Up path")
    return dict(mode=mode, projection_modules=len(modules),
                paired_shapes=[dict(shape=shape, calls=count) for shape, count in sorted(calls.items())],
                **report)


def compare_deferred_projections(model, batch, kind, seed, table, *, selection, keep_final_down=False,
                                 copy_down_gradient=False):
    from qwen_fla_retain_probe import retained_delta_scope
    from qwen_sft_deferred_projection_probe import deferred_projection_scope

    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    model.checkpoint_middle_threshold = float("inf")
    with (retained_delta_scope(model.modules()) as (retain, _, source),
          deferred_projection_scope(model, selection, keep_final_down=keep_final_down,
                                    copy_down_gradient=copy_down_gradient) as (select, prepare, finish, queue)):
        retain(True)
        report = compare_training(model, batch, kind, seed, select, measure_memory=True,
                                  reference_indices=indices, candidate_indices=indices, timed_repeats=7,
                                  candidate_finish_backward=finish, candidate_prepare_backward=prepare)

        def accumulated(enabled):
            select(enabled)
            values = []
            for index in range(2):
                torch.manual_seed(seed + index)
                metrics = replay(model, batch, kind, token_indices=indices, reset_gradients=index == 0,
                                 prepare_backward=prepare if enabled else None,
                                 finish_backward=finish if enabled else None)
                values.append([metrics[key] for key in ("loss", "deep", "short", "inter")])
            return values, named_tensor_sha256((name, p.grad) for name, p in model.named_parameters())

        if selection == "all-and-vocab":
            real, reference = accumulated(False)
            optimized, candidate = accumulated(True)
            report["two_microbatch_accumulation"] = dict(loss_equal=real == optimized,
                                                         gradient_sha256=[reference, candidate])
    if not queue.calls:
        raise RuntimeError("The deferred weight-gradient queue was not exercised")
    return dict(projection_group=selection, keep_final_down=keep_final_down, copy_down_gradient=copy_down_gradient,
                deferred_weight_calls=queue.calls,
                retained_fla_sha256=source, **report)


def compare_lookup_swiglu(model, batch, kind, seed, table, *, full_backward=False):
    from qwen_fla_retain_probe import retained_delta_scope
    from qwen_swiglu_lookup_probe import LookupSwiGLU, build_lookup, build_derivative_lookup, lookup_swiglu_scope

    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    width = None
    if kind == "fineweb" and labels.size(0) == 1:
        width = int(prompt.sum().item()) + sft.route_slot_count(indices[1].numel(), .30)
    model.checkpoint_middle_threshold = float("inf")
    lookup = build_lookup(labels.device)
    derivative = build_derivative_lookup(labels.device) if full_backward else None
    gate = torch.arange(65536, dtype=torch.int32, device=labels.device).to(torch.int16).view(torch.bfloat16)
    finite = gate.isfinite()
    gate = gate[finite].requires_grad_()
    up = torch.randn_like(gate).requires_grad_()
    incoming = torch.randn_like(gate)
    reference = F.silu(gate) * up
    candidate = LookupSwiGLU.apply(gate, up, lookup, derivative)
    reference_grad = torch.autograd.grad(reference, (gate, up), incoming)
    candidate_grad = torch.autograd.grad(candidate, (gate, up), incoming)
    bit_mismatches = [int((before.view(torch.int16) != after.view(torch.int16)).count_nonzero())
                      for before, after in zip((reference, *reference_grad), (candidate, *candidate_grad),
                                               strict=True)]

    with (retained_delta_scope(model.modules()) as (retain, retention_calls, source),
          lookup_swiglu_scope(model, full_backward=full_backward, enabled=False) as (select, calls)):
        retain(True)
        select(True)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.writer_features(batch[0])
        select(False)
        report = compare_training(
            model, batch, kind, seed, select, reference_indices=indices, candidate_indices=indices,
            reference_width=width, candidate_width=width, timed_repeats=7, measure_memory=True,
        )
    if not calls or not retention_calls:
        raise RuntimeError("The replay did not run both SwiGLU and retained FLA")
    return dict(fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                finite_gate_encodings=gate.numel(), standalone_bit_mismatches=bit_mismatches, full_backward=full_backward,
                swiglu_shapes=[dict(shape=shape, calls=count) for shape, count in sorted(calls.items())], **report)


def gated_norm_pullback(value, inverse_rms, activation, weight, unit, scaled, incoming):
    gradient = incoming.float()
    d_activation = gradient * scaled.float()
    d_scaled = (gradient * activation).to(scaled.dtype)
    d_unit = (d_scaled * weight).float()
    return d_unit * inverse_rms, d_unit * value, d_activation, d_scaled * unit


class GatedNormPointwise(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, inverse_rms, activation, weight, dtype, fused, pullback):
        output, unit, scaled = fused(value, inverse_rms, activation, weight, dtype)
        ctx.save_for_backward(value, inverse_rms, activation, weight, unit, scaled)
        ctx.pointwise_backward = pullback
        return output

    @staticmethod
    def backward(ctx, incoming):
        value, inverse_rms, activation, weight, unit, scaled = ctx.saved_tensors
        d_value, rms_terms, d_activation, weight_terms = ctx.pointwise_backward(
            value, inverse_rms, activation, weight, unit, scaled, incoming)
        d_rms = rms_terms.sum_to_size(inverse_rms.shape)
        d_weight = weight_terms.sum_to_size(weight.shape)
        return d_value, d_rms, d_activation, d_weight, None, None, None


def compare_compiled_gdn_norm(model, batch, kind, seed, mode, pin_route):
    from torch._inductor import config as inductor_config

    norms = [layer.norm for layer in model.modules()
             if hasattr(layer, "in_proj_a") and hasattr(layer, "in_proj_qkv")]
    if not norms or any(norm.activation != "silu" for norm in norms):
        raise ValueError("Expected the SiLU-gated normalization from Qwen3.5 DeltaNet")

    def normalize(hidden, gate, weight, epsilon):
        value = hidden.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon)
        scaled = weight * value.to(hidden.dtype)
        return (scaled * F.silu(gate.float())).to(hidden.dtype)

    @torch.compile(fullgraph=True, dynamic=True)
    def pointwise(hidden, inverse_rms, activation, weight, dtype):
        unit = (hidden.float() * inverse_rms).to(dtype)
        return (weight * unit * activation).to(dtype)

    @torch.compile(fullgraph=True, dynamic=True)
    def pointwise_with_saved(value, inverse_rms, activation, weight, dtype):
        unit = (value * inverse_rms).to(dtype)
        scaled = weight * unit
        return (scaled * activation).to(dtype), unit, scaled

    pullback = gated_norm_pullback
    if mode == "compiled-backward-pointwise":
        pullback = torch.compile(pullback, fullgraph=True, dynamic=True)

    if mode == "full":
        apply_norm = torch.compile(normalize, fullgraph=True, dynamic=True)
    else:
        def apply_norm(hidden, gate, weight, epsilon):
            value = hidden.float()
            inverse_rms = torch.rsqrt(value.square().mean(-1, keepdim=True) + epsilon)
            activation = F.silu(gate.float())
            if mode in ("native-backward", "compiled-backward-pointwise"):
                return GatedNormPointwise.apply(value, inverse_rms, activation, weight,
                                                hidden.dtype, pointwise_with_saved, pullback)
            # Share the FP32 cast with the RMS branch so its gradients add before rounding.
            output_input = value if mode == "shared-cast" else hidden
            return pointwise(output_input, inverse_rms, activation, weight, hidden.dtype)

    calls = Counter()
    forwards = []
    for norm in norms:
        def fused(hidden, gate, *, norm=norm):
            calls[tuple(hidden.shape)] += 1
            return apply_norm(hidden, gate, norm.weight, norm.variance_epsilon)
        forwards.append((norm, norm.forward, fused))

    def select(enabled):
        for norm, reference, alternate in forwards:
            norm.forward = alternate if enabled else reference

    with ExitStack() as stack:
        stack.enter_context(inductor_config.patch(emulate_precision_casts=True))
        for norm, reference, _ in forwards:
            stack.enter_context(patch.object(norm, "forward", reference))
        if pin_route:
            original = model.build_auto_active_mask
            active = []

            def capture(*args, **kwargs):
                mask = original(*args, **kwargs)
                active.append(mask.detach())
                return mask

            torch.manual_seed(seed)
            with patch.object(model, "build_auto_active_mask", capture):
                replay(model, batch, kind)
            route, = active
            stack.enter_context(patch.object(model, "build_auto_active_mask", lambda *args, **kwargs: route))
        report = compare_training(model, batch, kind, seed, select)
    if not calls:
        raise RuntimeError("The replay did not exercise the compiled DeltaNet normalization")
    return dict(mode=mode, pin_route=pin_route, modules=len(norms),
                norm_shapes=[dict(shape=shape, calls=count) for shape, count in sorted(calls.items())], **report)


def compare_paired_tail(model, batch, kind, seed):
    original = model.forward_from_writer

    def paired(h_writer, rotary, positions, *, dual=True, prompt_mask=None):
        if not dual:
            return original(h_writer, rotary, positions, dual=dual, prompt_mask=prompt_mask)
        length = h_writer.size(1)
        use_ckpt = model.training and length > model.long_seq_ckpt_threshold
        h_mid = run_layer_range(model.middle, h_writer, rotary, positions, cache=None,
                                grad_ckpt=use_ckpt or model.should_checkpoint_middle(length))
        h_short = torch.where(prompt_mask.unsqueeze(-1), h_mid, h_writer) if prompt_mask is not None else h_writer
        packed = run_layer_range(model.tail, torch.cat((h_mid, h_short)),
                                 tuple(torch.cat((part, part)) for part in rotary),
                                 torch.cat((positions, positions)), cache=None, grad_ckpt=use_ckpt)
        return model.norm(packed).chunk(2)

    def select(enabled):
        model.forward_from_writer = paired if enabled else original

    with patch.object(model, "forward_from_writer", original):
        return compare_training(model, batch, kind, seed, select)


def compare_tripled_tail(model, batch, kind, seed, table, *, split_projections=False):
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    if model.pack_middle:
        raise ValueError("Use the SFT rectangular middle path for the triple-tail comparison")
    model.checkpoint_middle_threshold = float("inf")
    mode = "split-projections" if split_projections else "packed"
    before = model.online_tail_batches, model.online_tail_split_projections
    with (retained_delta_scope(model.modules()) as (retain, _fla_calls, source),
          patch.object(model, "prefetch_route_width", False), patch.object(model, "online_tail_mode", "separate")):
        retain(True)
        report = compare_training(model, batch, kind, seed,
                                  lambda enabled: setattr(model, "online_tail_mode", mode if enabled else "separate"),
                                  reference_indices=indices, candidate_indices=indices, timed_repeats=7,
                                  measure_memory=True, observe_mask_at="interleaved_middle_features")
    calls = model.online_tail_batches - before[0]
    split_calls = model.online_tail_split_projections - before[1]
    if not calls:
        raise RuntimeError("The triple-tail replay did not dispatch the packed path")
    if split_projections and not split_calls:
        raise RuntimeError("The packed Tail did not use the original projection shapes")
    return dict(triple_tail_forwards=calls, fla_source_sha256=source, gemm_table_entries=len(tunable.get_results()),
                split_projection_calls=split_calls, **report)


def compare_compact_math_ffn(model, batch, kind, seed, table):
    from qwen_fla_retain_probe import retained_delta_scope

    load_gemm_table(table)
    if kind != "math" or model.pack_middle:
        raise ValueError("Compact FFN replay requires a rectangular math microbatch")
    _, labels, prompt = batch
    labels_cpu, prompt_cpu = labels.cpu(), prompt.cpu()
    indices = sft.build_token_indices(labels_cpu, prompt_cpu, labels.device)
    positions = torch.arange(labels.size(1)).expand(labels.shape)
    ends = positions.masked_fill((labels_cpu == -100) & ~prompt_cpu, -1).amax(1)
    keep = (positions <= ends[:, None]).flatten().nonzero(as_tuple=True)[0].to(labels.device)
    compact_rows = keep.numel()
    if not 0 < compact_rows < labels.numel():
        raise ValueError("The math microbatch must contain both valid tokens and right padding")
    model.checkpoint_middle_threshold = float("inf")
    model.long_seq_ckpt_threshold = float("inf")
    enabled = False
    interleaved = False
    calls = Counter()

    def select(active):
        nonlocal enabled
        enabled = active

    original_interleaved = model.forward_interleaved_from_writer

    def track_interleaved(*args, **kwargs):
        nonlocal interleaved
        interleaved = True
        try:
            return original_interleaved(*args, **kwargs)
        finally:
            interleaved = False

    def wrap(forward, group):
        def run(hidden):
            if not enabled or (group == "middle" and interleaved) or hidden.shape[:2] != labels.shape:
                return forward(hidden)
            calls[group] += 1
            active = hidden.flatten(0, 1).index_select(0, keep)
            output = forward(active)
            shaped = output.new_zeros((labels.numel(), output.size(-1))).index_copy_(0, keep, output)
            return shaped.view(*labels.shape, output.size(-1))

        return run

    with ExitStack() as stack:
        retain, _fla_calls, source = stack.enter_context(retained_delta_scope(model.modules()))
        retain(True)
        stack.enter_context(patch.object(model, "prefetch_route_width", False))
        stack.enter_context(patch.object(model, "forward_interleaved_from_writer", track_interleaved))
        for name in ("writer", "middle", "tail"):
            for block in getattr(model, name):
                stack.enter_context(patch.object(block.mlp, "forward", wrap(block.mlp.forward, name)))
        report = compare_training(model, batch, kind, seed, select, reference_indices=indices,
                                  candidate_indices=indices, timed_repeats=7, measure_memory=True)
    return dict(dense_positions=labels.numel(), compact_positions=compact_rows,
                compact_ffn_calls=dict(calls), fla_source_sha256=source, **report)


def compare_grouped_delta(model, batch, kind, seed, table, *, layout):
    import importlib
    import inspect
    from tempfile import TemporaryDirectory
    from textwrap import dedent

    from qwen_fla_gva_grad_probe import make_grouped_op
    from qwen_fla_retain_probe import make_variant, replace_once

    load_gemm_table(table)
    _, labels, prompt = batch
    indices = sft.build_token_indices(labels.cpu(), prompt.cpu(), labels.device)
    model.checkpoint_middle_threshold = float("inf")
    blocks = [layer.linear_attn for group in (model.writer, model.middle, model.tail) for layer in group
              if hasattr(layer, "linear_attn")]
    original = inspect.unwrap(type(blocks[0]).forward)
    code = dedent(inspect.getsource(original))
    code = replace_once(code, "    if self.num_v_heads // self.num_k_heads > 1:\n",
                        "    if cache_params is not None and self.num_v_heads // self.num_k_heads > 1:\n")
    code = replace_once(code, "torch_chunk_gated_delta_rule(\n", "run_delta(\n            cache_params,\n")
    fla = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    source = Path(fla.__file__).read_text()
    calls = Counter()

    with TemporaryDirectory(prefix="skipllm-sft-grouped-delta-") as tmp, ExitStack() as stack:
        baseline = make_variant(source, Path(tmp) / "baseline.py")
        trial = make_grouped_op(fla, source, Path(tmp) / "grouped.py", layout=layout)

        def run_delta(cache, query, key, value, **kwargs):
            if cache is not None:
                return baseline(query, key, value, **kwargs)
            if query.size(2) * 2 != value.size(2):
                raise RuntimeError("Expected the original 16 Q/K heads with 32 value heads")
            calls[tuple(query.shape)] += 1
            return trial(query, key, value, **kwargs)

        namespace = dict(original.__globals__, run_delta=run_delta)
        exec(compile(code, inspect.getfile(original), "exec"), namespace)
        stack.enter_context(patch.dict(original.__globals__, torch_chunk_gated_delta_rule=baseline))
        forwards = [stack.enter_context(patch.object(block, "forward", block.forward)) for block in blocks]
        candidate = namespace["forward"]

        def select(enabled):
            for block, forward in zip(blocks, forwards, strict=True):
                block.forward = candidate.__get__(block) if enabled else forward

        report = compare_training(model, batch, kind, seed, select, measure_memory=True,
                                  reference_indices=indices, candidate_indices=indices, timed_repeats=7)
        if layout == "paired_local":
            kernel_times = []
            for enabled, prefix in [(False, "chunk_bwd_kernel_dv_local"), (True, "paired_local_dv")]:
                select(enabled)
                torch.manual_seed(seed)
                trace = matched_kernel_trace(model, batch, kind, None)
                local = {name: value for name, value in trace["kernels"].items() if prefix in name}
                if not local:
                    raise RuntimeError(f"No GPU dispatches matched {prefix}")
                kernel_times.append(dict(local_dv_ms=sum(local.values()), all_backward_ms=trace["total_ms"],
                                         kernels=local))
            report["backward_kernel_trace"] = kernel_times
    if not calls:
        raise RuntimeError("The grouped DeltaNet kernels did not run")
    return dict(backward_layout=layout, fla_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                grouped_calls={str(k): v for k, v in calls.items()}, **report)


def compare_vocab_alignment(model, batch, kind, seed, alignment):
    original = F.linear
    vocab_weight = model.embed_weight
    padded_shapes = Counter()

    def padded(hidden, weight, bias=None):
        if weight is vocab_weight and hidden.ndim == 2:
            rows = hidden.size(0)
            extra = -rows % alignment
            if extra:
                padded_shapes[(rows, rows + extra)] += 1
                return original(F.pad(hidden, (0, 0, 0, extra)), weight, bias)[:rows]
        return original(hidden, weight, bias)

    def select(enabled):
        F.linear = padded if enabled else original

    with patch.object(F, "linear", original):
        report = compare_training(model, batch, kind, seed, select)
    if not padded_shapes:
        raise ValueError("The replay did not exercise the vocabulary padding path")
    return dict(alignment=alignment, padded_shapes=[dict(rows=a, padded_rows=b, calls=count)
                                                   for (a, b), count in sorted(padded_shapes.items())], **report)


def normalized_deep_targets(logits, gold, *, guard=True):
    normalized = F.log_softmax(logits, dim=-1)
    ce = F.nll_loss(normalized, gold, reduction="none")
    with torch.no_grad():
        indices = logits.topk(64, sorted=False).indices
        top = normalized.gather(1, indices)
        mass = top.exp().sum(1)
        tail = torch.log1p(-mass.clamp(max=1 - 1e-7))
        targets = torch.cat((top, tail[:, None]), dim=1)
        if guard:
            # At high top-k mass, log(1 - mass) amplifies normalizer rounding.
            peaked = (mass > TAIL_GUARD_MASS).nonzero(as_tuple=True)[0]
            if peaked.numel():
                reference, _ = grouped_log_probs(logits.index_select(0, peaked), indices.index_select(0, peaked))
                targets.index_copy_(0, peaked, reference)
    return ce, indices, targets


def compare_deep_normalizer(model, batch, kind, seed):
    original = cot_sft.deep_ce_targets_from_logits

    def select(enabled):
        function = normalized_deep_targets if enabled else original
        cot_sft.deep_ce_targets_from_logits = sft.deep_ce_targets_from_logits = function

    with (patch.object(cot_sft, "deep_ce_targets_from_logits", original),
          patch.object(sft, "deep_ce_targets_from_logits", original)):
        report = compare_training(model, batch, kind, seed, select)

    errors = []

    def record(logits, gold):
        baseline = original(logits, gold)
        with torch.no_grad():
            candidate = normalized_deep_targets(logits, gold)
            errors.append(dict(rows=logits.size(0), indices_exact=torch.equal(baseline[1], candidate[1]),
                               ce_abs=float((baseline[0] - candidate[0]).abs().max()),
                               top_abs=float((baseline[2][:, :-1] - candidate[2][:, :-1]).abs().max()),
                               tail_abs=float((baseline[2][:, -1] - candidate[2][:, -1]).abs().max())))
        return baseline

    torch.manual_seed(seed)
    with (patch.object(cot_sft, "deep_ce_targets_from_logits", record),
          patch.object(sft, "deep_ce_targets_from_logits", record)):
        replay(model, batch, kind)
    if not errors:
        raise RuntimeError("The selected batch did not exercise the deep normalizer")
    return dict(tail_guard_mass=TAIL_GUARD_MASS, logits_audit=errors, **report)


def matched_kernel_trace(model, batch, kind, noise):
    profiler = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA])
    replay(model, batch, kind, trace=True, router_noise=noise, backward_profile=profiler)
    durations = defaultdict(float)
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            durations[event.name] += event.time_range.elapsed_us() / 1000
    if not durations:
        raise RuntimeError("The profiler captured no GPU events")
    return dict(phase="backward", total_ms=sum(durations.values()),
                kernels=dict(sorted(durations.items(), key=lambda x: -x[1])))


def matched_timing(model, batch, kind, seed, fixed_route=False, profile=False):
    labels, prompt = batch[1:]
    decode_indices = ((labels != -100) & ~prompt).flatten().nonzero(as_tuple=True)[0]
    decode = decode_indices.numel()
    noise = torch.randn(decode, generator=torch.Generator().manual_seed(seed)).to(labels.device)
    route_context = nullcontext()
    if fixed_route:
        pinned = prompt.clone()
        if decode:
            count = max(1, round(0.30 * decode))
            pinned.view(-1)[decode_indices[noise.cpu().topk(count).indices.to(labels.device)]] = True
        route_context = patch.object(model, "build_auto_active_mask", lambda *args, **kwargs: pinned)

    interleaved = model.forward_interleaved_from_writer
    masks = []

    def capture(h, rotary, position, mask):
        masks.append(mask.detach())
        return interleaved(h, rotary, position, mask)

    with route_context:
        for _ in range(4):
            replay(model, batch, kind, router_noise=noise)
        trials = [replay(model, batch, kind, router_noise=noise) for _ in range(9)]
        with patch.object(model, "forward_interleaved_from_writer", capture):
            replay(model, batch, kind, router_noise=noise)
        kernel_trace = matched_kernel_trace(model, batch, kind, noise) if profile else None
    mask = masks[0].cpu()
    hashes = [hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for t in (*batch, mask)]
    return dict(trials=trials, active_by_row=mask.sum(1).tolist(), input_hashes=hashes[:3], mask_hash=hashes[3],
                fixed_route=fixed_route,
                kernel_trace=kernel_trace,
                noise_hash=hashlib.sha256(noise.cpu().numpy().tobytes()).hexdigest(),
                forward_ms=median(t["forward_ms"] for t in trials), backward_ms=median(t["backward_ms"] for t in trials),
                total_ms=median(t["forward_ms"] + t["backward_ms"] for t in trials),
                max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), hip=torch.version.hip,
                cuda=torch.version.cuda)


class TraceGemmShapes(TorchDispatchMode):
    def __init__(self):
        self.calls = defaultdict(list)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func not in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            return func(*args, **(kwargs or {}))
        left, right = args[-2:]
        if left.dtype != torch.bfloat16 or not left.is_cuda:
            return func(*args, **(kwargs or {}))
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        result = func(*args, **(kwargs or {}))
        end.record()
        key = (str(func), tuple(left.shape), left.stride(), tuple(right.shape), right.stride(), result.stride())
        self.calls[key].append((start, end))
        return result

    def summary(self):
        records = []
        for (op, left, left_stride, right, right_stride, out_stride), events in self.calls.items():
            records.append(dict(op=op, left=left, left_stride=left_stride, right=right,
                                right_stride=right_stride, out_stride=out_stride, calls=len(events),
                                ms=sum(start.elapsed_time(end) for start, end in events)))
        if not records:
            raise RuntimeError("No BF16 matrix products captured")
        return sorted(records, key=lambda row: row["ms"], reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--kind", choices=("math", "fineweb"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3417)
    parser.add_argument("--math-width", type=int)
    parser.add_argument("--math-labels", type=int)
    parser.add_argument("--gemm-profile-table", type=Path, help="Load the table for an instrumented GEMM replay")
    parser.add_argument("--audit-graphed-writer-updates", action="store_true")
    parser.add_argument("--guard-graphed-writer-gradients", action="store_true")
    parser.add_argument("--writer-graph-eager-embedding", action="store_true")
    parser.add_argument("--fixed-route", action="store_true", help="Use an identical interleave mask on both backends")
    parser.add_argument("--matched-kernel-trace", action="store_true", help="Trace a separate backward pass after timing")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-blas", action="store_true")
    mode.add_argument("--trace-gemm-shapes", action="store_true")
    mode.add_argument("--compare-gemm-table", type=Path)
    mode.add_argument("--compare-fla-recurrence", type=int, nargs=6,
                      metavar=("FWD_BV", "FWD_WARPS", "FWD_STAGES", "BWD_BV", "BWD_WARPS", "BWD_STAGES"))
    mode.add_argument("--compare-fla-query-key", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-fla-wy", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-paired-gate-up", choices=("weight", "forward-and-weight"))
    mode.add_argument("--compare-deferred-projections", type=Path, metavar="GEMM_TABLE")
    parser.add_argument("--deferred-projection-group", choices=("gate-up", "down", "all", "vocab", "all-and-vocab"),
                        default="gate-up")
    parser.add_argument("--keep-final-down-backward", action="store_true")
    parser.add_argument("--copy-deferred-down-gradient", action="store_true")
    mode.add_argument("--compare-fla-retention", action="store_true")
    mode.add_argument("--compare-sparse-embedding", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-fla-state", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-compiled-gdn-norm", nargs="?", const="full",
                      choices=("full", "pointwise", "shared-cast", "native-backward", "compiled-backward-pointwise"))
    parser.add_argument("--pin-reference-route", action="store_true")
    mode.add_argument("--compare-paired-tail", action="store_true")
    mode.add_argument("--compare-tripled-tail", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-tripled-tail-split", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-compact-math-ffn", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-grouped-delta", type=Path, metavar="GEMM_TABLE")
    parser.add_argument("--grouped-delta-layout", choices=("repeat_backward", "matched_local", "paired_local"),
                        default="repeat_backward")
    mode.add_argument("--compare-vocab-alignment", type=int)
    mode.add_argument("--compare-vocab-chunk", type=int)
    parser.add_argument("--vocab-chunk-table", type=Path)
    mode.add_argument("--compare-sparse-short-kl", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--replay-gemm-table", type=Path, metavar="GEMM_TABLE")
    parser.add_argument("--sparse-kl-precomputed", action="store_true")
    mode.add_argument("--compare-middle-checkpoints", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-token-indices", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-active-width", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-route-width-prefetch", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-graphed-writer", nargs="?", const="", metavar="GEMM_TABLE")
    mode.add_argument("--compare-concurrent-readers", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-lookup-swiglu", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-lookup-swiglu-backward", type=Path, metavar="GEMM_TABLE")
    mode.add_argument("--compare-deep-normalizer", action="store_true")
    mode.add_argument("--matched-timing", action="store_true")
    args = parser.parse_args()
    if args.sparse_kl_precomputed and not args.compare_sparse_short_kl:
        parser.error("--sparse-kl-precomputed requires --compare-sparse-short-kl")
    if args.compare_vocab_alignment is not None and args.compare_vocab_alignment < 2:
        parser.error("Vocabulary alignment must be at least two")
    if args.compare_vocab_chunk is not None and (
        args.compare_vocab_chunk not in (256, 768, 1024) or args.vocab_chunk_table is None
    ):
        parser.error("Vocabulary chunk comparisons require a chunk of 256, 768, or 1024 and a GEMM table")
    if args.gemm_profile_table is not None and not args.trace_gemm_shapes:
        parser.error("--gemm-profile-table requires --trace-gemm-shapes")
    if args.audit_graphed_writer_updates and (args.compare_graphed_writer is None or args.kind != "math"
                                             or args.math_width is None or args.math_labels is not None):
        parser.error("Writer update audits require a graph comparison and a fixed math width")
    if (args.guard_graphed_writer_gradients or args.writer_graph_eager_embedding) and args.compare_graphed_writer is None:
        parser.error("Writer graph options require a graph comparison")
    if (args.fixed_route or args.matched_kernel_trace) and not args.matched_timing:
        parser.error("--fixed-route and --matched-kernel-trace require --matched-timing")
    if args.pin_reference_route and not args.compare_compiled_gdn_norm:
        parser.error("--pin-reference-route requires --compare-compiled-gdn-norm")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device("cuda", 0)
    if args.matched_timing:
        check_timing_gpu()
    teacher = load_text_teacher(args.model)
    kernel = configure_delta_kernel(teacher, "native")
    model = NativeSkipLM(teacher, "dyn20_32", long_seq_ckpt_threshold=640)
    model.requires_grad_(True).to(device=device, dtype=torch.bfloat16).train()
    configure_fla_convolution(model, implementation=stock_forward_fla_backward)
    model.checkpoint_vocab = False
    model.checkpoint_middle_threshold = model.long_seq_ckpt_threshold
    model.long_seq_ckpt_threshold = float("inf")
    batch = load_batch(args.data, args.kind, args.seed, device, args.math_width, args.math_labels)
    if args.compare_blas:
        report = compare_blas(model, batch, args.kind, args.seed)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.replay_gemm_table:
        check_timing_gpu()
        report = replay_gemm_table(model, batch, args.kind, args.seed, args.replay_gemm_table)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_gemm_table:
        report = compare_tunable(model, batch, args.kind, args.seed, args.compare_gemm_table)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_fla_recurrence:
        report = compare_fla_recurrence(model, batch, args.kind, args.seed, args.compare_fla_recurrence)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_fla_query_key or args.compare_fla_wy:
        check_timing_gpu()
        phase = "query-key" if args.compare_fla_query_key else "wy"
        report = compare_fla_pullback(model, batch, args.kind, args.seed,
                                      args.compare_fla_query_key or args.compare_fla_wy, phase)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_paired_gate_up:
        report = compare_paired_gate_up(model, batch, args.kind, args.seed, args.compare_paired_gate_up)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_deferred_projections:
        report = compare_deferred_projections(model, batch, args.kind, args.seed, args.compare_deferred_projections,
                                              selection=args.deferred_projection_group,
                                              keep_final_down=args.keep_final_down_backward,
                                              copy_down_gradient=args.copy_deferred_down_gradient)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_fla_retention:
        report = compare_fla_retention(model, batch, args.kind, args.seed)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_sparse_embedding:
        check_timing_gpu()
        report = compare_sparse_embedding(model, batch, args.kind, args.seed, args.compare_sparse_embedding)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_fla_state:
        report = compare_fla_state(model, batch, args.kind, args.seed, args.compare_fla_state)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_middle_checkpoints:
        check_timing_gpu()
        report = compare_middle_checkpoints(model, batch, args.kind, args.seed, args.compare_middle_checkpoints)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_token_indices or args.compare_active_width:
        check_timing_gpu()
        report = compare_precomputed_token_indices(model, batch, args.kind, args.seed,
                                                   args.compare_token_indices or args.compare_active_width,
                                                   known_width=args.compare_active_width is not None)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_route_width_prefetch:
        check_timing_gpu()
        report = compare_route_width_prefetch(model, batch, args.kind, args.seed, args.compare_route_width_prefetch)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_graphed_writer is not None:
        check_timing_gpu()
        table = Path(args.compare_graphed_writer) if args.compare_graphed_writer else None
        update_batch = (load_batch(args.data, args.kind, args.seed, device, args.math_width, math_occurrence=1)
                        if args.audit_graphed_writer_updates else None)
        report = compare_graphed_writer(model, batch, args.kind, args.seed, table, update_batch,
                                       guard_gradients=args.guard_graphed_writer_gradients,
                                       capture_embedding=not args.writer_graph_eager_embedding)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        if args.audit_graphed_writer_updates and not report["exact"]:
            raise RuntimeError("The Writer graph changed one of the two accumulated updates")
        return
    if args.compare_concurrent_readers:
        check_timing_gpu()
        report = compare_concurrent_readers(model, batch, args.kind, args.seed, args.compare_concurrent_readers)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_lookup_swiglu or args.compare_lookup_swiglu_backward:
        check_timing_gpu()
        report = compare_lookup_swiglu(model, batch, args.kind, args.seed,
                                       args.compare_lookup_swiglu or args.compare_lookup_swiglu_backward,
                                       full_backward=args.compare_lookup_swiglu_backward is not None)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_compiled_gdn_norm:
        report = compare_compiled_gdn_norm(model, batch, args.kind, args.seed,
                                           args.compare_compiled_gdn_norm, args.pin_reference_route)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_compact_math_ffn:
        check_timing_gpu()
        report = compare_compact_math_ffn(model, batch, args.kind, args.seed, args.compare_compact_math_ffn)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_grouped_delta:
        report = compare_grouped_delta(model, batch, args.kind, args.seed, args.compare_grouped_delta,
                                       layout=args.grouped_delta_layout)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_tripled_tail or args.compare_tripled_tail_split:
        check_timing_gpu()
        report = compare_tripled_tail(model, batch, args.kind, args.seed,
                                      args.compare_tripled_tail or args.compare_tripled_tail_split,
                                      split_projections=args.compare_tripled_tail_split is not None)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_paired_tail:
        report = compare_paired_tail(model, batch, args.kind, args.seed)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_vocab_alignment:
        report = compare_vocab_alignment(model, batch, args.kind, args.seed, args.compare_vocab_alignment)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_vocab_chunk:
        report = compare_vocab_chunk(model, batch, args.kind, args.seed,
                                     args.compare_vocab_chunk, args.vocab_chunk_table)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_sparse_short_kl:
        if args.sparse_kl_precomputed:
            check_timing_gpu()
        report = compare_sparse_short_kl(model, batch, args.kind, args.seed, args.compare_sparse_short_kl,
                                         precomputed=args.sparse_kl_precomputed)
        if args.sparse_kl_precomputed:
            check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.compare_deep_normalizer:
        report = compare_deep_normalizer(model, batch, args.kind, args.seed)
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), **report))
        return
    if args.matched_timing:
        report = matched_timing(model, batch, args.kind, args.seed, fixed_route=args.fixed_route,
                                profile=args.matched_kernel_trace)
        check_timing_gpu()
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), delta_kernel=kernel, **report))
        return
    if args.trace_gemm_shapes:
        entries = 0
        if args.gemm_profile_table is not None:
            tunable.enable(True)
            tunable.tuning_enable(False)
            if not tunable.read_file(str(args.gemm_profile_table)) or not tunable.get_results():
                raise ValueError(f"No applicable GEMM entries in {args.gemm_profile_table}")
            entries = len(tunable.get_results())
        for _ in range(2):
            torch.manual_seed(args.seed)
            baseline = replay(model, batch, args.kind)
        torch.manual_seed(args.seed)
        with TraceGemmShapes() as trace:
            traced = replay(model, batch, args.kind, trace=True)
        for key in ("loss", "deep", "short", "inter", "supervised"):
            if traced[key] != baseline[key]:
                raise RuntimeError(f"GEMM instrumentation changed {key}: {traced[key]} vs {baseline[key]}")
        write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), table_entries=entries,
                                 baseline=baseline, traced=traced, gemms=trace.summary()))
        return

    for _ in range(3):
        replay(model, batch, args.kind)
    trials = [replay(model, batch, args.kind) for _ in range(5)]
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                          torch.profiler.ProfilerActivity.CUDA]) as prof:
        traced = replay(model, batch, args.kind, trace=True)

    kernel_us = defaultdict(float)
    counts = Counter()
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernel_us[event.name] += event.time_range.elapsed_us()
            counts[event.name] += 1
    if not kernel_us:
        raise RuntimeError("The profiler captured no GPU events")
    top = sorted(kernel_us, key=kernel_us.get, reverse=True)[:32]
    write_json(args.out, dict(kind=args.kind, shape=list(batch[0].shape), delta_kernel=kernel,
                             trials=trials, traced=traced,
                             forward_ms=median(t["forward_ms"] for t in trials),
                             backward_ms=median(t["backward_ms"] for t in trials),
                             max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                             kernel_ms=sum(kernel_us.values()) / 1e3,
                             kernel_dispatches=sum(counts.values()),
                             top_kernels=[dict(name=name, ms=kernel_us[name] / 1e3, calls=counts[name])
                                          for name in top]))


if __name__ == "__main__":
    main()

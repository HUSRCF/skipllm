"""Measure SFT phases and retain BF16 vocabulary projections for math batches."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch
from torch.nn import functional as F


def ce_from_bf16(logits, gold):
    return F.cross_entropy(logits.float(), gold, reduction="none")


@contextmanager
def probe_scope(sft, *, profile=False, save_math_projection=False, retain_math_fla=False,
                precompute_math_width=False, replay_projection_rows=0, ddp_bucket_mib=None,
                route_overlap=False, sparse_kl=None, compact_ce=False, compact_ce_audit=False,
                compact_ce_gold_fma=False, trace_gemm_update=None):
    stats = {"phases": [], "saved_projection_calls": 0, "saved_projection_rows": 0,
             "precomputed_math_widths": 0, "saved_replay_projection_rows": 0}
    if not any((profile, save_math_projection, retain_math_fla, precompute_math_width,
                replay_projection_rows, ddp_bucket_mib, route_overlap, sparse_kl, compact_ce, trace_gemm_update)):
        yield stats
        return

    if sparse_kl is not None:
        from qwen_sparse_kl_train_probe import sparse_short_terms

        stats["sparse_kl"] = {batch: {"chunks": 0, "rows": 0} for batch in ("math", "replay")}

    if compact_ce:
        from hard_ce_probe import CompactHardCE, RecomputedProjectionCE

        stats["compact_ce"] = {batch: {"chunks": 0, "rows": 0} for batch in ("math", "replay")}
        ce_arithmetic = "gold-fma" if compact_ce_gold_fma else False

    events = []
    update = 1
    trace = None
    current_batch = None
    waiting_for_backward = False
    save_current_projection = False
    retained_replay = {}
    retain_fla = None
    fla_calls = None
    wrapped_ddp = None
    route_targets = None
    forward_loss = sft.forward_loss_native_skip
    stock_checkpoint = sft.checkpoint
    from_logits = {
        sft.ce_only_terms: ce_from_bf16,
        sft.deep_ce_and_targets: lambda logits, gold: sft.deep_ce_targets_from_logits(logits.float(), gold),
        sft.short_kl_terms: lambda logits, *args: sft.short_kl_from_logits(logits.float(), *args),
    }

    @contextmanager
    def span(label):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            events.append((update, label, start, end))

    @wraps(forward_loss)
    def measured_loss(*args, **kwargs):
        nonlocal current_batch, save_current_projection, waiting_for_backward
        current_batch = "math" if kwargs["is_math_batch"] else "replay"
        waiting_for_backward = kwargs["training"]
        retained_replay.clear()
        if route_targets is not None:
            eligible = current_batch == "math" and kwargs["training"] and kwargs["token_indices"] is not None
            route_targets.begin_batch(kwargs["route_sizes"] if eligible else None)
        indices = kwargs.get("token_indices")
        save_current_projection = (save_math_projection and current_batch == "math"
                                   and indices is not None and indices[0].numel() <= 512)
        if retain_fla is not None:
            retain_fla(current_batch == "math")
        if precompute_math_width and current_batch == "math":
            prompt = args[4]
            if prompt.size(0) != 1 or indices is None:
                raise ValueError("Known math route widths require one row and precomputed indices")
            # The prompt and selected decode indices are disjoint by construction.
            count = prompt._probe_prompt_tokens + sft.route_slot_count(
                indices[1].numel(), kwargs["route_deep_rate"])
            kwargs["active_width"] = max(1, count)
            stats["precomputed_math_widths"] += 1
        if profile:
            with span(f"{current_batch}.forward"):
                return forward_loss(*args, **kwargs)
        return forward_loss(*args, **kwargs)

    def wrapped_checkpoint(function, *args, **kwargs):
        loss = from_logits.get(function)
        if loss is None:
            return stock_checkpoint(function, *args, **kwargs)
        if compact_ce and function in (sft.ce_only_terms, sft.deep_ce_and_targets):
            hidden, weight, gold = args
            targets = function is sft.deep_ce_and_targets
            counts = stats["compact_ce"][current_batch]
            counts["chunks"] += 1
            counts["rows"] += hidden.size(0)
            if save_current_projection:
                stats["saved_projection_calls"] += 1
                stats["saved_projection_rows"] += hidden.size(0)
                return CompactHardCE.apply(F.linear(hidden, weight), gold, 2048, ce_arithmetic, targets)
            return RecomputedProjectionCE.apply(hidden, weight, gold, 2048, ce_arithmetic, targets)
        if sparse_kl is not None and function is sft.short_kl_terms:
            retain = save_current_projection and current_batch == "math"
            if retain or sparse_kl == "all":
                counts = stats["sparse_kl"][current_batch]
                counts["chunks"] += 1
                counts["rows"] += args[0].size(0)
                if retain:
                    # The custom backward already retains only BF16 logits and grouped statistics.
                    stats["saved_projection_calls"] += 1
                    stats["saved_projection_rows"] += args[0].size(0)
                    return sparse_short_terms(*args)
                return stock_checkpoint(sparse_short_terms, *args, **kwargs)
        save_replay = False
        if current_batch == "replay" and replay_projection_rows:
            rows = retained_replay.get(function, 0) + args[0].size(0)
            if rows <= replay_projection_rows:
                retained_replay[function] = rows
                save_replay = True
        if save_current_projection or save_replay:
            hidden, weight, *loss_args = args
            stats["saved_projection_calls"] += 1
            stats["saved_projection_rows"] += hidden.size(0)
            if save_replay:
                stats["saved_replay_projection_rows"] += hidden.size(0)
            return stock_checkpoint(loss, F.linear(hidden, weight), *loss_args, **kwargs)
        if not profile:
            return stock_checkpoint(function, *args, **kwargs)
        label = f"{current_batch}.head_forward_or_recompute"

        @wraps(function)
        def measured_head(*inputs):
            with span(label):
                return function(*inputs)

        return stock_checkpoint(measured_head, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sft, "forward_loss_native_skip", measured_loss))
        stack.enter_context(patch.object(sft, "checkpoint", wrapped_checkpoint))
        if profile:
            backward = torch.Tensor.backward
            clip = sft.clip_bf16_grad_norm

            @wraps(backward)
            def measured_backward(tensor, *args, **kwargs):
                nonlocal waiting_for_backward
                if waiting_for_backward:
                    waiting_for_backward = False
                    with span(f"{current_batch}.backward"):
                        return backward(tensor, *args, **kwargs)
                return backward(tensor, *args, **kwargs)

            @wraps(clip)
            def measured_clip(*args, **kwargs):
                with span("grad_clip"):
                    return clip(*args, **kwargs)

            stack.enter_context(patch.object(torch.Tensor, "backward", measured_backward))
            stack.enter_context(patch.object(sft, "clip_bf16_grad_norm", measured_clip))
        if compact_ce_audit:
            import hard_ce_probe as hard

            emit = hard.emit_gradient
            audits = {batch: [] for batch in ("math", "replay")}
            stats["compact_ce_audit"] = audits

            def audited_gradient(logits, gold, maximum, log_sum, upstream, *options):
                actual = emit(logits, gold, maximum, log_sum, upstream, *options)
                audits[current_batch].append(
                    hard.diagnose_gradient(logits, gold, maximum, log_sum, upstream, actual, options[0])
                )
                return actual

            stack.enter_context(patch.object(hard, "emit_gradient", audited_gradient))
        if route_overlap:
            import qwen_math_cot_sft as cot
            from route_gather import RouteTargetGather

            route_targets = RouteTargetGather(cot.gather_1d_float)
            stack.enter_context(patch.object(cot, "gather_1d_float", route_targets.gather))
        if ddp_bucket_mib is not None or route_targets is not None or profile:
            ddp = sft.DistributedDataParallel

            def sized_ddp(*args, **kwargs):
                nonlocal wrapped_ddp
                if ddp_bucket_mib not in (None, 25):
                    kwargs["bucket_cap_mb"] = ddp_bucket_mib
                wrapped_ddp = ddp(*args, **kwargs)
                if route_targets is not None:
                    stack.callback(wrapped_ddp.register_forward_pre_hook(
                        route_targets.forward_hook, with_kwargs=True).remove)
                return wrapped_ddp

            stack.enter_context(patch.object(sft, "DistributedDataParallel", sized_ddp))
        if precompute_math_width:
            collate = sft.collate_math_with_prompt_mask

            @wraps(collate)
            def collate_with_width(examples, *args, **kwargs):
                batch = collate(examples, *args, **kwargs)
                if len(examples) == 1:
                    batch[2]._probe_prompt_tokens = min(int(examples[0]["prompt_len"]), batch[2].size(1))
                return batch

            stack.enter_context(patch.object(sft, "collate_math_with_prompt_mask", collate_with_width))
        if retain_math_fla:
            from qwen_fla_retain_probe import retained_delta_scope

            configure = sft.configure_delta_kernel

            @wraps(configure)
            def configure_retained(backbone, *args, **kwargs):
                nonlocal retain_fla, fla_calls
                kernel = configure(backbone, *args, **kwargs)
                retain_fla, fla_calls, digest = stack.enter_context(retained_delta_scope(backbone.modules()))
                stats["fla_source_sha256"] = digest
                return kernel

            stack.enter_context(patch.object(sft, "configure_delta_kernel", configure_retained))
        if trace_gemm_update is not None:
            from gemm_trace import GemmTrace

            trace = stack.enter_context(GemmTrace(lambda: update == trace_gemm_update))
        if profile or trace is not None:
            from torch.distributed.optim import ZeroRedundancyOptimizer

            step = ZeroRedundancyOptimizer.step
            sync = ZeroRedundancyOptimizer._sync_params

            @wraps(step)
            def measured_step(*args, **kwargs):
                nonlocal update
                if profile:
                    with span("zero_step"):
                        result = step(*args, **kwargs)
                else:
                    result = step(*args, **kwargs)
                update += 1
                return result

            stack.enter_context(patch.object(ZeroRedundancyOptimizer, "step", measured_step))
            if profile:
                @wraps(sync)
                def measured_sync(*args, **kwargs):
                    with span("zero_model_sync"):
                        return sync(*args, **kwargs)

                stack.enter_context(patch.object(ZeroRedundancyOptimizer, "_sync_params", measured_sync))
        yield stats
    if trace is not None:
        stats["gemms"] = trace.summary()
        if not stats["gemms"]:
            raise RuntimeError("The GEMM trace did not capture the selected update")
    if sparse_kl is not None:
        if not stats["sparse_kl"]["math"]["chunks"]:
            raise RuntimeError("The sparse KL probe did not run on retained math projections")
        if sparse_kl == "all" and not stats["sparse_kl"]["replay"]["chunks"]:
            raise RuntimeError("The sparse KL probe did not run on replay projections")
    if compact_ce and not all(batch["chunks"] for batch in stats["compact_ce"].values()):
        raise RuntimeError("Compact hard CE must run on both math and replay projections")
    if profile:
        torch.cuda.synchronize()
        phases = {}
        for step_number, phase, start, end in events:
            row = phases.setdefault(step_number, {})
            row[phase] = row.get(phase, 0) + start.elapsed_time(end)
        stats["phases"] = [{"step": step, **row} for step, row in sorted(phases.items())]
    if ddp_bucket_mib is not None or profile:
        if wrapped_ddp is None:
            raise RuntimeError("The DDP bucket probe did not construct DDP")
        stats["ddp"] = wrapped_ddp._get_ddp_logging_data()
    if route_targets is not None:
        route_targets.begin_batch()
        if not route_targets.early_calls or not route_targets.late_calls:
            raise RuntimeError("The step window did not exercise both early and late route-target gathers")
        stats["route_gather"] = {"early": route_targets.early_calls, "late": route_targets.late_calls}
    if save_math_projection and not stats["saved_projection_calls"]:
        raise RuntimeError("No math projection was retained")
    if replay_projection_rows and not stats["saved_replay_projection_rows"]:
        raise RuntimeError("No replay projection was retained")
    if retain_math_fla:
        if not fla_calls:
            raise RuntimeError("No math DeltaNet intermediates were retained")
        stats["retained_fla_calls"] = sum(fla_calls.values())

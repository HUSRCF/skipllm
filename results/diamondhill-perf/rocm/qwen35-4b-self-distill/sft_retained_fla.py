"""Run an SFT benchmark with retained DeltaNet intermediates and optional sparse KL gradients."""

from contextlib import ExitStack, contextmanager
import json
import os
import sys
from unittest.mock import patch

import torch

import qwen_native_skip_sft as sft
from qwen_fla_retain_probe import retained_delta_scope


def main():
    if sys.argv[1:2] != ["worker"]:
        raise SystemExit("Launch this benchmark worker with torchrun")
    configure = sft.configure_delta_kernel
    descriptors = []
    sparse_rows = []
    swiglu_calls = None
    graph_width = 192
    graph_stats = None
    embedding_stats = None
    sparse_enabled = "--probe-sparse-short-kl" in sys.argv
    if sparse_enabled:
        sys.argv.remove("--probe-sparse-short-kl")
    embedding_enabled = "--probe-sparse-embedding" in sys.argv
    if embedding_enabled:
        sys.argv.remove("--probe-sparse-embedding")
    swiglu_enabled = "--probe-lookup-swiglu" in sys.argv
    if swiglu_enabled:
        sys.argv.remove("--probe-lookup-swiglu")
    graph_enabled = "--probe-writer-graph" in sys.argv
    if graph_enabled:
        sys.argv.remove("--probe-writer-graph")
    capture_embedding = "--probe-writer-graph-eager-embedding" not in sys.argv
    if not capture_embedding:
        sys.argv.remove("--probe-writer-graph-eager-embedding")
        if not graph_enabled:
            raise ValueError("Eager embedding requires Writer graph replay")
    audit_update = "--probe-first-update-audit" in sys.argv
    if audit_update:
        sys.argv.remove("--probe-first-update-audit")
    audit_sync = "--probe-dp4-sync-audit" in sys.argv
    if audit_sync:
        sys.argv.remove("--probe-dp4-sync-audit")
    defer_math = "--probe-deferred-math-projections" in sys.argv
    if defer_math:
        sys.argv.remove("--probe-deferred-math-projections")
    if audit_sync and (not audit_update or "--max-steps" not in sys.argv or os.environ.get("WORLD_SIZE") != "4"):
        raise ValueError("The DP4 sync audit needs four ranks, a fixed step budget and the first-update audit")
    last_audit_step = int(sys.argv[sys.argv.index("--max-steps") + 1]) if audit_sync else None
    if defer_math and (not audit_sync or graph_enabled or embedding_enabled or "--pair-equal-writer" in sys.argv
                       or "--no-vocab-checkpoint" not in sys.argv):
        raise ValueError("Deferred projections require the DP4 sync audit, single math microbatches and saved logits")
    if embedding_enabled and (graph_enabled or not audit_update):
        raise ValueError("The sparse embedding DP4 probe requires the first-update audit and eager Writer")
    rank = int(os.environ["RANK"])
    forward_counts = {"no_sync": 0, "synchronized": 0}
    sync_updates = {}
    deferred_calls = 0
    updates = 0
    with ExitStack() as stack:
        def configure_retained(backbone, *args, **kwargs):
            nonlocal swiglu_calls
            if descriptors:
                raise RuntimeError("A second FLA configuration was requested")
            kernel = configure(backbone, *args, **kwargs)
            select, calls, source = stack.enter_context(retained_delta_scope(backbone.modules()))
            select(True)
            descriptors.append((calls, source))
            if swiglu_enabled:
                from qwen_swiglu_lookup_probe import lookup_swiglu_scope

                _, swiglu_calls = stack.enter_context(lookup_swiglu_scope(backbone, full_backward=True))
            return kernel

        stack.enter_context(patch.object(sft, "configure_delta_kernel", configure_retained))
        if graph_enabled or audit_update:
            from qwen_writer_graph_probe import named_tensor_sha256, writer_graph_scope
            from torch.distributed.optim import ZeroRedundancyOptimizer

            ddp = sft.DistributedDataParallel
            parameters = ()
            first_step = ZeroRedundancyOptimizer.step
            first_update = None

            def wrap(model, *args, **kwargs):
                nonlocal parameters, graph_stats, embedding_stats
                parameters = tuple(model.named_parameters())
                if embedding_enabled:
                    from qwen_sft_embedding_probe import sparse_embedding_scope

                    select, embedding_stats = stack.enter_context(sparse_embedding_scope(model.embed_tokens))
                    select(True)
                if graph_enabled:
                    device = parameters[0][1].device
                    tokens = torch.arange(2 * graph_width, device=device).view(2, graph_width)
                    _, select, graph_stats = stack.enter_context(writer_graph_scope(
                        model, tokens, guard_gradients=True, capture_embedding=capture_embedding
                    ))
                    select(True)
                wrapped = ddp(model, *args, **kwargs)
                if audit_sync:
                    def audit_forward(module, _args):
                        mode = "synchronized" if module.require_backward_grad_sync else "no_sync"
                        forward_counts[mode] += 1

                    stack.callback(wrapped.register_forward_pre_hook(audit_forward).remove)
                if defer_math:
                    from qwen_sft_deferred_projection_probe import deferred_projection_scope

                    select, prepare, finish, queue = stack.enter_context(deferred_projection_scope(
                        model, "all-and-vocab", copy_down_gradient=True))
                    no_sync = wrapped.no_sync

                    @contextmanager
                    def deferred_no_sync():
                        nonlocal deferred_calls
                        with no_sync():
                            queue_start = queue.calls
                            select(True)
                            commit = False
                            try:
                                prepare()
                                yield
                                if queue.calls <= queue_start:
                                    raise RuntimeError("A math microbatch did not dispatch deferred gradients")
                                commit = True
                            finally:
                                try:
                                    finish(commit=commit)
                                finally:
                                    select(False)
                            deferred_calls += queue.calls - queue_start

                    stack.enter_context(patch.object(wrapped, "no_sync", deferred_no_sync))
                return wrapped

            def audited_step(optimizer, *args, **kwargs):
                nonlocal first_update, updates
                updates += 1
                if audit_sync and updates in (1, last_audit_step):
                    row = dict(gradients_sha256=named_tensor_sha256((name, p.grad) for name, p in parameters))
                    result = first_step(optimizer, *args, **kwargs)
                    row["parameters_sha256"] = named_tensor_sha256(parameters)
                    state = optimizer.optim.state
                    row["optimizer_shard_sha256"] = named_tensor_sha256(
                        (f"{name}.{key}", value) for name, param in parameters if param in state
                        for key, value in sorted(state[param].items()))
                    sync_updates[updates] = row
                    if updates == 1:
                        first_update = row if rank == 0 else {"optimizer_shard_sha256": row["optimizer_shard_sha256"]}
                    return result
                if first_update is not None:
                    return first_step(optimizer, *args, **kwargs)
                first_update = {}
                if rank == 0:
                    first_update["gradients_sha256"] = named_tensor_sha256((name, p.grad) for name, p in parameters)
                result = first_step(optimizer, *args, **kwargs)
                state = optimizer.optim.state
                first_update["optimizer_shard_sha256"] = named_tensor_sha256(
                    (f"{name}.{key}", value) for name, param in parameters if param in state
                    for key, value in sorted(state[param].items())
                )
                if rank == 0:
                    first_update["parameters_sha256"] = named_tensor_sha256(parameters)
                return result

            stack.enter_context(patch.object(sft, "DistributedDataParallel", wrap))
            if audit_update:
                stack.enter_context(patch.object(ZeroRedundancyOptimizer, "step", audited_step))
        if sparse_enabled:
            from qwen_sparse_kl_train_probe import sparse_short_terms

            def short_terms(hidden, weight, indices, target, gold):
                if hidden.dtype != torch.bfloat16 or weight.size(0) != 248320 or indices.size(1) != 64:
                    raise ValueError("The sparse short-path probe requires the BF16 4B grouped KL layout")
                sparse_rows.append(hidden.size(0))
                return sparse_short_terms(hidden, weight, indices, target, gold)

            stack.enter_context(patch.object(sft, "short_kl_terms", short_terms))
        sft.main()
    if len(descriptors) != 1 or not descriptors[0][0]:
        raise RuntimeError("Expected to exercise retained FLA intermediates during SFT")
    calls, source = descriptors[0]
    if sparse_enabled and not sparse_rows:
        raise RuntimeError("The short-path SFT loss never dispatched the sparse KL probe")
    result = dict(rank=rank, retained_fla_source_sha256=source,
                  sparse_kl_calls=len(sparse_rows), sparse_kl_supervised_tokens=sum(sparse_rows),
                  calls=[dict(shape=shape, count=count) for shape, count in sorted(calls.items())])
    if swiglu_enabled:
        if not swiglu_calls:
            raise RuntimeError("The SwiGLU lookup never ran")
        result["lookup_swiglu_calls"] = sum(swiglu_calls.values())
    if audit_update:
        if first_update is None:
            raise RuntimeError("The ZeRO first update audit did not run")
        result["first_update"] = first_update
    if audit_sync:
        if updates != last_audit_step or set(sync_updates) != {1, last_audit_step}:
            raise RuntimeError("The synchronized update audit did not run at both endpoints")
        result["dp4_sync"] = dict(updates=sync_updates, forwards=forward_counts,
                                  deferred_math_projections=deferred_calls)
    if embedding_enabled:
        if embedding_stats is None:
            raise RuntimeError("Expected the sparse embedding gradient join")
        result["sparse_embedding"] = embedding_stats
    if graph_enabled:
        if graph_stats is None or not graph_stats["graph_dispatches"]:
            raise RuntimeError("Expected Writer graph replay")
        result["writer_graph"] = dict(shape=[2, graph_width], **graph_stats)
    print(json.dumps(result) + "\n", end="", flush=True)


if __name__ == "__main__":
    main()

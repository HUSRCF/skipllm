"""Accumulate BF16 FFN weight gradients into single-GCD FP32 buffers."""

import argparse
from contextlib import ExitStack
import json
import os
import sys
from unittest.mock import patch

import torch
from torch._inductor import config as inductor_config

import ddp_probe
import native_reader_wave64_ffn as ffn


def accumulate(destination, partial, first):
    if first:
        destination.copy_(partial)
    else:
        destination.add_(partial)


def protect_fallback_storage(graph, fallback_type):
    protected = set()
    for operation in graph.operations:
        if isinstance(operation, fallback_type):
            # An opaque backward may retain any argument or result on a side stream.
            protected.update(dependency.name for dependency in operation.get_reads())
            protected.update(output.get_name() for output in operation.get_outputs())
    aliases = [
        {buffer.get_name(), *buffer.get_inputs_that_alias_output(), *buffer.get_mutation_names()}
        for buffer in graph.buffers
    ]
    previous = -1
    while previous != len(protected):
        previous = len(protected)
        for group in aliases:
            if protected.intersection(group):
                protected.update(group)
    graph.never_reuse_buffers.update(protected)
    return len(protected)


def run_backward(hidden, dense, gradient, destination, first):
    dinput, partial = ffn._linear_gradients(hidden, dense, gradient)
    accumulate(destination, partial, first)
    return dinput


@torch.library.custom_op("diamondhill_probe::accumulate_ffn_backward", mutates_args=("destination",),
                         device_types="cuda")
def accumulate_backward(hidden: torch.Tensor, dense: torch.Tensor, gradient: torch.Tensor,
                        destination: torch.Tensor, first: bool) -> torch.Tensor:
    return run_backward(hidden, dense, gradient, destination, first)


accumulate_backward.register_fake(lambda hidden, dense, gradient, destination, first: torch.empty_like(hidden))


@torch.library.custom_op("diamondhill_probe::accumulate_ffn_forward", mutates_args=(), device_types="cuda")
def accumulate_forward(hidden: torch.Tensor, dense: torch.Tensor, padded: torch.Tensor,
                       destination: torch.Tensor, first: bool) -> torch.Tensor:
    outputs, width = dense.shape
    return torch.mm(hidden.reshape(-1, width), padded.T).view(*hidden.shape[:-1], outputs)


accumulate_forward.register_fake(lambda hidden, dense, padded, destination, first: ffn._fake_forward(hidden, dense))


def save_forward(ctx, inputs, output):
    hidden, dense, _, destination, first = inputs
    ctx.save_for_backward(hidden, dense)
    ctx.destination, ctx.first = destination, first


def pullback(ctx, gradient):
    hidden, dense = ctx.saved_tensors
    return accumulate_backward(hidden, dense, gradient, ctx.destination, ctx.first), None, None, None, None


accumulate_forward.register_autograd(pullback, setup_context=save_forward)


class DirectGradients:
    def __init__(self, *, keep_tail):
        self.buffers = []
        self.keep_tail = keep_tail
        self.first = True
        self.updates = 0

    def install(self, blocks, prepare):
        refresh = prepare(blocks)
        for block in blocks[:-self.keep_tail]:
            for layer in (block.gate_up, block.down):
                if not hasattr(layer, "_ffn_staged_packed") or layer.weight.dtype != torch.float32:
                    raise ValueError("The direct gradient probe requires staged FP32-master FFNs")
                destination = torch.empty_like(layer.weight)
                layer.register_buffer("_direct_gradient", destination, persistent=False)
                self.buffers.append((layer.weight, destination))
                original = layer.forward

                def linear(hidden, *, layer=layer, original=original):
                    if not torch.is_grad_enabled():
                        return original(hidden)
                    if (hidden.shape[0] not in (32, 48) or hidden.shape[1] != 1024
                            or not torch.is_autocast_enabled("cuda")
                            or torch.get_autocast_dtype("cuda") != torch.bfloat16):
                        raise ValueError("Unexpected direct FFN accumulation layout")
                    return accumulate_forward(hidden.bfloat16(), layer._ffn_staged_dense,
                                              layer._ffn_staged_packed, layer._direct_gradient, self.first)

                layer.forward = linear

        def prepare_update():
            self.first = True
            return refresh()

        return prepare_update

    def next_microbatch(self, model, original, *args, **kwargs):
        result = original(model, *args, **kwargs)
        self.first = False
        return result

    def clip(self, parameters, maximum, *args, **kwargs):
        if not self.buffers or self.first:
            raise RuntimeError("The direct FFN gradient path did not run before clipping")
        for weight, destination in self.buffers:
            if weight.grad is not None:
                raise RuntimeError("A direct FFN weight also received an autograd gradient")
            weight.grad = destination
        self.updates += 1
        return self.clip_reference(parameters, maximum, *args, **kwargs)


def main(run=ddp_probe.main, *, weight_stream_for=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-isolate-ffn-buffers", action="store_true")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--probe-reuse-forward-buffers", action="store_true")
    reuse.add_argument("--probe-guard-backward-reuse", action="store_true")
    parser.add_argument("--probe-defer-ffn-gradients", action="store_true")
    parser.add_argument("--probe-defer-ffn-down-only", action="store_true")
    parser.add_argument("--probe-defer-ffn-until-attention", action="store_true")
    parser.add_argument("--probe-ffn-queue-depth", type=int, choices=(1, 2, 4))
    parser.add_argument("--probe-ffn-stream-priority", choices=("main", "weight"))
    parser.add_argument("--probe-ffn-input-before-wait", action="store_true")
    parser.add_argument("--probe-ffn-reuse-partial", action="store_true")
    parser.add_argument("--probe-gate-up-weight-solution", type=int)
    args, argv = parser.parse_known_args()
    probe_reuse = args.probe_reuse_forward_buffers or args.probe_guard_backward_reuse
    if probe_reuse and not args.probe_isolate_ffn_buffers:
        parser.error("Compiler reuse probes require the isolated buffer baseline")
    if (not torch.version.hip or os.environ.get("WORLD_SIZE") != "1"
            or not {"--probe-bypass-single-rank-ddp", "--wave64-stage-ffn-weights", "--dynamic"}.issubset(argv)):
        raise ValueError("Select a single-rank staged dynamic run without DDP reduction")
    if args.probe_defer_ffn_gradients and not args.probe_isolate_ffn_buffers:
        parser.error("Deferred gradients require compiler buffer isolation")
    if (args.probe_defer_ffn_down_only or args.probe_defer_ffn_until_attention) and not args.probe_defer_ffn_gradients:
        parser.error("Select deferred gradients before changing their schedule")
    if args.probe_ffn_stream_priority and not args.probe_defer_ffn_gradients:
        parser.error("Stream priority is a comparison between the input and weight gradient streams")
    if weight_stream_for is not None and (
        not args.probe_defer_ffn_gradients or args.probe_ffn_stream_priority or args.probe_defer_ffn_until_attention
    ):
        parser.error("A shared stream requires immediate weight-gradient submission at default priority")
    if args.probe_ffn_queue_depth is not None and not args.probe_defer_ffn_gradients:
        parser.error("Select deferred gradients before setting the queue depth")
    if ((args.probe_ffn_input_before_wait or args.probe_ffn_reuse_partial or args.probe_gate_up_weight_solution is not None)
            and not args.probe_defer_ffn_gradients):
        parser.error("Select deferred weight gradients for the FFN queue or algorithm probe")
    queue_depth = args.probe_ffn_queue_depth or (2 if args.probe_defer_ffn_until_attention else 1)
    sys.argv = [sys.argv[0], *argv]
    direct = DirectGradients(keep_tail=3)
    original = ddp_probe.trainer.WebReader.forward
    prepare = ffn.stage_ffn_weights
    direct.clip_reference = torch.nn.utils.clip_grad_norm_
    queue = None
    attention_weight_gemms = 0
    gate_up_weight_calls = 0
    graph_counts = {"forward": 0, "backward": 0}
    guarded_buffers = 0
    serial_backward = run_backward

    def deferred_backward(hidden, dense, gradient, destination, first):
        nonlocal queue, gate_up_weight_calls
        if args.probe_defer_ffn_down_only and dense.shape != (768, 2048):
            return serial_backward(hidden, dense, gradient, destination, first)
        if queue is None:
            from ffn_deferred_weight_probe import WeightGradientQueue

            weight_stream = None
            if weight_stream_for is not None:
                weight_stream = weight_stream_for(hidden.device)
            elif args.probe_ffn_stream_priority == "weight":
                weight_stream = torch.cuda.Stream(device=hidden.device, priority=high_priority)
            queue = WeightGradientQueue(hidden.device, depth=queue_depth,
                                        stream=weight_stream,
                                        hold_submission=args.probe_defer_ffn_until_attention,
                                        input_before_wait=args.probe_ffn_input_before_wait,
                                        reuse_partial=args.probe_ffn_reuse_partial)
        inputs = hidden.reshape(-1, dense.size(1))
        grad = gradient.reshape(-1, dense.size(0))
        if args.probe_gate_up_weight_solution is not None and dense.shape == (4096, 768) and inputs.size(0) == 49152:
            if inputs.stride() != (768, 1) or grad.stride() != (4096, 1):
                raise RuntimeError("The Gate/Up weight GEMM does not have the tuned input layout")
            gate_up_weight_calls += 1
        return queue.backward(inputs, dense, grad, destination, first).reshape(hidden.shape)

    def clip(parameters, maximum, *args, **kwargs):
        if queue is not None:
            queue.finish()
        return direct.clip(parameters, maximum, *args, **kwargs)

    def forward(model, *args, **kwargs):
        if not model.training or not torch.is_grad_enabled():
            return original(model, *args, **kwargs)
        return direct.next_microbatch(model, original, *args, **kwargs)

    high_priority = None
    input_stream = None
    if args.probe_ffn_stream_priority:
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose one GCD for the stream priority comparison")
        _, high_priority = torch.cuda.Stream.priority_range()
        if high_priority >= 0:
            raise RuntimeError("This HIP runtime has no high-priority stream")
        if args.probe_ffn_stream_priority == "main":
            input_stream = torch.cuda.Stream(device=0, priority=high_priority)
    with ExitStack() as stack:
        stack.enter_context(torch._dynamo.config.patch(recompile_limit=24))
        stack.enter_context(patch.object(ffn, "stage_ffn_weights", lambda blocks: direct.install(blocks, prepare)))
        stack.enter_context(patch.object(ddp_probe.trainer.WebReader, "forward", forward))
        stack.enter_context(patch.object(torch.nn.utils, "clip_grad_norm_", clip))
        if args.probe_isolate_ffn_buffers:
            stack.enter_context(inductor_config.patch(allow_buffer_reuse=False, inplace_buffers=False,
                                                       memory_planning=False))
        if probe_reuse:
            from torch._functorch import config as functorch_config
            from torch._inductor.graph import GraphLowering
            from torch._inductor.ir import FallbackKernel

            codegen = GraphLowering.codegen

            def reuse_compiler_storage(graph, *items, **kwargs):
                nonlocal guarded_buffers
                if graph.is_backward:
                    graph_counts["backward"] += 1
                    if args.probe_guard_backward_reuse:
                        if graph.seen_subgraphs:
                            raise RuntimeError("Backward reuse does not support nested compiler graphs")
                        guarded_buffers += protect_fallback_storage(graph, FallbackKernel)
                        with inductor_config.patch(allow_buffer_reuse=True):
                            return codegen(graph, *items, **kwargs)
                else:
                    graph_counts["forward"] += 1
                    if args.probe_reuse_forward_buffers:
                        # The FFN and KV side streams run exclusively in backward.
                        with inductor_config.patch(allow_buffer_reuse=True, inplace_buffers=True):
                            return codegen(graph, *items, **kwargs)
                return codegen(graph, *items, **kwargs)

            stack.enter_context(inductor_config.patch(fx_graph_cache=False, fx_graph_remote_cache=False))
            stack.enter_context(functorch_config.patch(enable_autograd_cache=False))
            stack.enter_context(patch.object(GraphLowering, "codegen", reuse_compiler_storage))
        if args.probe_defer_ffn_gradients:
            stack.enter_context(patch(f"{__name__}.run_backward", deferred_backward))
        if args.probe_defer_ffn_until_attention:
            import native_reader_rope_attention as rope_attention

            attention_scope = rope_attention.query_rope_scope

            def with_weight_submission(library, *, gradient=rope_attention.packed_backward, **options):
                def backward(*items, **values):
                    nonlocal attention_weight_gemms
                    result = gradient(*items, **values)
                    if queue is not None:
                        attention_weight_gemms += queue.flush()
                    return result
                return attention_scope(library, gradient=backward, **options)

            stack.enter_context(patch.object(rope_attention, "query_rope_scope", with_weight_submission))
        if input_stream is not None:
            stack.enter_context(torch.cuda.stream(input_stream))
        run()
    if probe_reuse and not all(graph_counts.values()):
        raise RuntimeError("The buffer reuse probe must compile both forward and backward graphs")
    if args.probe_guard_backward_reuse and not guarded_buffers:
        raise RuntimeError("The backward reuse probe did not protect any opaque arguments or results")
    if args.probe_defer_ffn_gradients and queue is None:
        raise RuntimeError("The deferred gradient path did not run")
    if args.probe_defer_ffn_until_attention and not attention_weight_gemms:
        raise RuntimeError("Attention did not dispatch any pending weight gradients")
    if args.probe_gate_up_weight_solution is not None:
        from torch.cuda import tunable

        operation = "GemmTunableOp_BFloat16_NT"
        key = "nt_768_4096_49152_ld_768_4096_768"
        entries = [solution for kind, shape, solution, _ in tunable.get_results()
                   if kind == operation and shape == key]
        if entries != [f"Gemm_Hipblaslt_{args.probe_gate_up_weight_solution}"] or not gate_up_weight_calls:
            raise RuntimeError(f"Unexpected Gate/Up weight GEMM selection {entries}")
    print(json.dumps({"gradients": len(direct.buffers), "updates": direct.updates,
                      "ffn_deferred_gemms": queue.calls if queue is not None else 0,
                      "ffn_buffers_isolated": args.probe_isolate_ffn_buffers,
                      "ffn_forward_reuse_graphs": graph_counts if args.probe_reuse_forward_buffers else None,
                      "ffn_backward_reuse_graphs": graph_counts if args.probe_guard_backward_reuse else None,
                      "ffn_backward_guarded_buffers": guarded_buffers,
                      "ffn_uses_shared_side_stream": weight_stream_for is not None,
                      "ffn_weight_queue_depth": len(queue.completed) if queue is not None else 0,
                      "ffn_input_before_wait": args.probe_ffn_input_before_wait,
                      "ffn_partial_storage_bytes": (
                          queue.partial_storage.nbytes if queue is not None and queue.partial_storage is not None else 0
                      ),
                      "ffn_gate_up_weight_solution": args.probe_gate_up_weight_solution,
                      "ffn_gate_up_weight_calls": gate_up_weight_calls,
                      "ffn_deferred_down_only": args.probe_defer_ffn_down_only,
                      "ffn_weight_gemms_at_attention": attention_weight_gemms,
                      "ffn_input_stream_priority": input_stream.priority if input_stream is not None else 0,
                      "ffn_weight_stream_priority": queue.stream.priority if queue is not None else 0}), flush=True)


if __name__ == "__main__":
    main()

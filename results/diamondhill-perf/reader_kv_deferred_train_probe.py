"""Accumulate shared Reader KV gradients before the first Reader returns to the Writer."""

import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

import ffn_accumulate_train_probe as ffn
import native_reader_rope_attention as rope_attention
import native_reader_web_train as trainer


def bank_key(bank):
    return tuple(tensor.data_ptr() for tensor in bank)


def mixed_gradient_scope(stack):
    from ffn_deferred_weight_probe import add_partial
    from native_reader_web_vocab import PackedVocabularyCE
    from vocab_accumulation_probe import accumulate_with_config

    counts = {"mixed_gate_up_adds": 0, "mixed_vocab_adds": 0}

    def add(destination, gradient, expected_shape, config, key):
        if (destination.shape != expected_shape or gradient.shape != expected_shape
                or destination.dtype != torch.float32 or gradient.dtype != torch.bfloat16
                or not destination.is_contiguous() or not gradient.is_contiguous()):
            raise ValueError(f"Unexpected packed gradient layout for {key}")
        accumulate_with_config(destination, gradient, config)
        counts[key] += 1

    def gate_up(destination, gradient, first):
        if first or destination.shape != (4096, 768):
            return add_partial(destination, gradient, first)
        add(destination, gradient, (4096, 768), (512, 2, ".cg", ".cs"), "mixed_gate_up_adds")

    def vocabulary(_head, destination, gradient):
        add(destination, gradient, (50257, 768), (2048, 4, "", ""), "mixed_vocab_adds")

    stack.enter_context(patch("ffn_deferred_weight_probe.add_partial", gate_up))
    stack.enter_context(patch.object(PackedVocabularyCE, "add_weight_gradient", vocabulary))
    return counts


class SharedBankGradients:
    def __init__(self, asynchronous, fused=False, *, wait_at_writer=False, side_window=None):
        self.asynchronous = asynchronous
        self.fused = fused
        self.wait_at_writer = wait_at_writer
        self.side_window = side_window
        self.stream = None
        self.active = None
        self.pending_bank = None
        self.dispatched = 0
        self.side_dispatched = 0
        self.side_to_main = 0
        self.completed = 0
        self.writer_waits = 0
        self.early = 0
        self.shared_stream_requests = 0

    def get_stream(self, device):
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        return self.stream

    def weight_stream(self, device):
        self.shared_stream_requests += 1
        return self.get_stream(device)

    def begin(self, bank, expected):
        if self.active is not None or self.pending_bank is not None:
            raise RuntimeError("The previous shared-bank gradient was never returned")
        if self.side_window is not None and self.side_window.stop - 1 > expected:
            raise ValueError("The requested side-stream window exceeds the shared bank's readers")
        self.active = dict(key=bank_key(bank), expected=expected, calls=0, gradients=None, last_on_side=False)
        for tensor in bank:
            tensor.register_hook(self.verify_drained)

    def verify_drained(self, gradient):
        if self.active is not None or self.pending_bank is not None:
            raise RuntimeError("The Writer received a bank gradient before all Reader layers submitted")
        return gradient

    def prepare(self, inputs):
        if self.active is None or self.active["key"] != bank_key(inputs[1:3]):
            return None
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(inputs[0].device))
        return ready

    def submit(self, launch, inputs, dk, dv, *, ready=None):
        state = self.active
        if state is None or state["key"] != bank_key(inputs[1:3]):
            launch()
            return dk, dv
        partial = (dk, dv)
        reader = state["calls"] + 1
        on_side = self.asynchronous and (self.side_window is None or reader in self.side_window)
        if on_side:
            main = torch.cuda.current_stream(dk.device)
            stream = self.get_stream(dk.device)
            if ready is None:
                stream.wait_stream(main)
            else:
                stream.wait_event(ready)
                self.early += 1
            for tensor in (*inputs, *partial):
                tensor.record_stream(stream)
            if state["gradients"] is not None and not state["last_on_side"]:
                for destination in state["gradients"]:
                    destination.record_stream(stream)
            with torch.cuda.stream(stream):
                self.accumulate(launch, state, partial)
            self.side_dispatched += 1
        else:
            if state["last_on_side"]:
                torch.cuda.current_stream(dk.device).wait_stream(self.stream)
                self.side_to_main += 1
            self.accumulate(launch, state, partial)

        state["last_on_side"] = on_side
        state["calls"] += 1
        self.dispatched += 1
        if state["calls"] != state["expected"]:
            # The detached Readers discard their KV pullback outputs.
            return partial
        self.active = None
        self.completed += 1
        gradients = state["gradients"]
        if self.wait_at_writer:
            if self.stream is None or self.pending_bank is not None or any(a is b for a, b in zip(gradients, partial)):
                raise RuntimeError("The Writer wait requires a separate shared KV destination")
            self.pending_bank = (gradients, self.stream.record_event())
            # Keep initialized placeholders through the compiled Reader.
            # The handoff node supplies the real gradients to the Writer.
            return dk.zero_(), dv.zero_()
        if on_side:
            torch.cuda.current_stream(dk.device).wait_stream(self.stream)
        return gradients

    def receive_at_writer(self):
        if self.active is not None or self.pending_bank is None:
            raise RuntimeError("Expected one complete shared KV pullback at the Writer")
        gradients, event = self.pending_bank
        torch.cuda.current_stream(gradients[0].device).wait_event(event)
        self.pending_bank = None
        self.writer_waits += 1
        return gradients

    def accumulate(self, launch, state, partial):
        if self.fused and state["gradients"] is not None:
            launch(*state["gradients"], accumulate=True)
            return
        launch()
        if state["gradients"] is None:
            state["gradients"] = partial
        else:
            for destination, gradient in zip(state["gradients"], partial, strict=True):
                destination.add_(gradient)


class SharedBankHandoff(torch.autograd.Function):
    @staticmethod
    def forward(ctx, key, value, gradients):
        ctx.gradients = gradients
        return key, value

    @staticmethod
    def backward(ctx, _key_placeholder, _value_placeholder):
        return *ctx.gradients.receive_at_writer(), None


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-shared-kv-gradients", choices=("serial", "async", "serial-fused", "async-fused"),
                        required=True)
    parser.add_argument("--probe-swiglu", choices=("wide", "reciprocal"))
    parser.add_argument("--probe-kv-before-query", action="store_true")
    parser.add_argument("--probe-kv-wait-at-writer", action="store_true")
    parser.add_argument("--probe-kv-side-window", type=int, nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--probe-share-ffn-kv-stream", action="store_true")
    parser.add_argument("--probe-reader-residual-boundary", choices=("separate", "merged"))
    parser.add_argument("--probe-vocab-storage", choices=("staged", "unit-scale", "staged-unit-scale"))
    parser.add_argument("--probe-vocab-fused", type=Path)
    vocab_overlap = parser.add_mutually_exclusive_group()
    vocab_overlap.add_argument("--probe-vocab-defer-weight", type=int, choices=(1, 2))
    vocab_overlap.add_argument("--probe-vocab-early-deep", action="store_true")
    parser.add_argument("--probe-mixed-gradient", action="store_true")
    args, rest = parser.parse_known_args()
    required = {"--probe-bypass-single-rank-ddp", "--probe-isolate-ffn-buffers", "--dynamic",
                "--compile-projections", "--wave64-query-rope", "--wave64-split-query-mask"}
    if not required.issubset(rest):
        parser.error("Use the compiled single-rank Wave64 dynamic workload with isolated buffers")
    if args.probe_kv_before_query and args.probe_shared_kv_gradients != "async-fused":
        parser.error("Early Reader KV handoff requires the asynchronous fused shared-bank path")
    if args.probe_kv_wait_at_writer and args.probe_shared_kv_gradients != "async-fused":
        parser.error("A Writer-side wait requires the asynchronous fused shared-bank path")
    side_window = None
    if args.probe_kv_side_window:
        first, last = args.probe_kv_side_window
        if not 1 <= first <= last:
            parser.error("Use a positive inclusive range in Reader backward submission order")
        if (args.probe_shared_kv_gradients != "async-fused" or args.probe_kv_wait_at_writer
                or args.probe_kv_before_query or args.probe_share_ffn_kv_stream):
            parser.error("The side-stream window requires the original asynchronous fused handoff")
        side_window = range(first, last + 1)
    if args.probe_share_ffn_kv_stream and not args.probe_shared_kv_gradients.startswith("async"):
        parser.error("The common side stream requires asynchronous shared-bank gradients")
    if ((args.probe_vocab_storage or args.probe_vocab_fused or args.probe_mixed_gradient
         or args.probe_vocab_defer_weight or args.probe_vocab_early_deep)
            and not {"--stream-vocab-head", "--packed-vocab-library", "--benchmark"}.issubset(rest)):
        parser.error("Vocabulary storage probes require the packed streamed training head")
    if (args.probe_vocab_defer_weight or args.probe_vocab_early_deep) and args.probe_vocab_storage:
        parser.error("Vocabulary overlap probes require independent logits storage")
    sys.argv = [sys.argv[0], *rest]
    mode = args.probe_shared_kv_gradients
    bank_gradients = SharedBankGradients(mode.startswith("async"), fused=mode.endswith("fused"),
                                         wait_at_writer=args.probe_kv_wait_at_writer, side_window=side_window)
    run_ffn = partial(ffn.main, weight_stream_for=bank_gradients.weight_stream if args.probe_share_ffn_kv_stream else None)
    apply_reader = trainer.WebReader.apply_reader
    hidden_paths = trainer.WebReader.hidden_paths
    query_scope = rope_attention.query_rope_scope

    def dual_only(model, ids, dual):
        if model.training and torch.is_grad_enabled() and not dual:
            raise ValueError("The shared-bank probe was configured for simultaneous deep and short paths")
        return hidden_paths(model, ids, dual)

    def forward_reader(model, x, bank, cos, sin, start, end, first_norm=None):
        if not (model.training and torch.is_grad_enabled()):
            return apply_reader(model, x, bank, cos, sin, start, end, first_norm)
        shape = model.s
        if start == shape.split:
            bank_gradients.begin(bank, end - start + shape.keep_tail)
            if args.probe_kv_wait_at_writer:
                bank = SharedBankHandoff.apply(*bank, bank_gradients)
        detached_bank = tuple(tensor.detach() for tensor in bank)
        for i in range(start, end):
            norm = first_norm if i == start else None
            active_bank = bank if i == shape.split else detached_bank
            x = model.compiled_reader(model.blocks[i], x, norm, active_bank, cos, sin)
        return x

    def deferred_query_scope(library, *, gradient=rope_attention.packed_backward, **kwargs):
        def backward(*inputs, **options):
            prepare = bank_gradients.prepare if args.probe_kv_before_query else None
            return gradient(*inputs, submit_kv=bank_gradients.submit, prepare_kv=prepare, **options)

        return query_scope(library, gradient=backward, **kwargs)

    mixed = {}
    with ExitStack() as stack:
        stack.enter_context(patch.object(trainer.WebReader, "apply_reader", forward_reader))
        stack.enter_context(patch.object(trainer.WebReader, "hidden_paths", dual_only))
        stack.enter_context(patch.object(rope_attention, "query_rope_scope", deferred_query_scope))
        if args.probe_reader_residual_boundary:
            from residual_next_norm_train_probe import residual_boundary_scope

            stack.enter_context(residual_boundary_scope(args.probe_reader_residual_boundary))
        if args.probe_vocab_storage:
            from vocab_storage_train_probe import staged_head, unit_scale_head

            if args.probe_vocab_storage.startswith("staged"):
                stack.enter_context(staged_head())
            if args.probe_vocab_storage.endswith("unit-scale"):
                stack.enter_context(unit_scale_head())
        if args.probe_vocab_fused:
            from vocab_partial_retention_train_probe import fused_vocab_scope

            stack.enter_context(fused_vocab_scope(args.probe_vocab_fused))
        if args.probe_vocab_defer_weight:
            from vocab_deferred_weight_train_probe import deferred_vocab_scope

            stack.enter_context(deferred_vocab_scope(args.probe_vocab_defer_weight))
        if args.probe_vocab_early_deep:
            from vocab_early_deep_train_probe import early_deep_vocab_scope

            stack.enter_context(early_deep_vocab_scope())
        if args.probe_mixed_gradient:
            mixed = mixed_gradient_scope(stack)
        if args.probe_swiglu:
            import swiglu_vector_train_probe

            swiglu_vector_train_probe.main(run_ffn, mode=args.probe_swiglu)
        else:
            run_ffn()
    if (bank_gradients.active is not None or bank_gradients.pending_bank is not None or not bank_gradients.completed
            or args.probe_kv_wait_at_writer and bank_gradients.writer_waits != bank_gradients.completed):
        raise RuntimeError("The shared-bank gradient queue did not complete")
    print(json.dumps(dict(reader_kv_mode=args.probe_shared_kv_gradients, reader_kv_dispatches=bank_gradients.dispatched,
                          reader_kv_completed_banks=bank_gradients.completed,
                          reader_kv_side_dispatches=bank_gradients.side_dispatched,
                          reader_kv_side_to_main=bank_gradients.side_to_main,
                          reader_kv_shared_stream_requests=bank_gradients.shared_stream_requests,
                          reader_kv_writer_waits=bank_gradients.writer_waits,
                          reader_kv_prequery_events=bank_gradients.early, **mixed)), flush=True)


if __name__ == "__main__":
    main()

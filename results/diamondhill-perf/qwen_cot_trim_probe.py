"""Compare CoT gradients with full Reader queries and optional input or Reader compaction."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import Qwen3_5ForConditionalGeneration

from native_reader_qwen35_cached import CachedBatches
from native_reader_qwen35_pilot import (
    Student, cached_loss_batch, compile_delta_layers, configure_delta_kernel, configure_fla_convolution,
    student_terms, write_json,
)


def compare(terms, model, reference, trimmed, *, merge_vocab=False, vocab_chunk=1536, candidate_terms=None,
            pack_writer=False):
    args = SimpleNamespace(chunk=vocab_chunk, compiled_terms=terms,
                           vocab_checkpoint=False, joint_vocab=True,
                           route_objective="teacher-boundary", route_deep_rate=.31, kl_direction="student-teacher",
                           cached_merge_vocab=candidate_terms is not None)

    def backward(batches):
        model.zero_grad(set_to_none=True)
        total_count = sum(batch.count for batch in batches)
        total_loss, sums, deltas, labels = 0., {}, [], []
        for batch in batches:
            weight = batch.count / total_count
            loss, metrics, _, delta = cached_loss_batch(model, model, batch, args, .25, training=True, dual=True)
            (loss * weight).backward()
            total_loss += weight * float(loss.detach())
            for key, value in metrics.items():
                sums[key] = sums.get(key, 0.) + weight * float(value.detach())
            deltas.append(delta)
            ends = batch.loss_group_ends or (batch.count,)
            for start, end in zip((0, *ends[:-1]), ends, strict=True):
                group = delta[start:end]
                labels.append(group > torch.quantile(group, .69))
        return total_loss, sums, torch.cat(deltas), torch.cat(labels)

    model.reader.pack_writer = False
    loss_before, before, delta_before, include_before = backward(reference)
    saved = [param.grad.detach().cpu() for param in model.parameters()]
    args.cached_merge_vocab = merge_vocab or candidate_terms is not None
    if candidate_terms is not None:
        args.compiled_terms = candidate_terms
    model.reader.pack_writer = pack_writer
    loss_after, after, delta_after, include_after = backward((trimmed,))
    reference_norm = torch.zeros((), device="cuda", dtype=torch.float64)
    error_norm = torch.zeros_like(reference_norm)
    max_abs = torch.zeros((), device="cuda")
    for ref, parameter in zip(saved, model.parameters(), strict=True):
        for old, new in zip(ref.flatten().split(2**22), parameter.grad.flatten().split(2**22), strict=True):
            old = old.to(new.device)
            diff = new - old
            reference_norm += old.square().sum(dtype=torch.float64)
            error_norm += diff.square().sum(dtype=torch.float64)
            max_abs = torch.maximum(max_abs, diff.abs().max())
    return {
        "reference_width": max(batch.tokens.size(1) - 1 for batch in reference),
        "trim_width": trimmed.tokens.size(1) - 1,
        "reference_reader_queries": sum(batch.count if batch.reader is not None
                                        else batch.tokens.size(0) * (batch.tokens.size(1) - 1) for batch in reference),
        "candidate_reader_queries": (trimmed.count if trimmed.reader is not None
                                     else trimmed.tokens.size(0) * (trimmed.tokens.size(1) - 1)),
        "targets": trimmed.count, "loss_delta": loss_after - loss_before,
        "metric_deltas": {key: after[key] - before[key] for key in before},
        "gradient_relative_l2": float((error_norm / reference_norm).sqrt()),
        "gradient_max_abs_delta": float(max_abs),
        "route_target_max_abs_delta": float((delta_before - delta_after).abs().max()),
        "changed_route_targets": int((include_before != include_after).sum()),
    }


@torch.no_grad()
def check_packed_writer_boundary(model, batch):
    """Changing one row's prefix must leave later packed rows and their KV bank untouched."""
    ids = batch.tokens[:, :-1]
    changed = ids.clone()
    changed[0, 0] = (ids[0, 0] + 1) % model.reader.embed.num_embeddings
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original, original_bank, _, _ = model.reader.write_packed(ids, batch.reader)
        test, test_bank, _, _ = model.reader.write_packed(changed, batch.reader)
    first_query_end = int(batch.reader.query_offsets[1])
    first_key_end = int(batch.reader.key_offsets_cpu[1])
    if not any(not torch.equal(left[:first_key_end], right[:first_key_end])
               for left, right in zip(original_bank, test_bank, strict=True)):
        raise RuntimeError("The intervention did not change the first row's KV bank")
    for left, right in zip(original_bank, test_bank, strict=True):
        if not torch.equal(left[first_key_end:], right[first_key_end:]):
            raise RuntimeError("Packed Writer KV crossed a sequence boundary")
    if not torch.equal(original[:, first_query_end:], test[:, first_query_end:]):
        raise RuntimeError("Packed Writer hidden states crossed a sequence boundary")
    return {"unchanged_queries": batch.count - first_query_end,
            "unchanged_key_positions": batch.reader.key_rows.numel() - first_key_end}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack-reader", action="store_true")
    parser.add_argument("--trim-packed", action="store_true",
                        help="Compare Writer trimming with Reader packing enabled in both runs")
    parser.add_argument("--merge-eight", action="store_true",
                        help="Compare two B8 microbatches with one B16 and B8 loss groups")
    parser.add_argument("--merge-vocab", action="store_true",
                        help="Compare B32 vocabulary chunks with and without B8 boundaries")
    parser.add_argument("--sparse-grad", action="store_true",
                        help="Compare dense and sparse gradient writes on merged B32 vocabulary chunks")
    parser.add_argument("--pack-writer", action="store_true",
                        help="Compare packed Writer sequences with dense Writer on the same B32 rows")
    parser.add_argument("--vocab-chunk", type=int,
                        help="Effective token positions per vocabulary projection")
    parser.add_argument("--eager-backbone", action="store_true")
    args = parser.parse_args()
    if sum((args.pack_reader, args.trim_packed, args.merge_eight, args.merge_vocab, args.sparse_grad,
            args.pack_writer)) > 1:
        parser.error("Select one audit mode")
    if args.vocab_chunk is not None and args.vocab_chunk <= 0:
        parser.error("The vocabulary chunk must be positive")
    wide_vocab = args.merge_vocab or args.sparse_grad or args.pack_writer
    vocab_chunk = args.vocab_chunk or (2304 if wide_vocab else 1536)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    teacher = base.model.language_model
    kernel = configure_delta_kernel(teacher, "native", pack_writer=args.pack_writer)
    model = Student(teacher, "dynamic", route_writer_grad=True)
    initial = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
    if initial["design"]["arm"] != "dynamic":
        raise ValueError("Expected weights from the dynamic arm")
    model.load_state_dict(initial["model"])
    del base, initial
    model.to(device="cuda", dtype=torch.float32).train()
    configure_fla_convolution(teacher, model)
    del teacher
    if not args.eager_backbone:
        compile_delta_layers(model.reader.writer, dynamic=args.pack_writer)
        model.compile_reader(dynamic=args.pack_reader or args.trim_packed or args.merge_eight or wide_vocab)
    terms = torch.compile(student_terms, fullgraph=True, dynamic=True)
    candidate_terms = None
    if args.sparse_grad or args.pack_writer:
        from qwen_cot_sparse_vocab_probe import cached_sparse_terms, sparse

        sparse.prepare = torch.compile(sparse.prepare_gradient, fullgraph=True, dynamic=True)
        candidate_terms = torch.compile(cached_sparse_terms, fullgraph=True, dynamic=True)
        if args.pack_writer:
            terms = candidate_terms
    manifest = json.loads((args.cache / "manifest.json").read_text())
    context, shards = manifest["context"], manifest["splits"]["train"]
    full = CachedBatches(args.cache, context, shards,
                         pack_reader=args.trim_packed or args.merge_eight or wide_vocab,
                         trim_multiple=128 if (args.merge_eight or wide_vocab) else 0,
                         loss_group_rows=8 if wide_vocab else 0)
    trim = CachedBatches(args.cache, context, shards, trim_multiple=0 if args.pack_reader else 128,
                         pack_reader=args.pack_reader or args.trim_packed or args.merge_eight or wide_vocab,
                         loss_group_rows=8 if (args.merge_eight or wide_vocab) else 0)
    order = np.random.default_rng([64944, 0]).permutation(len(full))
    measurements = {}
    rows = 32 if wide_vocab else (16 if args.merge_eight else 8)
    reference_rows = 32 if wide_vocab else 8
    per_width = not (args.pack_reader or args.merge_eight or wide_vocab)
    for start in range(0, len(order) - rows + 1, rows):
        ids = order[start:start + rows]
        narrow = trim.batch(ids)
        width = narrow.tokens.size(1) - 1
        shape = width if per_width else narrow.count
        if (width == context and per_width) or shape in measurements:
            continue
        reference = tuple(full.batch(ids[begin:begin + reference_rows]).to("cuda")
                          for begin in range(0, rows, reference_rows))
        narrow = narrow.to("cuda")
        assert torch.cat([batch.teacher_ids for batch in reference]).equal(narrow.teacher_ids)
        assert torch.cat([batch.teacher_logp for batch in reference]).equal(narrow.teacher_logp)
        labels = torch.cat([batch.tokens[:, 1:].reshape(-1)[batch.indices] for batch in reference])
        assert labels.equal(narrow.tokens[:, 1:].reshape(-1)[narrow.indices])
        if args.merge_eight:
            assert narrow.loss_group_ends == (reference[0].count, sum(batch.count for batch in reference))
        measurements[shape] = compare(terms, model, reference, narrow, merge_vocab=args.merge_vocab,
                                      vocab_chunk=vocab_chunk, candidate_terms=candidate_terms,
                                      pack_writer=args.pack_writer)
        if args.pack_writer:
            measurements[shape]["boundary"] = check_packed_writer_boundary(model, narrow)
        print(json.dumps(measurements[shape], allow_nan=False), flush=True)
        if not per_width and len(measurements) == 2:
            break
    write_json(args.out, {"kernel": kernel, "compiled_backbone": not args.eager_backbone,
                         "vocab_chunk": vocab_chunk,
                         "measurements": measurements})


if __name__ == "__main__":
    main()

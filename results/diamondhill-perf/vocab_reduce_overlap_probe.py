"""Benchmark early synchronization of untouched input-embedding rows in tied DDP."""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl

import ddp_probe
import native_reader_web_train as trainer


@triton.jit
def pack_rows_kernel(source, addend, rows, output, elements, width: tl.constexpr, scale: tl.constexpr,
                     add: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    valid = index < elements
    row = tl.load(rows + index // width, valid, other=0).to(tl.int32)
    offset = row * width + index % width
    value = tl.load(source + offset, valid, other=0)
    if add:
        value += tl.load(addend + offset, valid, other=0)
    tl.store(output + index, value * scale, valid)


def pack_rows(source, rows, world, addend=None):
    if not source.is_contiguous() or (addend is not None and not addend.is_contiguous()):
        raise ValueError("Fused packing requires contiguous FP32 sources")
    result = source.new_empty((rows.numel(), source.size(1)))
    block = 1024
    pack_rows_kernel[(triton.cdiv(result.numel(), block),)](
        source, source if addend is None else addend, rows, result, result.numel(),
        source.size(1), 1 / world, addend is not None, block, num_warps=4,
        enable_fp_fusion=False,
    )
    return result


class VocabularyReduction:
    def __init__(self, args):
        self.args = args
        self.world = dist.get_world_size()
        self.rank = dist.get_rank()
        self.rows_per_rank = args.batch_rows // self.world
        self.last_offset = (self.rows_per_rank - 1) // args.micro * args.micro
        self.embed = None
        self.isolated = False
        self.pending = None
        self.completed = 0

    def read_rows(self, original, data, first, count):
        rows = original(data, first, count)
        step, position = divmod(first, self.args.batch_rows)
        tail_count = self.rows_per_rank - self.last_offset
        tail_start = self.last_offset * self.world
        if position != tail_start + self.rank * tail_count or not self.isolated:
            return rows
        if count != tail_count or self.pending is not None:
            raise RuntimeError("Unexpected final microbatch layout")
        global_tail = original(data, step * self.args.batch_rows + tail_start, count * self.world)
        touched = np.bincount(global_tail[:, :-1].ravel(), minlength=data.vocab) != 0
        if len(touched) != data.vocab or not (touched.any() and (~touched).any()):
            raise RuntimeError("The tied-vocabulary fixture needs two non-empty row sets")
        self.pending = {
            "step": step + 1,
            "launch_early": self.args.vocab_reduce_mode == "early" or (
                self.args.vocab_reduce_mode == "abba" and (step - 4) % 4 in (1, 2)
            ),
            "early": torch.from_numpy(np.flatnonzero(~touched)).to(self.embed.device, non_blocking=True),
            "late": torch.from_numpy(np.flatnonzero(touched)).to(self.embed.device, non_blocking=True),
        }
        return rows

    @torch.no_grad()
    def begin(self, weight, head_gradient):
        if self.pending is None or not self.pending["launch_early"]:
            return
        if weight is not self.embed or weight.grad is None or weight.grad.dtype != torch.float32:
            raise RuntimeError("This fixture needs an FP32 tied weight and at least two microbatches")
        early = self.pending["early"]
        # The input embedding contributes exactly zero to these rows on every rank.
        # Match AccumulateGrad (prior microbatches + this microbatch), then DDP predivision.
        ready = pack_rows(weight.grad, early, self.world, head_gradient)
        if self.pending["step"] == self.args.vocab_local_audit_step:
            self.pending["local_early"] = ready.clone()
        self.pending["early_buffer"] = ready
        self.pending["early_work"] = dist.all_reduce(ready, async_op=True)

    @torch.no_grad()
    def reduce(self, bucket):
        buffer = bucket.buffer()
        parameters = bucket.parameters()
        if not any(parameter is self.embed for parameter in parameters):
            buffer.div_(self.world)
            return dist.all_reduce(buffer, async_op=True).get_future().then(lambda result: result.value()[0])
        self.isolated = len(parameters) == 1
        pending, self.pending = self.pending, None
        if pending is None:
            buffer.div_(self.world)
            return dist.all_reduce(buffer, async_op=True).get_future().then(lambda result: result.value()[0])
        if not self.isolated or buffer.dtype != torch.float32 or buffer.numel() != self.embed.numel():
            raise RuntimeError("The tied weight no longer has its own contiguous FP32 DDP bucket")
        matrix = buffer.view_as(self.embed)
        early, late = pending["early"], pending["late"]
        audit = pending["step"] == self.args.vocab_local_audit_step
        if audit:
            reference = matrix / self.world
        if audit and "local_early" in pending:
            if not torch.equal(reference.index_select(0, early).view(torch.int32),
                               pending["local_early"].view(torch.int32)):
                raise RuntimeError("The untouched local vocabulary gradient changed during backward")
        if audit:
            reference_work = dist.all_reduce(reference, async_op=True)
        early_buffer = pending.get("early_buffer")
        if early_buffer is None:
            early_buffer = pack_rows(matrix, early, self.world)
            pending["early_work"] = dist.all_reduce(early_buffer, async_op=True)
        late_buffer = pack_rows(matrix, late, self.world)
        late_work = dist.all_reduce(late_buffer, async_op=True)
        self.completed += 1

        def unpack(result):
            pending["early_work"].wait()
            matrix.index_copy_(0, early, early_buffer)
            matrix.index_copy_(0, late, result.value()[0])
            if audit:
                reference_work.wait()
                delta = matrix - reference
                difference = float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(reference))
                if not difference <= 2e-6:
                    raise RuntimeError(f"Packed reduction differs from full all-reduce: relative L2 {difference}")
                if self.rank == 0:
                    print(json.dumps({"vocab_overlap_audit": pending["step"], "early_rows": early.numel(),
                                      "late_rows": late.numel(), "rows_total": matrix.size(0),
                                      "local_early_exact": "local_early" in pending,
                                      "full_reduction_exact": torch.equal(matrix.view(torch.int32),
                                                                          reference.view(torch.int32)),
                                      "full_reduction_relative_l2": difference}), flush=True)
            return buffer

        return late_work.get_future().then(unpack)


def reduce_bucket(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    return state.reduce(bucket)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--vocab-reduce-mode", choices=("slice", "early", "abba"), required=True)
    parser.add_argument("--vocab-local-audit-step", type=int)
    parser.add_argument("--micro", type=int, required=True)
    parser.add_argument("--batch-rows", type=int, required=True)
    args, _ = parser.parse_known_args()
    world = int(os.environ["WORLD_SIZE"])
    if (world != 4 or args.batch_rows % world or args.micro >= args.batch_rows // world
            or "--stream-vocab-head" not in sys.argv or "--dynamic" not in sys.argv
            or "--resume-from" in sys.argv):
        parser.error("Use the fresh, streamed, dual-path DP4 benchmark with gradient accumulation")
    for private_option in ("--vocab-reduce-mode", "--vocab-local-audit-step"):
        if private_option in sys.argv:
            index = sys.argv.index(private_option)
            del sys.argv[index:index + 2]

    original_ddp = trainer.DistributedDataParallel
    original_rows = trainer.PackedRows.rows
    original_ce = trainer.StreamedDualCE
    state = None

    def wrap_ddp(model, *positional, **keywords):
        nonlocal state
        parallel = original_ddp(model, *positional, **keywords)
        state = VocabularyReduction(args)
        state.embed = model.embed.weight
        parallel.register_comm_hook(state, reduce_bucket)
        return parallel

    def read_rows(data, first, count):
        return state.read_rows(original_rows, data, first, count)

    def tap_head(*inputs):
        result = original_ce.apply(*inputs)
        state.begin(inputs[2], result[0].grad_fn.saved_tensors[2])
        return result

    class TappedCrossEntropy:
        apply = staticmethod(tap_head)

    trainer.DistributedDataParallel = wrap_ddp
    trainer.PackedRows.rows = read_rows
    trainer.StreamedDualCE = TappedCrossEntropy
    ddp_probe.main()
    if state is None or not state.completed:
        raise RuntimeError("No isolated tied-vocabulary bucket was partitioned")
    if state.rank == 0:
        print(json.dumps({"vocab_reduce_mode": args.vocab_reduce_mode, "partitioned_updates": state.completed}),
              flush=True)


if __name__ == "__main__":
    main()

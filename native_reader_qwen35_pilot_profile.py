"""Profile a few DP4 updates with the pilot's actual microbatch and loss."""

import argparse
import json
import os
import statistics
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from transformers import Qwen3_5ForConditionalGeneration

import native_reader_qwen35_pilot as pilot


class Phases:
    def __init__(self):
        self.active = False
        self.events = []

    @contextmanager
    def record(self, name):
        if not self.active:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        cpu_start = time.perf_counter()
        start.record()
        try:
            with torch.autograd.profiler.record_function(name):
                yield
        finally:
            end.record()
            self.events.append((name, start, end, (time.perf_counter() - cpu_start) * 1000))

    def backward(self, value, name):
        if not self.active or value.grad_fn is None:
            return
        scope = self.record(name)

        def enter(_):
            scope.__enter__()

        def leave(_, __):
            scope.__exit__(None, None, None)

        value.grad_fn.register_prehook(enter)
        value.grad_fn.register_hook(leave)

    def instrument(self, obj, member, name, backward=None):
        original = getattr(obj, member)

        def wrapped(*args, **kwargs):
            with self.record(name):
                result = original(*args, **kwargs)
            if backward is not None:
                self.backward(result[0] if isinstance(result, tuple) else result, backward)
            return result

        setattr(obj, member, wrapped)

    def result(self, steps):
        totals = {}
        for name, start, end, cpu_ms in self.events:
            data = totals.setdefault(name, {"stream_ms_per_step": 0., "host_ms_per_step": 0.})
            data["stream_ms_per_step"] += start.elapsed_time(end) / steps
            data["host_ms_per_step"] += cpu_ms / steps
        self.events.clear()
        return totals


def optimizer_step(teacher, model, wrapped, opt, batches, step, config, rank, device, phases):
    opt.zero_grad(set_to_none=True)
    for micro in range(config.accumulate):
        with phases.record("data_and_copy"):
            rows = batches.train(step * config.accumulate + micro, config.batch, config.world, rank, device)
        sync = wrapped.no_sync if micro + 1 < config.accumulate else nullcontext
        with sync():
            loss, _, _, _ = pilot.loss_batch(wrapped, model, teacher, rows, config, .25, training=True, dual=True)
            with phases.record("backward_with_ddp"):
                (loss / config.accumulate).backward()
    with phases.record("clip_and_adam"):
        grad = torch.nn.utils.clip_grad_norm_(wrapped.parameters(), 1.)
        if not ((grad > 0) & torch.isfinite(grad)).item():
            raise FloatingPointError("Invalid profile gradient")
        opt.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "weights", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--warm-steps", type=int, default=8)
    parser.add_argument("--measure-steps", type=int, default=12)
    args = parser.parse_args()
    local, rank, world = (int(os.environ[key]) for key in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))
    if world != 4:
        raise ValueError("The pilot profile expects four GCDs")
    torch.set_num_threads(1)
    torch.manual_seed(3417)
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    manifest = json.loads((args.data / "manifest.json").read_text())
    batches = pilot.Batches(args.data, manifest["row_length"], manifest["splits"]["train"])
    teacher = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).model.language_model.eval().requires_grad_(False)
    kernel = pilot.configure_delta_kernel(teacher, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Unexpected pilot training kernel: {kernel}")
    state = torch.load(args.weights, map_location="cpu", weights_only=True, mmap=True)
    design = state["design"]
    if design["arm"] != "dynamic" or design["world"] != world:
        raise ValueError("Expected the dynamic DP4 pilot weights")
    model = pilot.Student(teacher, design["arm"]).requires_grad_(True)
    model.load_state_dict(state["model"])
    base = state["step"]
    del state
    config = SimpleNamespace(**design)
    model.train().to(device=device, dtype=torch.float32)
    teacher.to(device)
    wrapped = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
    wrapped.register_comm_hook(state=None, hook=bf16_compress_hook)
    opt = torch.optim.AdamW(model.parameters(), lr=config.lr, betas=(.9, .95), fused=True)
    phases = Phases()
    phases.instrument(teacher, "forward", "teacher_backbone")
    phases.instrument(model.reader, "write", "student_writer")
    phases.instrument(model.reader, "read", "student_readers")
    phases.instrument(pilot, "token_terms", "vocab_and_kl_forward")
    gdn = [layer.linear_attn for layer in (*teacher.layers, *model.reader.writer) if hasattr(layer, "linear_attn")]
    if hasattr(gdn[0], "chunk_gated_delta_rule"):
        for layer in gdn:
            phases.instrument(layer, "chunk_gated_delta_rule", "fla_chunk_forward", "fla_chunk_backward")
    else:
        phases.instrument(pilot.qwen_kernels, "torch_chunk_gated_delta_rule", "fla_chunk_forward", "fla_chunk_backward")
    linear = torch.nn.functional.linear

    def timed_vocab_projection(features, weight, bias=None):
        if phases.active and weight.shape[0] == teacher.config.vocab_size:
            with phases.record("vocab_projection_forward_or_recompute"):
                projected = linear(features, weight, bias)
            phases.backward(projected, "vocab_projection_backward")
            return projected
        return linear(features, weight, bias)

    torch.nn.functional.linear = timed_vocab_projection
    if rank == 0:
        print(f"DP4 loaded the step {base} checkpoint, warming {args.warm_steps} updates", flush=True)
    dist.barrier()

    def run(count, offset):
        for step in range(offset, offset + count):
            optimizer_step(teacher, model, wrapped, opt, batches, base + step, config, rank, device, phases)

    run(args.warm_steps, 0)
    dist.barrier()
    torch.cuda.synchronize()
    cpu_data_start = time.perf_counter()
    for batch in range(128):
        batches.train(base * config.accumulate + batch, config.batch, config.world, rank, torch.device("cpu"))
    cpu_data_ms_per_microbatch = (time.perf_counter() - cpu_data_start) * 1000 / 128
    dist.barrier()
    tick = time.perf_counter()
    run(args.measure_steps, args.warm_steps)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tick
    end_times = [None] * world
    dist.all_gather_object(end_times, elapsed)
    data_times = [None] * world
    dist.all_gather_object(data_times, cpu_data_ms_per_microbatch)
    if rank == 0:
        print(f"measured {args.measure_steps} ordinary updates, timing individual phases", flush=True)

    phases.active = True
    count = 6
    run(count, args.warm_steps + args.measure_steps)
    torch.cuda.synchronize()
    by_phase = [None] * world
    dist.all_gather_object(by_phase, phases.result(count))
    phases.active = False
    if rank == 0:
        report = dict(
            checkpoint_step=base, design=design, torch=str(torch.__version__), hip=torch.version.hip,
            effective_tokens_per_step=config.context * config.batch * config.accumulate * world,
            steady_ms_per_step=1000 * max(end_times) / args.measure_steps,
            steady_tokens_per_second=config.context * config.batch * config.accumulate * world * args.measure_steps / max(end_times),
            cpu_packed_batch_ms_median=statistics.median(data_times),
            phase_stream_ms_per_step_median={key: statistics.median(value[key]["stream_ms_per_step"] for value in by_phase)
                                             for key in by_phase[0]},
            phases_by_rank=by_phase,
            method="Warmed ordinary DP4 updates, then stream events and GDN/vocabulary autograd node hooks",
        )
        pilot.write_json(args.out, report)
        print(f"wrote {args.out}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

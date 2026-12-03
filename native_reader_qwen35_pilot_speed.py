"""Bounded DP throughput and loss parity checks for Qwen3.5 self-distillation."""

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import bf16_compress_hook
from transformers import Qwen3_5ForConditionalGeneration

from native_reader_gpu_availability import TIMING_GPU_BUSY, TimingGPUOccupied, check_timing_gpu
import native_reader_qwen35_pilot as pilot
from native_reader_qwen35_pilot import FP32MasterAdamW, load_text_teacher


class MathProbeBatches(pilot.Batches):
    def __init__(self, fixture, part, trim_multiple=0, teacher_cache=None):
        self.rows = fixture[f"{part}_tokens"]
        self.labels = fixture[f"{part}_labels"]
        self.prompts = fixture[f"{part}_prompts"]
        self.trim_multiple = trim_multiple
        self.epoch = None
        self.teacher_offsets = None
        if teacher_cache is not None:
            self.teacher_offsets = teacher_cache[f"{part}_offsets"]
            self.teacher_terms = tuple(teacher_cache[f"{part}_{term}"] for term in ("ids", "logp", "ce"))
            if not np.array_equal(np.diff(self.teacher_offsets), (self.labels != -100).sum(axis=1)):
                raise ValueError("Teacher cache row offsets do not match the supervised labels")
            count = self.teacher_offsets[-1]
            if [term.shape for term in self.teacher_terms] != [(count, 64), (count, 65), (count,)]:
                raise ValueError("Teacher cache has the wrong Top-64 or tail-bucket shape")

    def read(self, indices, device):
        labels = self.labels[indices]
        stop = labels.shape[1]
        if self.trim_multiple:
            valid = np.flatnonzero((labels != -100).any(axis=0))
            stop = min(stop, self.trim_multiple * math.ceil((valid[-1] + 1) / self.trim_multiple))
        batch = (torch.as_tensor(self.rows[indices, :stop].astype(np.int64), device=device),
                 torch.as_tensor(labels[:, :stop].astype(np.int64), device=device),
                 torch.as_tensor(self.prompts[indices, :stop], device=device))
        if self.teacher_offsets is None:
            return batch
        ranges = [slice(self.teacher_offsets[i], self.teacher_offsets[i + 1]) for i in indices]
        cached = [np.concatenate([term[sl] for sl in ranges]) for term in self.teacher_terms]
        cached[0] = cached[0].astype(np.int64)
        return (*batch, *(torch.as_tensor(item, device=device) for item in cached))


def compare_losses(model, teacher, rows, config, original_convs=(), compiled_layers=(), *, reference_terms=None,
                   original_gdn=()):
    reference = SimpleNamespace(**vars(config))
    if reference_terms is None and not original_gdn:
        reference.chunk, reference.vocab_checkpoint, reference.compiled_terms = 128, True, None
        reference.joint_vocab = False
        reference.teacher_topk_bf16 = False
        if getattr(config, "native_triplet", False):
            reference.chunk, reference.vocab_checkpoint = config.chunk, False
    elif reference_terms is not None:
        reference.compiled_terms = reference_terms
    measurements = []
    auxiliary = None
    for index, recipe in enumerate((reference, config)):
        model.zero_grad(set_to_none=True)
        with ExitStack() as scope:
            if index == 0:
                if original_gdn:
                    for owner, name, original in original_gdn:
                        scope.enter_context(patch.object(owner, name, original))
                elif getattr(model, "pack_middle", False):
                    scope.enter_context(patch.object(model, "pack_middle", False))
                else:
                    for owner, name, original in original_convs:
                        scope.enter_context(patch.object(owner, name, original))
                for block in compiled_layers:
                    scope.enter_context(patch.object(block, "_compiled_call_impl", None))
            loss, metrics, _, _ = pilot.loss_batch(model, model, teacher, rows, recipe, .25, training=True,
                                                  dual=config.arm == "dynamic")
        if index == 1 and model.route_writer_grad:
            if getattr(config, "native_mode", None):
                writer = model.writer[-1].self_attn.k_proj.weight
                reader = model.middle[0].linear_attn.in_proj_qkv.weight
            else:
                writer = model.reader.bank_writer.attention.k_proj.weight
                reader = model.reader.middle[0].attention.q_proj.weight
            from_route = torch.autograd.grad(metrics["route_loss"], (writer, reader), retain_graph=True, allow_unused=True)
            auxiliary = dict(writer_grad_norm=float(from_route[0].norm()), reader_grad_present=from_route[1] is not None)
            if auxiliary["writer_grad_norm"] <= 0 or auxiliary["reader_grad_present"]:
                raise ValueError("Unexpected auxiliary route gradient path")
        loss.backward()
        samples = torch.cat([p.grad.detach().flatten()[::4093].float()
                             for p in model.parameters() if p.grad is not None])
        norm = torch.nn.utils.get_total_norm([p.grad for p in model.parameters() if p.grad is not None])
        measurements.append((dict(loss=float(loss.detach()), grad_norm=float(norm), **{k: float(v.detach()) for k, v in metrics.items()}),
                             samples))
    model.zero_grad(set_to_none=True)
    before, after = measurements
    return dict(reference=before[0], candidate=after[0], auxiliary=auxiliary, sampled_gradient_relative_l2=float(
        torch.linalg.vector_norm(before[1] - after[1]) / torch.linalg.vector_norm(before[1])))


def compare_microbatches(model, teacher, rows, config, microbatch):
    """Hold tokens and parameters fixed while changing how the backward is batched."""
    results = []
    for batches in (rows.split(microbatch), (rows,)):
        model.zero_grad(set_to_none=True)
        loss_sum = rows.new_zeros((), dtype=torch.float32)
        for batch in batches:
            loss, _, _, _ = pilot.loss_batch(model, model, teacher, batch, config, .25, training=True,
                                            dual=config.arm == "dynamic")
            (loss / len(batches)).backward()
            loss_sum.add_(loss.detach() / len(batches))
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        sample = torch.cat([gradient.flatten()[::4093].float() for gradient in gradients])
        results.append((float(loss_sum), float(torch.nn.utils.get_total_norm(gradients)), sample))
        del gradients
    model.zero_grad(set_to_none=True)
    (before, ref_norm, ref_grad), (after, new_norm, new_grad) = results
    return {"reference_loss": before, "candidate_loss": after, "reference_grad_norm": ref_norm,
            "candidate_grad_norm": new_norm,
            "sampled_gradient_relative_l2": float((new_grad - ref_grad).norm() / ref_grad.norm())}


def main(*, student_loss=None, delta_transform=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--weights", type=Path, help="Student checkpoint to benchmark instead of a fresh retrofit")
    p.add_argument("--native-mode", choices=("dyn20_32", "static24_l1_16_l25_32"),
                   help="Benchmark a native text-only student initialized from the 4B teacher")
    p.add_argument("--math-probe", type=Path, help="Masked math batches for the native three-path objective")
    p.add_argument("--math-teacher-cache", type=Path, help="Frozen teacher Top-64 targets for this math fixture")
    p.add_argument("--math-trim-multiple", type=int, default=0, help="Trim the training batch's right padding")
    p.add_argument("--pack-native-middle", action="store_true")
    p.add_argument("--checkpoint-native-middle", action="store_true")
    p.add_argument("--native-gdn", choices=("gva", "value-first", "gva-value-first"),
                   help="Replace the cache-free student DeltaNet schedule")
    p.add_argument("--zero-optimizer", action="store_true", help="Shard FP32 AdamW state across DDP ranks")
    p.add_argument("--zero-bucket-params", action="store_true", help="Broadcast contiguous ZeRO parameter shards")
    p.add_argument("--fp32-reduce", action="store_true", help="Keep the DDP gradient reduction in FP32")
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--accumulate", type=int, required=True)
    p.add_argument("--chunk", type=int, required=True)
    p.add_argument("--vocab-checkpoint", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile-vocab", action="store_true")
    p.add_argument("--compile-reader", action="store_true")
    p.add_argument("--blas", choices=("cublas", "cublaslt"))
    p.add_argument("--tuning", type=Path)
    p.add_argument("--route-objective", choices=("ce", "teacher-boundary"), default="ce")
    p.add_argument("--route-deep-rate", type=float, default=.31)
    p.add_argument("--route-group-rows", type=int, default=0)
    p.add_argument("--route-writer-grad", action="store_true")
    p.add_argument("--parity", action="store_true")
    p.add_argument("--parity-microbatch", type=int)
    p.add_argument("--audit-ddp", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--stage-timing", action="store_true", help="Record native three-path update phases")
    p.add_argument("--fla-conv", action="store_true")
    p.add_argument("--joint-vocab", action="store_true")
    p.add_argument("--teacher-topk-bf16", action="store_true")
    p.add_argument("--compile-writer", action="store_true")
    p.add_argument("--compile-teacher", action="store_true")
    p.add_argument("--warm", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--dev-rows", type=int, default=0)
    p.add_argument("--dev-batch", type=int, help="Hold the validation batch fixed across training batch sizes")
    p.add_argument("--eager-dev", action="store_true", help="Use a common eager validation path after timing")
    a = p.parse_args()
    if a.dev_batch is None:
        a.dev_batch = a.batch
    if min(a.batch, a.accumulate, a.chunk, a.steps, a.dev_batch) <= 0 or min(a.warm, a.dev_rows) < 0:
        p.error("Invalid batch or duration")
    if not 0 < a.route_deep_rate < 1 or a.route_group_rows < 0:
        p.error("Invalid route budget or group size")
    if a.route_group_rows and (a.batch % a.route_group_rows or a.dev_batch % a.route_group_rows
                               or a.dev_rows % a.route_group_rows):
        p.error("The route group must divide the training and validation batches")
    if a.parity_microbatch is not None and (not 0 < a.parity_microbatch < a.batch
                                           or a.batch % a.parity_microbatch or a.accumulate != 1):
        p.error("The parity microbatch must divide the training batch without gradient accumulation")
    if student_loss is not None and not a.compile_vocab:
        p.error("The replacement vocabulary loss requires --compile-vocab")
    torch.set_num_threads(1)
    torch.manual_seed(3417)
    local, rank, world = (int(os.environ.get(k, 1 if k == "WORLD_SIZE" else 0))
                          for k in ("LOCAL_RANK", "RANK", "WORLD_SIZE"))
    if a.zero_optimizer and (world < 2 or a.audit_ddp):
        p.error("--zero-optimizer requires multiple ranks and per-rank optimizer state")
    if a.zero_bucket_params and not a.native_mode:
        p.error("--zero-bucket-params requires the native ZeRO-1 benchmark")
    if (a.native_mode is None) == (a.weights is None):
        p.error("Specify either a fresh --native-mode or existing --weights")
    if a.native_mode and (not a.zero_optimizer or a.fp32_reduce):
        p.error("The native 4B benchmark uses ZeRO-1 with BF16 replicas and all-reduce")
    if a.math_probe and (not a.native_mode or a.vocab_checkpoint or a.parity_microbatch):
        p.error("Math-probe timing uses native training, no vocabulary recomputation, and fixed batches")
    if a.stage_timing and not a.math_probe:
        p.error("Stage timing requires the masked three-path benchmark")
    if a.math_trim_multiple < 0 or (a.math_trim_multiple and not a.math_probe):
        p.error("Padding trim requires masked math batches and a positive multiple")
    if a.math_teacher_cache and not a.math_probe:
        p.error("Cached teacher supervision requires the math fixture it was scored on")
    if a.pack_native_middle and (not a.math_probe or not a.fla_conv):
        p.error("Packed native Middle needs masked math batches and FLA convolution")
    if (a.pack_native_middle or a.checkpoint_native_middle) and a.native_mode != "dyn20_32":
        p.error("Native Middle options require dyn20_32")
    if a.native_gdn and (not a.native_mode or a.pack_native_middle or a.compile_writer or a.compile_reader):
        p.error("Native GDN tuning requires the eager native student with rectangular Middle batches")
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if a.blas is not None:
        torch.backends.cuda.preferred_blas_library(a.blas)
    if a.tuning is not None:
        from native_reader_training_bench import configure_tunable

        configure_tunable(a)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    data = json.loads((a.data / "manifest.json").read_text())
    fixture = np.load(a.math_probe, allow_pickle=False) if a.math_probe else None
    fixture_sha = hashlib.sha256(a.math_probe.read_bytes()).hexdigest() if fixture is not None else None
    teacher_cache = None
    if a.math_teacher_cache:
        with np.load(a.math_teacher_cache, allow_pickle=False) as cached:
            identity = json.loads(str(cached["identity"]))
            expected = dict(fixture_sha256=fixture_sha, fla_conv=a.fla_conv, torch=str(torch.__version__),
                            checkpoint_index_sha256=hashlib.sha256(
                                (a.model / "model.safetensors.index.json").read_bytes()).hexdigest())
            if any(identity.get(key) != value for key, value in expected.items()):
                raise ValueError("Teacher cache identity differs from this benchmark")
            teacher_cache = {key: cached[key] for key in cached.files if key != "identity"}
    if fixture is not None:
        train = MathProbeBatches(fixture, "train", a.math_trim_multiple, teacher_cache)
        context = train.rows.shape[1]
    else:
        train = pilot.Batches(a.data, data["row_length"], data["splits"]["train"])
        context = data["context"]
    teacher = (load_text_teacher(a.model) if a.native_mode else
               Qwen3_5ForConditionalGeneration.from_pretrained(a.model, local_files_only=True,
                   dtype=torch.bfloat16, attn_implementation="sdpa").model.language_model.eval().requires_grad_(False))
    kernel = pilot.configure_delta_kernel(teacher, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected native FLA, found {kernel}")
    if delta_transform is not None:
        delta_transform(teacher)
    if a.native_mode:
        from copy import deepcopy
        from qwen_native_skip import NativeSkipLM

        model = NativeSkipLM(deepcopy(teacher), a.native_mode, route_writer_grad=a.route_writer_grad)
        model.pack_middle = a.pack_native_middle
        model.checkpoint_middle = a.checkpoint_native_middle
        design = dict(arm="dynamic" if model.is_dynamic else "static24", topk=64,
                      kl_direction="teacher-student", lr=1e-4)
        source_step = 0
    else:
        state = torch.load(a.weights, map_location="cpu", weights_only=True, mmap=True)
        design = state["design"]
        model = pilot.Student(teacher, design["arm"], route_writer_grad=a.route_writer_grad)
        model.load_state_dict(state["model"])
        source_step = state["step"]
        del state
    model.requires_grad_(True).train().to(device=device, dtype=torch.bfloat16 if a.native_mode else torch.float32)
    if teacher_cache is None:
        teacher.to(device)
    compiled_layers = []
    if a.compile_reader:
        if a.native_mode:
            compiled_layers.extend((*model.middle, *model.tail) if model.is_dynamic else model.layers)
        else:
            model.compile_reader()
    if a.compile_writer:
        compiled_layers.extend((model.writer if model.is_dynamic else model.layers[:16]) if a.native_mode
                               else model.reader.writer)
    if a.compile_teacher:
        compiled_layers.extend(teacher.layers)
    pilot.compile_delta_layers(compiled_layers)
    original_convs = pilot.configure_fla_convolution(teacher, model) if a.fla_conv else ()
    original_gdn = ()
    if a.native_gdn:
        from native_reader_qwen35_gdn import configure_student_gdn

        original_gdn = configure_student_gdn(model, grouped=a.native_gdn.startswith("gva"),
                                             value_first=a.native_gdn.endswith("value-first"))
    cfg = SimpleNamespace(arm=design["arm"], native_mode=a.native_mode, native_triplet=a.math_probe is not None,
                          topk=design["topk"],
                          kl_direction=design["kl_direction"], chunk=a.chunk,
                          route_objective=a.route_objective, route_deep_rate=a.route_deep_rate,
                          route_group_rows=a.route_group_rows,
                          vocab_checkpoint=a.vocab_checkpoint, joint_vocab=a.joint_vocab,
                          teacher_topk_bf16=a.teacher_topk_bf16, compiled_terms=torch.compile(
                              student_loss or pilot.student_terms, fullgraph=True, dynamic=False)
                          if a.compile_vocab else None)
    parity = None
    if a.parity:
        reference_rows = train.train(37, a.batch, world, rank, device)
        if student_loss is None:
            parity = compare_losses(model, teacher, reference_rows, cfg, original_convs, compiled_layers,
                                    original_gdn=original_gdn)
        else:
            reference_terms = torch.compile(pilot.student_terms, fullgraph=True, dynamic=False)
            parity = compare_losses(model, teacher, reference_rows, cfg, reference_terms=reference_terms)
    microbatch_parity = None
    if a.parity_microbatch is not None:
        reference_rows = train.train(37, a.batch, world, rank, device)
        microbatch_parity = compare_microbatches(model, teacher, reference_rows, cfg, a.parity_microbatch)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    student = model
    if world > 1:
        student = DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
        if not (a.fp32_reduce or a.native_mode):
            student.register_comm_hook(None, bf16_compress_hook)
    if a.native_mode:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt = ZeroRedundancyOptimizer(model.parameters(), optimizer_class=FP32MasterAdamW,
                                      parameters_as_bucket_view=a.zero_bucket_params,
                                      lr=design["lr"], betas=(.9, .95))
    else:
        opt = pilot.make_optimizer(model, design["lr"], shard=a.zero_optimizer)
    if rank == 0:
        print(f"running {cfg.arm}, batch {a.batch}, accumulate {a.accumulate}, chunk {a.chunk}, "
              f"checkpoint {a.vocab_checkpoint}, compile {a.compile_vocab}", flush=True)

    supervised = torch.zeros((), device=device, dtype=torch.long)
    computed_input = 0
    traces = []

    def update(step):
        nonlocal computed_input
        trace = []

        def mark(name):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            trace.append((name, event))

        timed = a.stage_timing and a.warm <= step < a.warm + a.steps
        cfg.record_phase = mark if timed else None
        if timed:
            mark("start")
        opt.zero_grad(set_to_none=True)
        batches = [train.train(step * a.accumulate + micro, a.batch, world, rank, device)
                   for micro in range(a.accumulate)]
        if cfg.native_triplet:
            counts = [(batch[1] != -100).sum() for batch in batches]
            total = torch.stack(counts).sum()
            dist.all_reduce(total)
            normalized = [count * world / total for count in counts]
            if a.warm <= step < a.warm + a.steps:
                supervised.add_(total)
                computed_input += sum(batch[0].numel() for batch in batches)
        else:
            normalized = [1 / a.accumulate] * a.accumulate
        if timed:
            mark("input_and_count_reduce")
        for micro, (rows, scale) in enumerate(zip(batches, normalized, strict=True)):
            sync = student.no_sync() if world > 1 and micro + 1 < a.accumulate else nullcontext()
            with sync:
                loss, metrics, _, _ = pilot.loss_batch(student, model, teacher, rows, cfg, .25, training=True,
                                                       dual=cfg.arm == "dynamic")
                if timed:
                    mark("vocab_and_loss")
                (loss * scale).backward()
                if timed:
                    mark("backward_with_ddp" if micro + 1 == a.accumulate else "backward_local")
        if a.native_mode:
            grad = pilot.clip_bf16_grad_norm(student.parameters(), 1.)
        else:
            grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
        if not ((grad > 0) & torch.isfinite(grad)).item():
            raise FloatingPointError("Invalid training gradient")
        if timed:
            mark("clip_and_check")
            sync_params = opt._sync_params

            def broadcast():
                mark("adamw")
                sync_params()
                mark("zero_broadcast")

            with patch.object(opt, "_sync_params", broadcast):
                opt.step()
            mark("optimizer_return")
            traces.append(trace)
        else:
            opt.step()
        cfg.record_phase = None
        return loss, grad, metrics

    start_time = None
    first_update = None
    for step in range(a.warm + a.steps):
        if step == a.warm:
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize()
            check_timing_gpu()
            start_time = time.perf_counter()
        loss, grad, metrics = update(step)
        if step == 0:
            first_update = dict(loss=float(loss.detach()), grad_norm=float(grad),
                                **{name: float(value.detach()) for name, value in metrics.items()})
            if rank == 0:
                print("first update", json.dumps(first_update), flush=True)
    torch.cuda.synchronize()
    assert start_time is not None
    elapsed = time.perf_counter() - start_time
    check_timing_gpu()
    results = dict(rank=rank, elapsed=elapsed, memory_gib=torch.cuda.max_memory_reserved() / 2**30,
                   grad_norm=float(grad), loss=float(loss.detach()), deep_ce=float(metrics["deep_ce"].detach()),
                   parity=parity, microbatch_parity=microbatch_parity, first_update=first_update)
    if cfg.native_triplet:
        results["computed_input_tokens"] = computed_input
    if a.stage_timing:
        stages = []
        for trace in traces:
            elapsed_per_stage = {}
            for (_, start), (name, end) in zip(trace, trace[1:]):
                elapsed_per_stage[name] = elapsed_per_stage.get(name, 0.) + start.elapsed_time(end)
            stages.append(elapsed_per_stage)
        results["stages_ms"] = {name: float(np.median([row[name] for row in stages])) for name in stages[0]}
    if a.native_mode:
        def fingerprint(tensors):
            samples = torch.cat([t.detach().flatten()[::4093] for t in tensors])
            return hashlib.sha256(samples.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

        results["sample_sha256"] = dict(
            params=fingerprint(model.parameters()),
            gradients=fingerprint(p.grad for p in model.parameters() if p.grad is not None),
            adamw=fingerprint(state[key] for state in opt.optim.state.values()
                              for key in ("master", "exp_avg", "exp_avg_sq", "step")))
    if a.audit_ddp:
        from native_reader_training_bench import tensor_fingerprint

        params = tuple(model.parameters())
        results["state_sha256"] = {
            "weights": tensor_fingerprint(params),
            "gradients": tensor_fingerprint(p.grad for p in params),
            "moments": tensor_fingerprint(
                opt.state[p][key] for p in params if opt.state[p] for key in ("exp_avg", "exp_avg_sq")
            ),
        }
    if a.dev_rows:
        dev = (MathProbeBatches(fixture, "dev", teacher_cache=teacher_cache) if fixture is not None else
               pilot.Batches(a.data, data["row_length"], data["splits"]["dev"]))
        if a.dev_rows > len(dev.rows):
            raise ValueError("The validation panel exceeds the packed development split")
        eval_cfg = SimpleNamespace(**vars(cfg))
        eval_cfg.dev_rows, eval_cfg.batch = a.dev_rows, a.dev_batch
        eval_cfg.teacher_topk_bf16 = False
        with ExitStack() as scope:
            if a.eager_dev:
                reader_blocks = () if a.native_mode else (*model.reader.middle, *model.reader.tail)
                for block in (*compiled_layers, *reader_blocks):
                    scope.enter_context(patch.object(block, "_compiled_call_impl", None))
            results["dev"] = pilot.validate(model, teacher, dev, eval_cfg, device)
    if a.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
            update(a.warm + a.steps)
            torch.cuda.synchronize()
        check_timing_gpu()
        operators = sorted(trace.key_averages(), key=lambda row: row.self_device_time_total, reverse=True)
        results["profile"] = [
            {"operator": row.key, "count": row.count, "self_gpu_ms": row.self_device_time_total / 1000}
            for row in operators[:80] if row.self_device_time_total > 0
        ]
    peers = [None] * world
    if world > 1:
        dist.all_gather_object(peers, results)
    else:
        peers[0] = results
    if a.audit_ddp and any(peer["state_sha256"] != peers[0]["state_sha256"] for peer in peers):
        raise RuntimeError("The final distributed gradient, weights or optimizer moments differ across ranks")
    if a.native_mode and any(peer["sample_sha256"]["params"] != peers[0]["sample_sha256"]["params"] for peer in peers):
        raise RuntimeError("The sampled BF16 replicas differ after the ZeRO update")
    if rank == 0:
        tokens = world * a.batch * a.accumulate * context
        duration = max(r["elapsed"] for r in peers)
        report = dict(world=world, arm=cfg.arm, native_mode=a.native_mode, checkpoint_step=source_step,
                      writer_layers=getattr(model, "writer_end", None) if a.native_mode else model.reader.writer_layers,
                      layers=teacher.config.num_hidden_layers, parameters=sum(p.numel() for p in model.parameters()),
                      zero_optimizer=a.zero_optimizer, zero_bucket_params=a.zero_bucket_params,
                      grad_reduce="fp32" if a.fp32_reduce else "bf16",
                      batch=a.batch, accumulate=a.accumulate,
                      chunk=a.chunk, vocab_checkpoint=a.vocab_checkpoint, compile_vocab=a.compile_vocab,
                      fla_conv=a.fla_conv,
                      joint_vocab=a.joint_vocab, compile_writer=a.compile_writer,
                      teacher_topk_bf16=a.teacher_topk_bf16,
                      student_loss=student_loss.__name__ if student_loss is not None else "reference",
                      delta_transform=delta_transform.__name__ if delta_transform is not None else None,
                      native_gdn=a.native_gdn, modified_gdn_layers=len(original_gdn),
                      compile_teacher=a.compile_teacher,
                      compile_reader=a.compile_reader, blas=str(torch.backends.cuda.preferred_blas_library()),
                      tuning=str(a.tuning) if a.tuning is not None else None,
                      route_objective=a.route_objective, route_writer_grad=a.route_writer_grad,
                      route_deep_rate=a.route_deep_rate, route_group_rows=a.route_group_rows,
                      effective_tokens_per_step=tokens, steps=a.steps, dev_batch=a.dev_batch, eager_dev=a.eager_dev,
                      ms_per_step=duration * 1000 / a.steps,
                      tokens_per_second=tokens * a.steps / duration, max_reserved_gib=max(r["memory_gib"] for r in peers),
                      torch=str(torch.__version__), hip=torch.version.hip, kernel=kernel, ranks=peers)
        if cfg.native_triplet:
            computed = sum(rank_result["computed_input_tokens"] for rank_result in peers)
            report.update(native_triplet=True, math_probe_sha256=fixture_sha, cached_teacher=teacher_cache is not None,
                          supervised_tokens=int(supervised), supervised_tokens_per_second=int(supervised) / duration,
                          computed_input_tokens=computed, computed_input_tokens_per_second=computed / duration,
                          math_trim_multiple=a.math_trim_multiple, pack_native_middle=a.pack_native_middle,
                          checkpoint_native_middle=a.checkpoint_native_middle)
        if not math.isfinite(report["tokens_per_second"]):
            raise FloatingPointError("Invalid throughput")
        pilot.write_json(a.out, report)
        print(json.dumps({k: v for k, v in report.items() if k != "ranks"}), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except TimingGPUOccupied as error:
        print(error, flush=True)
        raise SystemExit(TIMING_GPU_BUSY) from error

"""Train native shared-KV ReaderLMs from scratch with a common packed data stream."""

import argparse
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel

from native_reader_model import ReaderLM, Shape
from native_reader_web_vocab import PackedVocabularyCE, StreamedDualCE, StreamedPathCE


def shape_for(layers, vocab, context):
    return Shape(layers=layers, vocab=vocab, max_seq=context, ffn_hidden=2048)


def token_ce(hidden, weight, labels):
    return F.cross_entropy(F.linear(hidden, weight).float(), labels, reduction="none")


def make_router(width):
    return nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 1))


def route_targets(gain, deep_rate, group_tokens=None):
    if group_tokens is not None:
        gain = gain.reshape(-1, group_tokens)
    count = max(1, round(deep_rate * gain.size(-1)))
    if group_tokens is None:
        indices = gain.topk(count, sorted=False).indices
    else:
        # Resolve equal gains by token order for both split and packed microbatches.
        indices = gain.argsort(dim=-1, descending=True, stable=True)[..., :count]
    target = torch.zeros_like(gain, dtype=torch.float32)
    target.scatter_(-1, indices, (gain.gather(-1, indices) > 0).float())
    return target.flatten()


class WebReader(ReaderLM):
    def __init__(self, shape, dynamic, head_chunk=2048, compile_head=False, *,
                 compile_blocks=False, compile_projections=False, wave64_swiglu=False,
                 router_group_rows=None, wave64_query_rope=False, packed_vocab_library=None,
                 packed_vocab_forward_chunk=None, wave64_padded_ffn=False):
        super().__init__(shape, shared=True)
        self.router = make_router(shape.width) if dynamic else None
        self.router_group_rows = router_group_rows
        self.query_rope_batches = ()
        if wave64_query_rope:
            from native_reader_rope_attention import FUSED_QUERY_BATCHES

            self.query_rope_batches = FUSED_QUERY_BATCHES
            # Give compiled Query and Key rotation the same rounded inputs.
            self.register_buffer("rope_cos_bf16", self.cos.bfloat16(), persistent=False)
            self.register_buffer("rope_sin_bf16", self.sin.bfloat16(), persistent=False)
        if wave64_swiglu:
            from native_reader_wave64_swiglu import activate

            for block in self.blocks:
                block.ffn_activation = activate
        if wave64_padded_ffn:
            from native_reader_wave64_ffn import prepare_ffn

            prepare_ffn(self.blocks)
        self.head_chunk = head_chunk
        self.ce = torch.compile(token_ce, fullgraph=True, dynamic=False) if compile_head else token_ce
        self.streamed_ce = self.ce
        if packed_vocab_library is not None:
            self.streamed_ce = PackedVocabularyCE(self.ce, packed_vocab_library,
                                                   forward_chunk=packed_vocab_forward_chunk)
        self.compiled_writer = self.compiled_reader = None
        compile_options = {"triton.cudagraphs": False}
        if compile_projections:
            self.compiled_writer = torch.compile(self.writer_block, fullgraph=True, dynamic=False,
                                                 options=compile_options)
            self.compiled_reader = torch.compile(self.reader_block, fullgraph=True, dynamic=False,
                                                 options=compile_options)
        elif compile_blocks:
            for block in self.blocks:
                block.compile(fullgraph=True, dynamic=False, options=compile_options)

    def writer_block(self, block, x, cos, sin):
        shape = self.s
        norm = block.attn_norm(x)
        bank = self.memory(block.kv, norm, cos, sin, None, 0, 0)
        return block(x, norm, *bank, cos, sin, shape.heads, shape.dim, True)

    def reader_block(self, block, x, norm, bank, cos, sin):
        shape = self.s
        norm = block.attn_norm(x) if norm is None else norm
        return block(x, norm, *bank, cos, sin, shape.heads, shape.dim, True)

    def apply_reader(self, x, bank, cos, sin, start, end, first_norm=None):
        forward = self.reader_block if self.compiled_reader is None else self.compiled_reader
        for i in range(start, end):
            block = self.blocks[i]
            norm = first_norm if i == start else None
            x = forward(block, x, norm, bank, cos, sin)
        return x

    def path_losses(self, hidden, labels):
        hidden = self.final(hidden).flatten(0, 1)
        return torch.cat([self.ce(x, self.embed.weight, y)
                          for x, y in zip(hidden.split(self.head_chunk), labels.split(self.head_chunk))])

    def hidden_paths(self, ids, dual):
        shape = self.s
        phases = (self.cos, self.sin)
        if (ids.size(0) in self.query_rope_batches and ids.size(1) == 1024
                and torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
                and torch.get_autocast_dtype("cuda") == torch.bfloat16):
            phases = self.rope_cos_bf16, self.rope_sin_bf16
        cos, sin = (part[:ids.size(1)] for part in phases)
        x = self.embed(ids)
        if torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        forward = self.writer_block if self.compiled_writer is None else self.compiled_writer
        for i in range(shape.split):
            x = forward(self.blocks[i], x, cos, sin)
        writer = x
        norm = self.blocks[shape.split].attn_norm(writer)
        bank = self.memory(self.bank_proj, norm, cos, sin, None, shape.split, 0)
        deep = self.apply_reader(writer, bank, cos, sin, shape.split, shape.layers, norm)
        short = None
        if dual:
            short = self.apply_reader(writer, bank, cos, sin, shape.layers - shape.keep_tail, shape.layers)
        return deep, short, writer

    def losses(self, ids, labels, dual):
        deep, short, writer = self.hidden_paths(ids, dual)
        labels = labels.flatten()
        deep_ce = self.path_losses(deep, labels)
        if short is None:
            return deep_ce, None, None
        short_ce = self.path_losses(short, labels)
        return deep_ce, short_ce, self.router(writer).flatten().float()

    def forward(self, ids, labels, short_weight, deep_rate, *, head_gradient_scale=None):
        if head_gradient_scale is not None:
            return self.streamed_forward(ids, labels, short_weight, deep_rate, head_gradient_scale)
        deep, short, scores = self.losses(ids, labels, dual=short_weight > 0)
        deep_mean = deep.mean()
        if short is None:
            zero = deep_mean.detach().new_zeros(())
            return deep_mean, torch.stack((deep_mean.detach(), zero, zero))
        gain = (short.detach() - deep.detach()).clamp_min_(0)
        group_tokens = None if self.router_group_rows is None else self.router_group_rows * ids.size(1)
        route = F.binary_cross_entropy_with_logits(scores, route_targets(gain, deep_rate, group_tokens))
        short_mean = short.mean()
        loss = deep_mean + short_weight * short_mean + 0.05 * route
        return loss, torch.stack((deep_mean.detach(), short_mean.detach(), route.detach()))

    def streamed_forward(self, ids, labels, short_weight, deep_rate, gradient_scale):
        deep_state, short_state, writer = self.hidden_paths(ids, dual=short_weight > 0)
        deep_hidden = self.final(deep_state).flatten(0, 1)
        inputs = self.embed.weight, labels.flatten(), self.streamed_ce, self.head_chunk, gradient_scale
        if short_state is None:
            loss, _ = StreamedPathCE.apply(deep_hidden, *inputs)
            zero = loss.detach().new_zeros(())
            return loss, torch.stack((loss.detach(), zero, zero))
        short_hidden = self.final(short_state).flatten(0, 1)
        token_loss, deep, short = StreamedDualCE.apply(deep_hidden, short_hidden, *inputs, short_weight)
        deep_mean, short_mean = deep.mean(), short.mean()
        gain = (short - deep).clamp_min_(0)
        group_tokens = None if self.router_group_rows is None else self.router_group_rows * ids.size(1)
        scores = self.router(writer).flatten().float()
        route = F.binary_cross_entropy_with_logits(scores, route_targets(gain, deep_rate, group_tokens))
        return token_loss + 0.05 * route, torch.stack((deep_mean, short_mean, route.detach()))


class PackedRows:
    def __init__(self, directory):
        self.directory = directory
        payload = (directory / "manifest.json").read_bytes()
        self.fingerprint = hashlib.sha256(payload).hexdigest()
        self.meta = json.loads(payload)
        self.width = self.meta["row_length"]
        self.rows_per_shard = self.meta["rows_per_shard"]
        self.vocab = self.meta["vocab"]
        self.train_rows = self.meta["target_rows"]["train"]
        extension = directory / "extension.json"
        if extension.exists():
            state = json.loads(extension.read_text())
            if state["manifest_sha256"] != self.fingerprint or state["verified_prefix_rows"] != self.train_rows:
                raise ValueError("Training extension uses a different packed prefix")
            self.train_rows = state["rows"]["train"]
        self.current = None, None

    def rows(self, first, count):
        index, local = divmod(first, self.rows_per_shard)
        if local + count > self.rows_per_shard:
            raise ValueError("A microbatch crossed a packed shard boundary")
        if index != self.current[0]:
            path = self.directory / f"train-{index:06d}.u16"
            start = time.monotonic()
            while not path.is_file():
                if time.monotonic() - start > 300:
                    raise FileNotFoundError(path)
                time.sleep(1)
            self.current = index, np.memmap(path, mode="r", dtype="<u2", shape=(self.rows_per_shard, self.width))
        return self.current[1][local:local + count]


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def log_row(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value) + "\n")
    print(json.dumps(value), flush=True)


def schedule(step, warmup, stable, end):
    if step <= warmup:
        return step / warmup, 0.0
    fraction = min(1.0, max(0.0, (step - stable) / (end - stable)))
    return 0.1 + 0.9 * (1.0 + math.cos(math.pi * fraction)) / 2, fraction


@torch.no_grad()
def validate(model, data, rank, world, device, micro, deep_rate):
    count = data.meta["target_rows"]["dev"]
    source = np.memmap(data.directory / "dev-000000.u16", mode="r", dtype="<u2", shape=(count, data.width))
    sizes = np.fromfile(data.directory / "token_bytes.u16", dtype="<u2").astype(np.int32)
    sizes = torch.from_numpy(sizes).to(device)
    sums = torch.zeros(5, device=device, dtype=torch.float64)
    own_rows = source[rank::world]
    for start in range(0, len(own_rows), micro):
        tokens = torch.from_numpy(own_rows[start:start + micro].astype(np.int64)).to(device)
        labels = tokens[:, 1:].contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            deep, short, scores = model.losses(tokens[:, :-1].contiguous(), labels, model.router is not None)
        length = sizes[labels.flatten()]
        valid = length > 0
        sums[0] += (deep * valid).double().sum()
        sums[1] += length.sum()
        if short is not None:
            choose = scores >= 0
            sums[2] += (short * valid).double().sum()
            sums[3] += (torch.where(choose, deep, short) * valid).double().sum()
            sums[4] += choose.sum()
    dist.all_reduce(sums)
    deep, nbytes, short, online, selected = sums.tolist()
    scale = nbytes * math.log(2)
    result = {"deep_bpb": deep / scale, "bytes": int(nbytes)}
    if model.router is not None:
        result.update(short_bpb=short / scale, threshold0_bpb=online / scale,
                      threshold0_deep_rate=selected / (count * model.s.max_seq), train_deep_rate=deep_rate)
    return result


def run(args, *, overlap_metrics=False):
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    if (args.aotriton_split_library is not None or args.wave64_swiglu or args.wave64_padded_ffn
            or args.packed_vocab_library is not None):
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        if not arch.startswith("gfx90a"):
            raise ValueError("The supplied ROCm kernels are intended for gfx90a")
    if args.tuning_table is not None:
        from torch.cuda import tunable

        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename(os.devnull)
        if not tunable.read_file(str(args.tuning_table)):
            raise ValueError(f"Cannot load TunableOp table {args.tuning_table}")
    total_bytes = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gib * 2**30 / total_bytes), device)
    dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(args.seed)
    data = PackedRows(args.data)
    context = data.meta["context"]
    if args.packed_vocab_library is not None and data.vocab != PackedVocabularyCE.vocab:
        raise ValueError("The packed vocabulary library requires the 50,257-token vocabulary")
    if (args.micro < 1 or args.batch_rows < world or args.batch_rows % world
            or data.rows_per_shard % args.batch_rows):
        raise ValueError("Global rows must divide the shard and split evenly across ranks")
    rows_per_rank = args.batch_rows // world
    router_group_rows = args.router_group_rows
    if router_group_rows is not None and rows_per_rank % router_group_rows:
        raise ValueError("Rows per rank must be divisible by --router-group-rows")
    if args.wave64_stage_ffn_weights and (args.micro not in (32, 48) or context != 1024):
        raise ValueError("--wave64-stage-ffn-weights requires 32 or 48 rows and context 1024")
    if args.steps * args.batch_rows > data.train_rows:
        raise ValueError("Training budget exceeds the prepared data prefix")
    warmup = args.warm_steps or max(1, round(0.02 * args.steps))
    stable = args.stable_steps or round(0.88 * args.steps)
    if not warmup <= stable < args.steps:
        raise ValueError("Invalid WSD schedule")
    shape = shape_for(args.layers, data.vocab, context)
    model = WebReader(shape, args.dynamic, args.head_chunk, args.compile_head,
                      compile_blocks=args.compile_blocks, compile_projections=args.compile_projections,
                      wave64_swiglu=args.wave64_swiglu, router_group_rows=router_group_rows,
                      wave64_query_rope=args.wave64_query_rope, packed_vocab_library=args.packed_vocab_library,
                      packed_vocab_forward_chunk=args.packed_vocab_forward_chunk,
                      wave64_padded_ffn=args.wave64_padded_ffn).to(device)
    model.init_weights()
    refresh_ffn_weights = None
    if args.wave64_stage_ffn_weights:
        from native_reader_wave64_ffn import stage_ffn_weights

        refresh_ffn_weights = stage_ffn_weights(model.blocks)
    wrapped = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                      gradient_as_bucket_view=True, find_unused_parameters=args.dynamic)
    decay, no_decay = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=args.lr, betas=(0.9, 0.95), fused=True)
    batch_tokens = args.batch_rows * context
    compatible = {"shape": asdict(shape), "dynamic": args.dynamic, "data": data.fingerprint,
                  "batch_rows": args.batch_rows, "world": world, "micro": args.micro, "seed": args.seed,
                  "deep_rate": args.deep_rate, "deep_only_steps": args.deep_only_steps,
                  "lr": args.lr, "warmup": warmup, "compile_head": args.compile_head}
    design = {"compatible": compatible, "steps": args.steps, "stable": stable, "batch_tokens": batch_tokens,
              "parameters": sum(p.numel() for p in model.parameters()), "pytorch": str(torch.__version__),
              "compile_blocks": args.compile_blocks,
              "compile_projections": args.compile_projections,
              "tuning_table": str(args.tuning_table) if args.tuning_table is not None else None,
              "device": torch.cuda.get_device_name(device),
              "attention": ("PyTorch flash SDPA with AOTriton split backward"
                            if args.aotriton_split_library is not None else "PyTorch flash SDPA"),
              "router_target": "positive detached CE gain in the local microbatch top fraction"}
    if args.wave64_swiglu:
        design["ffn_activation"] = "Wave64 SwiGLU"
    if args.wave64_padded_ffn:
        design["ffn_forward_weight_padding"] = 64
    if args.wave64_stage_ffn_weights:
        design["ffn_weight_staging"] = "once per update"
    if args.stream_vocab_head:
        design["vocabulary_ce"] = "streamed gradient accumulation"
    if args.packed_vocab_library is not None:
        design["packed_vocab_gradient_abi"] = 1
    if args.packed_vocab_forward_chunk is not None:
        design["packed_vocab_forward_chunk"] = args.packed_vocab_forward_chunk
    if router_group_rows is not None:
        compatible["router_group_rows"] = router_group_rows
        design["router_target"] = "top positive detached CE gain per row group, ties in token order"
    if args.aotriton_sequence_output:
        design["attention"] = "AOTriton sequence-major output and split backward"
    if args.gfx90a_attention:
        design["gfx90a_attention"] = args.gfx90a_attention
        wide_serial_kv = args.gfx90a_attention == "wave64-serial-kv" and args.micro in (56, 64)
        design["attention"] = ("gfx90a serial KV attention for 32, 48, 56 or 64 rows, AOTriton elsewhere"
                               if wide_serial_kv else "gfx90a attention override for 32 or 48 rows, AOTriton elsewhere")
    if args.wave64_query_rope:
        design["query_rope"] = "fused query rotation and layout in the gfx90a backward kernel for 32 or 48 rows"
    if args.wave64_wide_query:
        design["wave64_wide_query"] = True
    if args.wave64_split_query_mask:
        design["query_mask"] = "independent full and diagonal key tiles in the fused gfx90a Query backward"
    if args.wave64_shared_query_source is not None:
        design["shared_query_forward"] = str(args.wave64_shared_query_source.resolve())
    resume_path = args.out / "resume.pt"
    restore = resume_path if resume_path.exists() else args.resume_from
    completed = 0
    active_seconds = 0.0
    args.out.mkdir(parents=True, exist_ok=True)
    if restore is not None:
        checkpoint = torch.load(restore, map_location="cpu", mmap=True, weights_only=True)
        if checkpoint["design"]["compatible"] != compatible:
            raise ValueError("Checkpoint model, data stream or optimizer setup differs")
        # Older runs recorded no fields for these disabled execution options.
        recorded_design = {"compile_blocks": False, "compile_projections": False, "tuning_table": None,
                           **checkpoint["design"]}
        if restore == resume_path and recorded_design != design:
            raise ValueError("The active run schedule differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        completed = checkpoint["step"]
        active_seconds = checkpoint["active_seconds"]
        del checkpoint
    if rank == 0:
        write_json(args.out / "design.json", design)
        print(f"Starting after step {completed} with {design['parameters']:,} parameters", flush=True)

    stats = torch.zeros(3, device=device)
    pause = torch.zeros(1, device=device, dtype=torch.uint8) if args.pause_file is not None else None
    evaluate = not args.benchmark or args.benchmark_eval
    timed_steps, timed_seconds = 0, 0.0
    benchmark_start = None
    dist.barrier()
    for step in range(completed + 1, args.steps + 1):
        tick = time.monotonic()
        if args.benchmark and step == completed + args.bench_warmup + 1:
            benchmark_start = tick
        scale, fraction = schedule(step, warmup, stable, args.steps)
        short_weight = 0.25 - 0.15 * fraction if args.dynamic and step > args.deep_only_steps else 0.0
        for group in optimizer.param_groups:
            group["lr"] = args.lr * scale
        optimizer.zero_grad(set_to_none=True)
        if refresh_ffn_weights is not None:
            refresh_ffn_weights()
        stats.zero_()
        for offset in range(0, rows_per_rank, args.micro):
            count = min(args.micro, rows_per_rank - offset)
            first = (step - 1) * args.batch_rows + offset * world + rank * count
            batch = torch.from_numpy(data.rows(first, count).astype(np.int64)).to(device)
            micro_fraction = count / rows_per_rank
            head_options = {"head_gradient_scale": micro_fraction} if args.stream_vocab_head else {}
            sync = wrapped.no_sync() if offset + count < rows_per_rank else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, parts = wrapped(batch[:, :-1].contiguous(), batch[:, 1:].contiguous(),
                                          short_weight, args.deep_rate, **head_options)
                    loss = loss * micro_fraction
                loss.backward()
            stats += parts * micro_fraction
        scheduled_log = step == completed + 1 or step % args.log_every == 0 or step == args.steps
        stats_work = None
        if overlap_metrics and scheduled_log:
            stats_work = dist.all_reduce(stats, op=dist.ReduceOp.SUM, async_op=True)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - tick
        active_seconds += elapsed
        if step > completed + args.bench_warmup:
            timed_steps += 1
            timed_seconds += elapsed
        paused = False
        if pause is not None:
            if rank == 0:
                pause.fill_(int(args.pause_file.exists()))
            dist.broadcast(pause, src=0)
            paused = bool(pause.item())
        if scheduled_log or paused:
            if stats_work is None:
                dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            else:
                stats_work.wait()
            deep_ce, short_ce, router_bce = (stats / world).tolist()
            if not math.isfinite(deep_ce) or not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite loss or gradient at step {step}")
            if rank == 0:
                log_row(args.out / "curve.jsonl", {"step": step, "tokens": step * batch_tokens,
                        "seconds": elapsed, "active_seconds": active_seconds, "tps": batch_tokens / elapsed,
                        "deep_ce": deep_ce, "short_ce": short_ce, "router_bce": router_bce, "lr": args.lr * scale,
                        "short_weight": short_weight, "grad_norm": float(grad_norm)})
        if evaluate and not paused and (step % args.eval_every == 0 or step == args.steps):
            result = validate(model, data, rank, world, device, args.micro, args.deep_rate)
            if rank == 0:
                log_row(args.out / "dev.jsonl", {"step": step, "tokens": step * batch_tokens, **result})
        save = not args.benchmark and (step % args.save_every == 0 or step == args.steps
                                       or step == args.fork_step or paused)
        if save:
            if rank == 0:
                temporary = args.out / "resume.tmp"
                torch.save({"step": step, "design": design, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "active_seconds": active_seconds}, temporary)
                temporary.replace(resume_path)
                if step == args.fork_step:
                    fork = args.out / "fork.pt"
                    if not fork.exists():
                        os.link(resume_path, fork)
                write_json(args.out / "checkpoint.json", {"step": step, "paused": paused,
                           "tokens": step * batch_tokens, "active_seconds": active_seconds})
            dist.barrier()
        if paused:
            dist.destroy_process_group()
            return
    wall_seconds = time.monotonic() - benchmark_start if benchmark_start is not None else None
    memory = torch.tensor([torch.cuda.max_memory_reserved(device) / 2**30,
                           torch.cuda.max_memory_allocated(device) / 2**30], device=device)
    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    if rank == 0:
        report = {"step": args.steps, "tokens": args.steps * batch_tokens, "active_seconds": active_seconds,
                  "timed_steps": timed_steps, "timed_seconds": timed_seconds,
                  "steady_tps": timed_steps * batch_tokens / timed_seconds if timed_steps else None,
                  "max_reserved_gib": memory[0].item(), "max_allocated_gib": memory[1].item()}
        if wall_seconds is not None:
            report["steady_wall_tps"] = timed_steps * batch_tokens / wall_seconds
        write_json(args.out / "done.json", report)
        print(json.dumps(report), flush=True)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "data", "resume-from", "pause-file", "tuning-table", "aotriton-split-library"):
        parser.add_argument(f"--{name}", type=Path, required=name in ("out", "data"))
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--compile-head", action="store_true")
    parser.add_argument("--stream-vocab-head", action="store_true",
                        help="Compute and release each vocabulary loss and gradient chunk during training")
    parser.add_argument("--packed-vocab-library", type=Path,
                        help="Use the gfx90a vectorized streamed vocabulary loss and gradient")
    parser.add_argument("--packed-vocab-forward-chunk", type=int,
                        help="Batch the packed vocabulary projection and cross-entropy across more tokens")
    parser.add_argument("--compile-blocks", action="store_true")
    parser.add_argument("--compile-projections", action="store_true",
                        help="Include normalization and the Writer KV projection inside compiled regions")
    parser.add_argument("--wave64-swiglu", action="store_true",
                        help="Use the gfx90a SwiGLU kernel inside compiled projections")
    parser.add_argument("--wave64-padded-ffn", action="store_true",
                        help="Use padded gfx90a FFN forward weights with the matching TunableOp table")
    parser.add_argument("--wave64-stage-ffn-weights", action="store_true",
                        help="Cast and pad gfx90a FFN weights once per optimizer update")
    parser.add_argument("--wave64-query-rope", action="store_true",
                        help="Fuse Query RoPE backward for the 32- and 48-row gfx90a training microbatches")
    parser.add_argument("--wave64-wide-query", action="store_true",
                        help="Also apply the gfx90a fused query path to 56- and 64-row microbatches")
    parser.add_argument("--wave64-split-query-mask", action="store_true",
                        help="Use separate full and diagonal key tiles in the fused gfx90a Query backward")
    parser.add_argument("--wave64-shared-query-source", type=Path,
                        help="Use AOTriton 0.11.2b tritonsrc for grouped Query forward in gfx90a training")
    parser.add_argument("--aotriton-sequence-output", action="store_true",
                        help="Allocate attention output in token order before the output projection")
    parser.add_argument("--gfx90a-attention", choices=("wave64", "ck-wave64", "wave64-serial-kv"),
                        help="Select Wave64 backward, CK forward, or AOTriton-ordered KV accumulation")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-eval", action="store_true",
                        help="Run held-out validation during a benchmark without saving checkpoints")
    for name, default in (("layers", 26), ("steps", 20), ("micro", 4), ("batch-rows", 512), ("seed", 379),
                          ("head-chunk", 2048), ("log-every", 20), ("eval-every", 1000), ("save-every", 1000),
                          ("warm-steps", 0), ("stable-steps", 0), ("fork-step", 0), ("deep-only-steps", 200),
                          ("bench-warmup", 4)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--deep-rate", type=float, default=0.30)
    parser.add_argument("--router-group-rows", type=int,
                        help="Select top gains per contiguous row group, resolving ties in token order")
    parser.add_argument("--memory-gib", type=float, default=18.0)
    args = parser.parse_args()
    if args.dynamic and args.layers != 36:
        parser.error("The dynamic arm must use 36 layers")
    if not 0 < args.deep_rate <= 1:
        parser.error("The target deep rate must be in (0, 1]")
    if args.router_group_rows is not None and (not args.dynamic or args.router_group_rows < 1
                                               or args.micro % args.router_group_rows):
        parser.error("--router-group-rows requires dynamic training and a positive divisor of --micro")
    if args.tuning_table is not None and (not torch.version.hip or not args.tuning_table.is_file()):
        parser.error("--tuning-table requires ROCm and an existing table")
    if args.packed_vocab_library is not None and (
        not torch.version.hip or not args.packed_vocab_library.is_file() or not args.stream_vocab_head
        or not args.compile_head or args.head_chunk not in (8192, 16384)
    ):
        parser.error("--packed-vocab-library requires ROCm, an existing library, --stream-vocab-head, "
                     "--compile-head and --head-chunk 8192 or 16384")
    if args.packed_vocab_forward_chunk is not None and (
        args.packed_vocab_library is None or args.packed_vocab_forward_chunk < args.head_chunk
        or args.packed_vocab_forward_chunk % args.head_chunk
    ):
        parser.error("--packed-vocab-forward-chunk requires the packed library and a multiple of --head-chunk")
    if args.aotriton_split_library is not None and (not torch.version.hip or not args.aotriton_split_library.is_file()):
        parser.error("--aotriton-split-library requires ROCm and an existing library")
    if args.aotriton_sequence_output and args.aotriton_split_library is None:
        parser.error("--aotriton-sequence-output requires --aotriton-split-library")
    if args.gfx90a_attention and not args.aotriton_sequence_output:
        parser.error("--gfx90a-attention requires --aotriton-sequence-output")
    if args.wave64_swiglu and (not torch.version.hip or not args.compile_projections):
        parser.error("--wave64-swiglu requires ROCm and --compile-projections")
    if args.wave64_padded_ffn:
        if not args.compile_projections or args.tuning_table is None:
            parser.error("--wave64-padded-ffn requires --compile-projections and --tuning-table")
        from native_reader_wave64_ffn import check_tuning_table

        check_tuning_table(args.tuning_table)
    if args.wave64_stage_ffn_weights and not args.wave64_padded_ffn:
        parser.error("--wave64-stage-ffn-weights requires --wave64-padded-ffn")
    if args.wave64_query_rope and (not args.compile_projections or args.gfx90a_attention != "wave64-serial-kv"):
        parser.error("--wave64-query-rope requires --compile-projections and --gfx90a-attention wave64-serial-kv")
    if args.wave64_split_query_mask and not args.wave64_query_rope:
        parser.error("--wave64-split-query-mask requires --wave64-query-rope")
    if args.wave64_wide_query and not args.wave64_query_rope:
        parser.error("--wave64-wide-query requires --wave64-query-rope")
    if args.wave64_shared_query_source is not None and (
        not args.wave64_query_rope or not (args.wave64_shared_query_source / "fwd_kernel_inner.py").is_file()
    ):
        parser.error("--wave64-shared-query-source requires --wave64-query-rope and a valid AOTriton tritonsrc directory")
    with ExitStack() as stack:
        stack.enter_context(sdpa_kernel(SDPBackend.FLASH_ATTENTION))
        if args.aotriton_split_library is not None:
            from native_reader_aotriton import split_attention_scope

            stack.enter_context(split_attention_scope(
                args.aotriton_split_library, sequence_output=args.aotriton_sequence_output,
                gfx90a_attention=args.gfx90a_attention,
            ))
            if args.wave64_query_rope:
                from native_reader_aotriton import load_library, setup_forward
                from native_reader_rope_attention import query_rope_scope

                library = load_library(args.aotriton_split_library)
                setup_forward(library)
                query_options = {}
                if args.wave64_shared_query_source is not None:
                    from native_reader_shared_gqa import shared_forward_from_source

                    query_options["forward"] = shared_forward_from_source(
                        args.wave64_shared_query_source, wide_query=args.wave64_wide_query,
                    )
                stack.enter_context(query_rope_scope(library, use_during_evaluation=False,
                                                     split_query_mask=args.wave64_split_query_mask,
                                                     wide_query=args.wave64_wide_query, **query_options))
        run(args)


if __name__ == "__main__":
    main()

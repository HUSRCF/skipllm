"""Measure single-device BF16 training on Native ReaderLM or TorchTitan Llama."""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from native_reader_gpu_availability import TIMING_GPU_BUSY, TimingGPUOccupied, check_timing_gpu
from native_reader_model import packed_swiglu
from native_reader_web_train import WebReader, shape_for, token_ce, write_json


def tensor_fingerprint(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        if tensor is None:
            digest.update(b"unused")
        else:
            raw = tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
            digest.update(memoryview(raw))
    return digest.hexdigest()


class PackedFeedForward(torch.nn.Module):
    """Pack a TorchTitan Llama layer's existing gate and up weights into one GEMM."""

    def __init__(self, source, activation=packed_swiglu):
        super().__init__()
        self.gate_up = torch.nn.Parameter(torch.cat((source.w1.weight.detach(), source.w3.weight.detach())))
        self.down = source.w2
        self.activation = activation

    def forward(self, x):
        return self.down(self.activation(F.linear(x, self.gate_up)))


def pad_vocab_head(embedding, vocab, multiple, compile_head):
    """Align the physical projection while keeping CE over the original vocabulary."""
    physical = ((vocab + multiple - 1) // multiple) * multiple
    weight = F.pad(embedding.weight.detach(), (0, 0, 0, physical - vocab))
    embedding.weight = torch.nn.Parameter(weight)
    embedding.num_embeddings = physical

    def loss(hidden, weight, labels):
        logits = F.linear(hidden, weight)[:, :vocab].float()
        return F.cross_entropy(logits, labels, reduction="none")

    return compile_region(loss) if compile_head else loss


def real_rope(xq, xk, freqs_cis, positions=None):
    frequencies = freqs_cis[None, :xq.size(1)] if positions is None else freqs_cis[positions]
    cos, sin = (part.unsqueeze(2) for part in frequencies.unbind(dim=-1))

    def rotate(x):
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(dim=-1)
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(x.dtype)

    return rotate(xq), rotate(xk)


class TitanLoss(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        from torchtitan.models.llama3 import Transformer, TransformerModelArgs

        spec = TransformerModelArgs(dim=768, n_layers=args.layers, n_heads=12, n_kv_heads=3,
                                    vocab_size=args.vocab, max_seq_len=args.context, multiple_of=256)
        self.core = Transformer(spec)
        self.core.output = None
        with torch.no_grad():
            self.core.init_weights()
            self.core.tok_embeddings.weight.normal_(std=0.02)
        if args.real_rope:
            self.core.freqs_cis = torch.view_as_real(self.core.freqs_cis).contiguous()
        self.chunk = args.head_chunk
        self.ce = compile_region(token_ce) if args.compile_head else token_ce
        if args.pad_vocab_multiple:
            self.ce = pad_vocab_head(self.core.tok_embeddings, args.vocab, args.pad_vocab_multiple, args.compile_head)
        activation = packed_swiglu
        if args.wave64_swiglu:
            from native_reader_wave64_swiglu import activate

            activation = activate
        for layer in self.core.layers.values():
            layer.attention.inner_attention.sdpa_backends = [SDPBackend.FLASH_ATTENTION]
            if args.pack_ffn:
                layer.feed_forward = PackedFeedForward(layer.feed_forward, activation)
            if args.compile_blocks:
                layer.compile(fullgraph=False, dynamic=False, options={"triton.cudagraphs": False})

    def forward(self, ids, labels):
        hidden = self.core(ids).flatten(0, 1)
        weight = self.core.tok_embeddings.weight
        chunks = zip(hidden.split(self.chunk), labels.flatten().split(self.chunk), strict=True)
        parts = (self.ce(x, weight, y).sum() for x, y in chunks)
        return torch.stack(tuple(parts)).sum() / labels.numel()


def compile_region(fn):
    return torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})


def make_loss(args):
    if args.model == "titan":
        model = TitanLoss(args).cuda()
        return model, model
    model = WebReader(shape_for(args.layers, args.vocab, args.context), args.dual, args.head_chunk,
                      args.compile_head, compile_blocks=args.compile_blocks,
                      compile_projections=args.compile_projections)
    model.init_weights()
    if args.pad_vocab_multiple:
        model.ce = pad_vocab_head(model.embed, args.vocab, args.pad_vocab_multiple, args.compile_head)
    model.cuda()

    def loss(ids, labels):
        return model(ids, labels, 0.25 if args.dual else 0.0, 0.30)[0]

    return model, loss


def configure_tunable(args):
    if args.tuning is None:
        return
    from torch.cuda import tunable

    tunable.set_filename(str(args.tuning))
    tunable.enable(True)
    tunable.tuning_enable(not args.tuning.is_file())
    tunable.set_max_tuning_duration(3)
    tunable.set_max_tuning_iterations(12)
    tunable.set_rotating_buffer_size(-1)
    if args.tuning.is_file() and not tunable.read_file():
        raise ValueError(f"Invalid tuning table {args.tuning}")


def ck_attention():
    from flash_attn import flash_attn_func

    def sdpa(q, k, v, attn_mask=None, dropout_p=0., is_causal=False, *, scale=None, enable_gqa=False):
        if attn_mask is not None or (q.size(1) != k.size(1) and not enable_gqa):
            raise ValueError("The CK benchmark expects causal SDPA with an implicit mask")
        out = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                             dropout_p=dropout_p, softmax_scale=scale, causal=is_causal)
        return out.transpose(1, 2)

    return patch.object(F, "scaled_dot_product_attention", sdpa)


def benchmark(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(0)
    if torch.cuda.device_count() != 1:
        raise ValueError("Select a single GPU before running the benchmark")
    if args.blas is not None:
        torch.backends.cuda.preferred_blas_library(args.blas)
    if args.rocm_flash is not None and args.rocm_flash != "ck-extension":
        torch.backends.cuda.preferred_rocm_fa_library(args.rocm_flash)
    configure_tunable(args)
    torch._dynamo.config.recompile_limit = max(64, torch._dynamo.config.recompile_limit)

    model, loss_fn = make_loss(args)
    params = list(model.parameters())
    decay = [p for p in params if p.ndim > 1]
    no_decay = [p for p in params if p.ndim == 1]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                                   {"params": no_decay, "weight_decay": 0.0}],
                                  lr=6e-4, betas=(0.9, 0.95), fused=True, capturable=args.graph)
    generator = torch.Generator().manual_seed(args.seed)
    packed = torch.randint(args.vocab, (args.accumulate, args.micro, args.context + 1), generator=generator)
    microbatches = [(row[:, :-1].contiguous().cuda(), row[:, 1:].contiguous().cuda()) for row in packed]

    def step(sample_gradients=False):
        optimizer.zero_grad(set_to_none=not args.graph)
        losses = []
        for ids, labels in microbatches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = loss_fn(ids, labels) / args.accumulate
            loss.backward()
            losses.append(loss.detach())
        sample = None
        if sample_gradients:
            sample = torch.cat([p.grad.flatten()[::32749] for p in params]).cpu().tolist()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        return torch.stack(losses).sum(), grad_norm, sample

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        loss, norm, gradient_sample = step(sample_gradients=True)
        first = float(loss), float(norm)
        if not all(math.isfinite(v) and v > 0 for v in first):
            raise FloatingPointError(f"Invalid first update {first}")
        print(f"first update loss={first[0]:.6f}, grad_norm={first[1]:.6f}", flush=True)
        for _ in range(args.warm - 1):
            loss, norm, _ = step()
        torch.cuda.synchronize()
        graph = None
        if args.graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                loss, norm, _ = step()
            graph.replay()
            torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(args.steps)]
        check_timing_gpu()
        started = time.perf_counter()
        for start, end in zip(starts, ends, strict=True):
            start.record()
            if graph is None:
                loss, norm, _ = step()
            else:
                graph.replay()
            end.record()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        check_timing_gpu()
        times = [a.elapsed_time(b) for a, b in zip(starts, ends, strict=True)]
        final = float(loss), float(norm)
        if not all(math.isfinite(v) and v > 0 for v in final):
            raise FloatingPointError(f"Invalid final update {final}")
        trace = None
        if args.profile:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                step()
                torch.cuda.synchronize()
            operators = sorted(prof.key_averages(), key=lambda op: op.self_device_time_total, reverse=True)
            trace = [{"operator": op.key, "count": op.count, "self_gpu_ms": op.self_device_time_total / 1000}
                     for op in operators[:30] if op.self_device_time_total > 0]

    props = torch.cuda.get_device_properties(0)
    tokens = args.micro * args.context * args.accumulate
    results = dict(device=props.name, architecture=getattr(props, "gcnArchName", None),
                   torch=str(torch.__version__), hip=torch.version.hip, cuda=torch.version.cuda,
                   visible=os.environ.get("ROCR_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"),
                   model=args.model, layers=args.layers, parameters=sum(p.numel() for p in params), dual=args.dual,
                   vocab=args.vocab, context=args.context, batch=args.micro, accumulate=args.accumulate,
                   pad_vocab_multiple=args.pad_vocab_multiple,
                   steps=args.steps, seed=args.seed, blas=str(torch.backends.cuda.preferred_blas_library()),
                   rocm_flash=str(torch.backends.cuda.preferred_rocm_fa_library()) if torch.version.hip else None,
                   attention_kernel=args.rocm_flash or "pytorch-flash-sdpa",
                   tuning=str(args.tuning) if args.tuning else None, compile_blocks=args.compile_blocks,
                   compile_projections=args.compile_projections,
                   pack_ffn=args.pack_ffn, real_rope=args.real_rope, wave64_swiglu=args.wave64_swiglu,
                   compile_head=args.compile_head, graph=args.graph, wall_seconds=elapsed, samples_ms=times,
                   median_ms=statistics.median(times), tokens_per_second=args.steps * tokens / elapsed,
                   memory_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   first_loss=first[0], first_grad_norm=first[1], final_loss=final[0], final_grad_norm=final[1],
                   first_gradient_sample=gradient_sample, profile=trace)
    write_json(args.out, results)
    large = {"samples_ms", "profile", "first_gradient_sample"}
    print(json.dumps({key: value for key, value in results.items() if key not in large}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("native", "titan"), default="native")
    for name, default in (("layers", 26), ("context", 1024), ("vocab", 50257), ("micro", 4), ("accumulate", 1),
                          ("head-chunk", 2048), ("pad-vocab-multiple", 0), ("warm", 4), ("steps", 20), ("seed", 379)):
        parser.add_argument(f"--{name}", type=int, default=default)
    for option in ("dual", "compile-head", "compile-blocks", "compile-projections",
                   "pack-ffn", "real-rope", "graph", "profile", "wave64-swiglu"):
        parser.add_argument(f"--{option}", action="store_true")
    parser.add_argument("--blas", choices=("cublas", "cublaslt"))
    parser.add_argument("--rocm-flash", choices=("aotriton", "ck", "ck-extension"))
    parser.add_argument("--tuning", type=Path)
    args = parser.parse_args()
    if args.dual and (args.model != "native" or args.layers <= 21):
        parser.error("A short path requires a Native Reader with middle layers")
    if args.pack_ffn and args.model != "titan":
        parser.error("Native Reader already packs the gate and up projections")
    if args.real_rope and args.model != "titan":
        parser.error("Native Reader already uses a real-valued rotary transform")
    if args.compile_projections and args.model != "native":
        parser.error("Expanded projection regions require Native Reader")
    if args.wave64_swiglu and (not torch.version.hip or args.model != "titan"
                              or not args.pack_ffn or not args.compile_blocks
                              or not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx90a")):
        parser.error("The TorchTitan Wave64 benchmark requires gfx90a, --pack-ffn and --compile-blocks")
    if args.warm < 1 or args.steps < 1 or args.micro < 1 or args.accumulate < 1:
        parser.error("Warmup, steps and batch sizes must be positive")
    if args.pad_vocab_multiple < 0:
        parser.error("Vocabulary alignment must be nonnegative")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as scope:
        scope.enter_context(sdpa_kernel(SDPBackend.FLASH_ATTENTION))
        if args.rocm_flash == "ck-extension":
            scope.enter_context(ck_attention())
        if args.real_rope:
            from torchtitan.models.llama3.model import model as titan_model

            scope.enter_context(patch.object(titan_model, "apply_rotary_emb", real_rope))
        benchmark(args)


if __name__ == "__main__":
    try:
        main()
    except TimingGPUOccupied as error:
        print(error, flush=True)
        raise SystemExit(TIMING_GPU_BUSY) from error

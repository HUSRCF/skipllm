"""Measure a causal GQA backward that packs the four query heads sharing each KV head."""

import argparse
import json
import math
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention_layout_probe import sequence_major
from gemm_probe import time_operator
import native_reader_aotriton as aot
from native_reader_aotriton import direct_forward, load_library, setup_forward, split_backward
from native_reader_wave64_attention import make_delta, packed_backward, packed_dkv, tile_offsets, tiled_dq
from native_reader_web_train import WebReader


def compare(reference, selected):
    return [float((a.float()-b.float()).norm()/a.float().norm()) for a,b in zip(reference, selected, strict=True)]


def faster_split(library, q, k, v, out, upstream, lse, scale, *, pipeline=False, joined_tail=False,
                 side_stream=None, wide_micro=False):
    batch = q.size(0)
    batches = (32, 48) if pipeline else (48,)
    if joined_tail:
        batches += (64, 96)
    if wide_micro:
        batches += (8, 56)
    if (batch not in batches or q.shape != (batch, 12, 1024, 64)
            or k.shape != (batch, 3, 1024, 64) or scale != .125):
        return split_backward(library, q, k, v, out, upstream, lse, scale)
    return packed_backward(q, k, v, out, upstream, lse, pipeline=pipeline, side_stream=side_stream)


def join_tail_forward(original, model, ids, dual):
    shape = model.s
    tail_start = shape.layers - shape.keep_tail
    if not dual or tail_start <= shape.split:
        return original(model, ids, dual)
    cos, sin = model.cos[:ids.size(1)], model.sin[:ids.size(1)]
    writer = model.embed(ids)
    if torch.is_autocast_enabled("cuda"):
        writer = writer.to(torch.get_autocast_dtype("cuda"))
    forward = model.writer_block if model.compiled_writer is None else model.compiled_writer
    for i in range(shape.split):
        writer = forward(model.blocks[i], writer, cos, sin)
    norm = model.blocks[shape.split].attn_norm(writer)
    bank = model.memory(model.bank_proj, norm, cos, sin, None, shape.split, 0)
    middle = model.apply_reader(writer, bank, cos, sin, shape.split, tail_start, norm)
    both = model.apply_reader(torch.cat((middle, writer), dim=0),
                              tuple(torch.cat((value, value), dim=0) for value in bank),
                              cos, sin, tail_start, shape.layers)
    deep, short = both.chunk(2, dim=0)
    return deep, short, writer


def probe(batch, library, pack_dq, fuse_query, wave64_search=False, pipeline_search=False, pair_group=1):
    length, width = 1024, 64
    q = torch.randn(batch, 12, length, width, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, 3, length, width, device="cuda", dtype=torch.bfloat16)
    projection = torch.randn(batch, length, 2, 3, width, device="cuda", dtype=torch.bfloat16)
    v = projection[:, :, 1].transpose(1, 2)
    upstream = sequence_major(torch.randn_like(q))
    out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
    natural = torch.logsumexp(q[0, 0, -1].float() @ k[0, 0].float().T * .125, dim=0)
    factors = (1.0, math.log2(math.e))
    lse_scale = min(factors, key=lambda factor: abs(float(lse[0, -1]) * factor - float(natural) * math.log2(math.e)))
    if abs(float(lse[0, -1]) * lse_scale - float(natural) * math.log2(math.e)) > .02:
        raise ValueError("AOTriton LSE uses an unexpected scale")
    inputs = tuple(t.float().requires_grad_() for t in (q, k, v))
    with sdpa_kernel(SDPBackend.MATH):
        y = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
    fp32 = torch.autograd.grad(y, inputs, upstream.float())

    def baseline():
        return split_backward(library, q, k, v, out, upstream, lse, .125)

    delta = torch.empty_like(lse)

    def preprocess(buf):
        make_delta[(length // 32, batch * 12)](
            out, upstream, buf, length, width, out.stride(), upstream.stride(), 32, num_warps=4,
        )

    preprocess(delta)
    common = q, k, v, upstream, lse
    strides = q.stride(), k.stride(), v.stride(), upstream.stride()
    dq, dk, dv = map(torch.empty_like, (q, k, v))
    configs = ((32, 32, 4, 16), (32, 64, 4, 16), (64, 32, 4, 16), (64, 64, 4, 16),
               (64, 64, 4, 32), (64, 64, 8, 16), (128, 32, 4, 32), (128, 64, 8, 32))
    if wave64_search:
        configs = tuple((qm, kn, waves, mfma, kpack, active, diagonal)
                        for qm, kn in ((64, 16), (64, 32), (64, 64), (128, 32), (128, 64))
                        for waves, mfma, kpack, active, diagonal in
                        ((2, 16, 1, 2, True), (2, 32, 1, 2, True), (2, 16, 2, 2, True),
                         (4, 16, 1, 1, True), (4, 32, 1, 1, True), (4, 16, 1, 1, False)))
    if pipeline_search:
        geometry = ((64, 32, 2, 32, 1, 2), (128, 32, 2, 16, 2, 2),
                    (64, 32, 2, 16, 2, 1), (64, 32, 2, 32, 1, 3),
                    (128, 32, 2, 16, 2, 3), (128, 32, 2, 32, 1, 2),
                    (128, 64, 4, 16, 2, 2), (256, 32, 4, 16, 2, 2),
                    (256, 64, 4, 32, 1, 2), (64, 64, 2, 32, 1, 2))
        configs = tuple((*shape, True, stages) for shape in geometry for stages in (1, 2, 3))

    def launch_options(cfg):
        qm, kn, waves, mfma, *extra = cfg
        options = dict(num_warps=waves, num_stages=2, matrix_instr_nonkdim=mfma)
        diagonal = False
        if extra:
            packed, active, diagonal, *pipeline = extra
            options.update(kpack=packed, waves_per_eu=active)
            if pipeline:
                options["num_stages"] = pipeline[0]
        return qm, kn, diagonal, options

    def launch_dq(cfg, buf, result):
        qm, kn, diagonal, options = launch_options(cfg)
        grid = (length // (qm // 4), batch * 3) if pack_dq else (length // qm, batch * 12)
        tiled_dq[grid](
            *common, buf, result, length, width, lse_scale, *strides, result.stride(), qm, kn, pack_dq,
            diagonal, pair_group=pair_group, reverse_tiles=pair_group > 1, **options,
        )

    def launch_dkv(cfg, buf, key, val, query_accumulator=None):
        qm, kn, diagonal, options = launch_options(cfg)
        packed_dkv[(length // kn, batch * 3)](
            *common, buf, key, val, query_accumulator, length, width, lse_scale, *strides,
            key.stride(), val.stride(), qm, kn, query_accumulator is not None, diagonal,
            pair_group=pair_group, **options,
        )

    q_times, kv_times, unavailable = [], [], []
    for cfg in configs:
        for name, timings, launch in (
                ("dq", q_times, lambda: launch_dq(cfg, delta, dq)),
                ("dkv", kv_times, lambda: launch_dkv(cfg, delta, dk, dv))):
            if name == "dkv" and cfg[1] % (cfg[0] // 4):
                continue
            try:
                timings.append(dict(config=cfg, us=time_operator(launch)))
            except triton.OutOfResources as error:
                unavailable.append(dict(kernel=name, config=cfg, resource=str(error)))
    q_best = min(q_times, key=lambda r: r["us"])
    kv_best = min(kv_times, key=lambda r: r["us"])

    def candidate():
        scratch = torch.empty_like(lse)
        q_grad, k_grad, v_grad = map(torch.empty_like, (q, k, v))
        preprocess(scratch)
        launch_dq(q_best["config"], scratch, q_grad)
        launch_dkv(kv_best["config"], scratch, k_grad, v_grad)
        return q_grad, k_grad, v_grad

    chosen = candidate()
    errors = compare(fp32, chosen)
    if not max(errors) < .012:
        raise ValueError(f"Packed attention differs from the FP32 reference: {errors}")
    results = dict(batch=batch, lse_scale=lse_scale, pack_dq=pack_dq, pair_group=pair_group,
                   q_best=q_best, kv_best=kv_best,
                   q_times=q_times, kv_times=kv_times, unavailable=unavailable, packed_us=time_operator(candidate),
                   aotriton_us=time_operator(baseline), fp32_relative_l2=errors,
                   aotriton_fp32_relative_l2=compare(fp32, baseline()))
    if fuse_query:
        def fused(config):
            scratch = torch.empty_like(lse)
            q_acc = torch.zeros_like(q, dtype=torch.float32)
            k_grad, v_grad = map(torch.empty_like, (k, v))
            preprocess(scratch)
            launch_dkv(config, scratch, k_grad, v_grad, q_acc)
            return q_acc.to(q.dtype), k_grad, v_grad

        tap = ((64, 64, 4, 16), (128, 64, 4, 32), (128, 128, 4, 32),
               (64, 128, 4, 16), (128, 128, 8, 32), (128, 256, 8, 32))
        fused_times, unavailable = [], []
        for cfg in tap:
            try:
                fused_times.append(dict(config=cfg, us=time_operator(lambda: fused(cfg))))
            except triton.OutOfResources:
                unavailable.append(cfg)
        best = min(fused_times, key=lambda r: r["us"])
        error = compare(fp32, fused(best["config"]))
        if not max(error) < .012:
            raise ValueError(f"Fused packed attention differs from the FP32 reference: {error}")
        results.update(fused_best=best, fused_times=fused_times, fused_unavailable=unavailable,
                       fused_fp32_relative_l2=error)
    return results


def main():
    modes = ("--train-packed", "--train-packed-ck", "--train-pipeline", "--train-pipeline-ck",
             "--train-pipeline-ddp")
    if len(sys.argv) > 1 and sys.argv[1] in modes:
        mode = sys.argv.pop(1)
        if mode == "--train-pipeline-ddp":
            from ddp_probe import main as train
        else:
            from streamed_vocab_probe import main as train
        pipeline = mode.startswith("--train-pipeline")
        joined_tail = "--probe-join-tail" in sys.argv
        wide_micro = "--probe-wide-micro" in sys.argv
        if joined_tail:
            if not pipeline:
                raise ValueError("Join-tail is limited to the pipeline probe")
            sys.argv.remove("--probe-join-tail")
        if wide_micro:
            if not pipeline:
                raise ValueError("Wide-micro is limited to the pipeline probe")
            sys.argv.remove("--probe-wide-micro")
        if "--aotriton-sequence-output" not in sys.argv:
            raise ValueError("The packed backward uses LSE from the AOTriton sequence-major forward")
        with ExitStack() as patches:
            patches.enter_context(patch.object(
                aot, "split_backward",
                partial(faster_split, pipeline=pipeline, joined_tail=joined_tail, wide_micro=wide_micro)
            ))
            if joined_tail:
                patches.enter_context(torch._dynamo.config.patch(recompile_limit=16))
                original_paths = WebReader.hidden_paths

                def joined_paths(model, ids, dual):
                    return join_tail_forward(original_paths, model, ids, dual)

                patches.enter_context(patch.object(WebReader, "hidden_paths", joined_paths))
            if mode.endswith("-ck"):
                from hybrid_flash_probe import ck_forward

                patches.enter_context(patch.object(aot, "direct_forward", ck_forward))
            train()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack-dq", action="store_true")
    parser.add_argument("--fuse-query", action="store_true")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--wave64-search", action="store_true")
    search.add_argument("--pipeline-search", action="store_true")
    parser.add_argument("--batch", type=int, nargs="+", default=(8, 32))
    parser.add_argument("--pair-group", type=int, default=1)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    if (args.pair_group < 1 or min(args.batch) < 1 or
            (args.pair_group > 1 and (not args.pack_dq or any(b * 3 % args.pair_group for b in args.batch)))):
        parser.error("Pair grouping requires packed queries and a divisor of the KV pairs")
    torch.set_num_threads(1)
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    rows = []
    for batch in args.batch:
        row = probe(batch, library, args.pack_dq, args.fuse_query, args.wave64_search, args.pipeline_search,
                    args.pair_group)
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

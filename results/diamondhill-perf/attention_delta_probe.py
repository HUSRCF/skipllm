"""Replay softmax delta, dQ and dK/dV with one fused dependency."""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_gpu_availability import check_timing_gpu
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv, split_query


LENGTH = 1024
WIDTH = 64
HEAD_MAJOR = (12 * LENGTH * WIDTH, LENGTH * WIDTH, WIDTH, 1)
SEQUENCE_MAJOR = (LENGTH * 12 * WIDTH, WIDTH, 12 * WIDTH, 1)
KEY_MAJOR = (3 * LENGTH * WIDTH, LENGTH * WIDTH, WIDTH, 1)
VALUE_INTERLEAVED = (LENGTH * 2 * 3 * WIDTH, WIDTH, 2 * 3 * WIDTH, 1)


def query_options(hip):
    options = dict(num_warps=4, num_stages=1)
    if hip:
        options.update(matrix_instr_nonkdim=32, kpack=1, waves_per_eu=3)
    return options


def compile_gfx90a(entry, constants, fp32, options, *, source_type=ASTSource, include_mfma_layouts=False):
    signature = {name: "constexpr" if name in constants else "*fp32" if name in fp32 else "*bf16"
                 for name in entry.arg_names}
    attrs = {(index,): [["tt.divisibility", 16]] for index, name in enumerate(entry.arg_names)
             if name not in constants}
    source = source_type(entry, signature=signature, constexprs=constants, attrs=attrs)
    kernel = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=options)
    asm = kernel.asm["amdgcn"]

    def field(name):
        match = re.search(rf"\.{name}:\s+(\d+)", asm)
        return int(match.group(1)) if match else None

    compiled = dict(vgprs=field("vgpr_count"), sgprs=field("sgpr_count"), spills=field("vgpr_spill_count"),
                    lds_bytes=int(kernel.metadata.shared), mfma=len(re.findall(r"\bv_mfma_", asm)))
    ir = kernel.asm["ttgir"]
    reduction = re.search(r'"tt.reduce"\(.*?\}\) : \(tensor<\d+x64xf32, (#\w+)>\)', ir, flags=re.S)
    if reduction:
        compiled["reduction_layout"] = re.search(rf"^{reduction[1]} = (.*)$", ir, flags=re.M)[1]
    if include_mfma_layouts:
        compiled["mfma_layouts"] = sorted(set(re.findall(r"^#\w+ = (#ttg.amd_mfma<.*>)$", ir, flags=re.M)))
        compiled["lds_reads"] = len(re.findall(r"^\s+ds_read_\w+", asm, flags=re.M))
        compiled["lds_writes"] = len(re.findall(r"^\s+ds_write_\w+", asm, flags=re.M))
        compiled["barriers"] = len(re.findall(r"^\s+s_barrier\b", asm, flags=re.M))
    return compiled


def offline():
    cases = []
    for grad_stride in (SEQUENCE_MAJOR, HEAD_MAJOR):
        named = dict(qs=HEAD_MAJOR, ks=KEY_MAJOR, vs=VALUE_INTERLEAVED, us=grad_stride, dqs=SEQUENCE_MAJOR,
                     qm=128, kn=32, order=16, stages=1)
        baseline = compile_gfx90a(split_query, {**named, "out": None, "os": None},
                                  {"lse", "delta"}, query_options(True))
        fused = compile_gfx90a(split_query, {**named, "os": SEQUENCE_MAJOR},
                               {"lse", "delta"}, query_options(True))
        delta = compile_gfx90a(make_delta, dict(length=LENGTH, width=WIDTH, out_s=SEQUENCE_MAJOR,
                                              up_s=grad_stride, rows=32), {"delta"}, {"num_warps": 4})
        cases.append(dict(upstream_stride=grad_stride, split_query=baseline, fused_query=fused, make_delta=delta,
                          same_reduction_layout=fused.get("reduction_layout") == delta["reduction_layout"]))
    return cases


def exact(a, b, dtype):
    return torch.equal(a.view(dtype), b.view(dtype))


def compare(a, b, dtype):
    if exact(a, b, dtype):
        return dict(bitwise_equal=True, mismatches=0, max_abs=0.0, relative_l2=0.0)
    diff = a.float() - b.float()
    return dict(bitwise_equal=False, mismatches=int(torch.count_nonzero(a.view(dtype) != b.view(dtype))),
                max_abs=float(diff.abs().max()), relative_l2=float(diff.norm() / b.float().norm()))


def tensors(batch, library):
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((batch, 12, LENGTH, WIDTH), **kwargs) * .5
    k = torch.randn((batch, 3, LENGTH, WIDTH), **kwargs) * .5
    v = torch.randn((batch, LENGTH, 2, 3, WIDTH), **kwargs)[:, :, 1].transpose(1, 2)
    if library is not None:
        out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
    else:
        out, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1), 0.0, True)
        out = out.transpose(1, 2).contiguous().transpose(1, 2)
        lse = lse.reshape(batch * 12, LENGTH).contiguous()
    phase = torch.arange(LENGTH, device=q.device, dtype=torch.float32)[:, None]
    phase = phase * 10000 ** (-torch.arange(WIDTH // 2, device=q.device, dtype=torch.float32) / (WIDTH // 2))
    return q, k, v, out, lse, phase.cos().bfloat16(), phase.sin().bfloat16()


def replay(q, k, v, out, lse, cos, sin, grad, reverse=False, timings=False, stress=False):
    batch = q.size(0)
    dtype = dict(device=q.device, dtype=q.dtype)
    dq = torch.empty((batch, LENGTH, 12, WIDTH), **dtype).transpose(1, 2)
    delta = torch.empty_like(lse)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    strides = q.stride(), k.stride(), v.stride(), grad.stride()
    hip = bool(torch.version.hip)
    group, single_loop = SERIAL_KV_SCHEDULE.get(batch, (8, True))
    query_group = min(16, group)
    query_kwargs = query_options(hip)
    kv_kwargs = dict(num_warps=2, num_stages=1)
    if hip:
        kv_kwargs.update(matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2)

    def prepare():
        make_delta[(LENGTH // 32, batch * 12)](out, grad, delta, LENGTH, WIDTH, out.stride(),
                                              grad.stride(), 32, num_warps=4)

    def query(fuse):
        split_query[(LENGTH // 32, batch * 3)](
            q, k, v, grad, lse, delta, dq, cos, sin, *strides, dq.stride(), 128, 32, query_group, 1,
            **query_kwargs, out=out if fuse else None, os=out.stride() if fuse else None,
        )

    def operation(fuse):
        if not fuse:
            prepare()
        query(fuse)
        serial_heads_dkv[(LENGTH // 32, batch * 3)](
            q, k, v, grad, lse, delta, dk, dv, *strides, dk.stride(), dv.stride(),
            group, single_loop, **kv_kwargs,
        )

    def check():
        operation(False)
        reference = tuple(t.clone() for t in (delta, dq, dk, dv))
        # A sentinel verifies the fused kernel writes every head and position.
        delta.fill_(float("nan"))
        operation(True)
        if not bool(torch.isfinite(delta).all()):
            raise RuntimeError("The fused dQ launch did not produce every delta value")
        return {name: compare(t, original, storage) for name, t, original, storage in
                zip(("delta", "dq", "dk", "dv"), (delta, dq, dk, dv), reference,
                    (torch.int32, torch.int16, torch.int16, torch.int16), strict=True)}

    entry = {"comparison": check()}
    if timings:
        arms = (False, True) if not reverse else (True, False)
        entry["timing_us"] = [
            dict(fused=arm, preprocess_plus_query=time_operator(lambda: query(True)) if arm else
                 time_operator(lambda: (prepare(), query(False))), backward=time_operator(lambda: operation(arm)))
            for arm in (*arms, *arms[::-1])
        ]
        entry["delta_only_us"] = time_operator(prepare)
    if stress:
        grad[..., ::16] = -0.0
        grad[..., 1::16] = 0.0
        grad[..., 2::16] *= 32
        grad[..., 3::16] *= 0.03125
        entry["signed_zero_and_scale_comparison"] = check()
    return entry


def measure(batch, library, reverse, timings):
    inputs = tensors(batch, library)
    q = inputs[0]
    dtype = dict(device=q.device, dtype=q.dtype)
    results = []
    for layout in ("sequence", "head"):
        grad = torch.randn((batch, LENGTH, 12, WIDTH), **dtype).transpose(1, 2)
        if layout == "head":
            grad = grad.contiguous()
        results.append(dict(batch=batch, layout=layout, **replay(*inputs, grad, reverse, timings, stress=True)))
    return results


def real_fineweb(data_path):
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from native_reader_web_train import PackedRows, WebReader, shape_for

    data = PackedRows(data_path)
    if (data.vocab, data.meta["context"]) != (50257, LENGTH):
        raise ValueError("Use the packed 1024-token FineWeb fixture")
    torch.manual_seed(379)
    batch = torch.from_numpy(data.rows(0, 8).astype("int64")).cuda()
    model = WebReader(shape_for(36, data.vocab, LENGTH), dynamic=True, head_chunk=4096, router_group_rows=8)
    model.init_weights()
    model = model.cuda().train()
    cos, sin = model.cos.bfloat16(), model.sin.bfloat16()
    original = F.scaled_dot_product_attention
    call_count = 0
    results = []

    def observe(q, k, v, *args, **kwargs):
        nonlocal call_count
        y = original(q, k, v, *args, **kwargs)
        call_count += 1
        index = call_count

        @torch.no_grad()
        def pullback(grad):
            forward, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, True)
            if not exact(forward, y, torch.int16):
                raise RuntimeError("FlashAttention replay changed the captured forward output")
            upstream = grad if grad.stride(-1) == 1 else grad.contiguous()
            result = replay(q, k, v, y, lse.reshape(-1, LENGTH).contiguous(), cos, sin, upstream)
            results.append(dict(call=index, upstream_stride=upstream.stride(), **result))

        y.register_hook(pullback)
        return y

    with patch.object(F, "scaled_dot_product_attention", observe), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.streamed_forward(batch[:, :-1].contiguous(), batch[:, 1:].contiguous(),
                                             .25, .3, 1 / 32)
        (loss / 32).backward()
    if len(results) != call_count or call_count != model.s.layers + model.s.keep_tail:
        raise RuntimeError("The replay must cover every attention call in both paths")
    return dict(data_sha256=data.fingerprint, input_batch=batch.size(0), seed=379,
                cases=sorted(results, key=lambda row: row["call"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true")
    modes.add_argument("--data", type=Path, help="Replay attention tensors and upstream gradients from FineWeb")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--batch", type=int, nargs="+", choices=(32, 48), default=(32, 48))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.offline:
        result = dict(target="gfx90a offline compiler", triton=triton.__version__, cases=offline())
    elif args.data:
        if torch.cuda.device_count() != 1 or torch.version.hip:
            parser.error("Real FineWeb capture uses one CUDA FlashAttention device")
        check_timing_gpu()
        result = dict(target=torch.cuda.get_device_name(), triton=triton.__version__, **real_fineweb(args.data))
        check_timing_gpu()
    else:
        if torch.cuda.device_count() != 1 or (torch.version.hip and args.library is None):
            parser.error("Expose one GPU and pass the AOTriton forward library on ROCm")
        library = load_library(args.library) if args.library else None
        if library:
            setup_forward(library)
        check_timing_gpu()
        cases = []
        for batch in args.batch:
            torch.manual_seed(379)
            cases.extend(measure(batch, library, args.reverse, not args.verify_only))
        check_timing_gpu()
        result = dict(target=torch.cuda.get_device_name(), triton=triton.__version__, cases=cases)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

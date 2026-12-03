"""Qwen3.5-4B k4 convolution and 32-value-head FLA kernel probes."""

import argparse
from copy import copy
from itertools import product
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
from torch.nn import functional as F
from fla.modules.causal_conv1d.ops import causal_conv1d
from fla.ops.common.chunk_o import chunk_fwd_kernel_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from native_reader_qwen35_pilot import write_json


def time_operator(step, count=12):
    step()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(count)]
    for start, stop in pairs:
        start.record()
        step()
        stop.record()
    torch.cuda.synchronize()
    return median(start.elapsed_time(stop) for start, stop in pairs)


def comparison(candidate, reference):
    pairs = [(x.detach(), y.detach()) for x, y in zip(candidate, reference, strict=True)]
    return dict(exact=[torch.equal(x, y) for x, y in pairs],
                relative_l2=[float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-12))
                             for x, y in pairs])


def convolution_probe():
    channels, length = 8192, 512
    sequence_lengths = (97, 178, 237)
    offsets_cpu = torch.tensor([0, 97, 275, 512], dtype=torch.long)
    offsets = offsets_cpu.cuda()
    x = torch.randn((1, length, channels), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn((channels, 4), device="cuda", dtype=x.dtype) * .25).requires_grad_()
    cotangent = torch.randn_like(x)

    def conv_torch():
        outputs = [F.silu(F.conv1d(row.transpose(1, 2), weight[:, None], padding=3, groups=channels)
                          [:, :, :row.size(1)].transpose(1, 2)) for row in x.split(sequence_lengths, dim=1)]
        y = torch.cat(outputs, dim=1)
        return y, *torch.autograd.grad(y, (x, weight), cotangent)

    def conv_fla(fused):
        y, _ = causal_conv1d(x, weight, activation="silu" if fused else None, backend="triton",
                             cu_seqlens=offsets, cu_seqlens_cpu=offsets_cpu)
        if not fused:
            y = F.silu(y)
        return y, *torch.autograd.grad(y, (x, weight), cotangent)

    reference = conv_torch()
    report = {"channels": channels, "sequence_lengths": sequence_lengths, "torch_ms": time_operator(conv_torch)}
    for name, fused in (("fla_split", False), ("fla_fused", True)):
        actual = conv_fla(fused)
        report[name] = dict(ms=time_operator(lambda: conv_fla(fused)), **comparison(actual, reference))
    return report


def gdn_probe():
    shape = (1, 8192, 32, 128)
    q, k, v = [(torch.randn(shape, device="cuda", dtype=torch.bfloat16) * .25).requires_grad_() for _ in range(3)]
    g = (-torch.rand(shape[:3], device="cuda") * .3).requires_grad_()
    beta = torch.rand(shape[:3], device="cuda", dtype=v.dtype, requires_grad=True)
    cotangent = torch.randn_like(v)

    def run():
        y, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        return y, *torch.autograd.grad(y, (q, k, v, g, beta), cotangent)

    reference = run()
    report = dict(shape=shape, baseline_ms=time_operator(run), candidates=[])
    tuner = chunk_fwd_kernel_o
    while not hasattr(tuner, "configs"):
        tuner = tuner.fn
    jit = tuner.fn
    while not hasattr(jit, "device_caches"):
        jit = jit.fn
    base = tuner.best_config
    original_cache = jit.device_caches[torch.cuda.current_device()][0]
    for bv, warps in product((32, 64), (4, 8)):
        config = copy(base)
        config.kwargs = {**base.kwargs, "BV": bv}
        config.num_warps = warps
        original_cache.clear()
        row = dict(tile=config.kwargs, warps=warps, stages=config.num_stages)
        try:
            with patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", {}):
                actual = run()
                row.update(ms=time_operator(run), **comparison(actual, reference))
                row["kernels"] = [dict(spills=getattr(kernel, "n_spills", None), lds=kernel.metadata.shared)
                                  for kernel in original_cache.values()]
        except (RuntimeError, ValueError, CompilationError, OutOfResources) as error:
            row["error"] = str(error)
        report["candidates"].append(row)
    report["baseline_repeat_ms"] = time_operator(run)
    return report


def gva_probe():
    q, k = [(torch.randn((1, 8192, 16, 128), device="cuda", dtype=torch.bfloat16) * .25).requires_grad_()
            for _ in range(2)]
    v = (torch.randn((1, 8192, 32, 128), device="cuda", dtype=q.dtype) * .25).requires_grad_()
    g = (-torch.rand(v.shape[:3], device="cuda") * .3).requires_grad_()
    beta = torch.rand(v.shape[:3], device="cuda", dtype=q.dtype, requires_grad=True)
    cotangent = torch.randn_like(v)

    def run(grouped=False, value_first=False):
        query, key = (q, k) if grouped else (q.repeat_interleave(2, dim=2), k.repeat_interleave(2, dim=2))
        y, _ = chunk_gated_delta_rule(query, key, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True,
                                      state_v_first=value_first)
        return y, *torch.autograd.grad(y, (q, k, v, g, beta), cotangent)

    reference = run()
    report = {"replicated_ms": time_operator(run), "candidates": []}
    for grouped, value_first in ((True, False), (False, True), (True, True)):
        row = dict(grouped=grouped, value_first=value_first)
        try:
            actual = run(grouped, value_first)
            row.update(ms=time_operator(lambda: run(grouped, value_first)), **comparison(actual, reference))
        except (RuntimeError, ValueError, CompilationError, OutOfResources) as error:
            row["error"] = str(error)
        report["candidates"].append(row)
    report["replicated_repeat_ms"] = time_operator(run)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gva-only", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose only the GCD or GPU selected for measurement")
    torch.set_num_threads(1)
    torch.manual_seed(4)
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), hip=torch.version.hip)
    if args.gva_only:
        report["gva"] = gva_probe()
    else:
        report["convolution"] = convolution_probe()
        write_json(args.out, report)
        report["gdn"] = gdn_probe()
    write_json(args.out, report)


if __name__ == "__main__":
    main()

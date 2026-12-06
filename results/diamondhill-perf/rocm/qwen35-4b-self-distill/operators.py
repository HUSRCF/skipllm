"""Qwen3.5-4B k4 convolution and 32-value-head FLA kernel probes."""

import argparse
from contextlib import contextmanager, nullcontext
from copy import copy
import hashlib
import importlib
from itertools import product
from pathlib import Path
from statistics import median
import tempfile
from unittest.mock import patch

import torch
import triton
from torch.nn import functional as F
from fla.modules.causal_conv1d.ops import causal_conv1d
from fla.ops.common.chunk_delta_h import (
    chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64,
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from fla.ops.common.chunk_o import chunk_bwd_kernel_dqkwg, chunk_fwd_kernel_o
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.wy_fast import prepare_wy_repr_bwd_kernel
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


def gdn_step(shape):
    q, k, v = [(torch.randn(shape, device="cuda", dtype=torch.bfloat16) * .25).requires_grad_() for _ in range(3)]
    g = (-torch.rand(shape[:3], device="cuda") * .3).requires_grad_()
    beta = torch.rand(shape[:3], device="cuda", dtype=v.dtype, requires_grad=True)
    cotangent = torch.randn_like(v)

    def run(chunk_size=64):
        y, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True, chunk_size=chunk_size)
        return y, *torch.autograd.grad(y, (q, k, v, g, beta), cotangent)

    return run


def gdn_probe():
    shape = (1, 8192, 32, 128)
    run = gdn_step(shape)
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


def gdn_sft_probe():
    # Most common Registered-v2 math shapes, plus the FineWeb replay microbatch.
    shapes = ((2, 192), (2, 256), (2, 320), (1, 1024))
    report = []
    for batch, tokens in shapes:
        run = gdn_step((batch, tokens, 32, 128))
        reference = run()
        record = dict(batch=batch, tokens=tokens, candidates=[])
        times = {64: []}
        for size in (32, 16):
            row = {"chunk_size": size}
            try:
                actual = run(size)
                row.update(comparison(actual, reference))
                times[size] = []
            except (RuntimeError, ValueError, CompilationError, OutOfResources) as error:
                row["error"] = str(error)
            record["candidates"].append(row)
        order = tuple(times)
        for trial in range(6):
            for size in order if trial % 2 == 0 else reversed(order):
                times[size].append(time_operator(lambda: run(size), count=6))
        record["baseline_ms"] = median(times[64])
        record["baseline_runs_ms"] = times[64]
        for row in record["candidates"]:
            if row["chunk_size"] in times:
                row["runs_ms"] = times[row["chunk_size"]]
                row["ms"] = median(row["runs_ms"])
        report.append(record)
    return report


def gdn_recurrence_probe(phase, out, report):
    kernel = (chunk_gated_delta_rule_fwd_kernel_h_blockdim64 if phase == "forward"
              else chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64)
    tuner = kernel.fn
    jit = tuner.fn
    settings = tuple(product((16, 32, 64), (2, 4), (1, 2)))
    report["phase"] = phase
    report["shapes"] = []
    for batch, tokens in ((2, 256), (1, 1024)):
        run = gdn_step((batch, tokens, 32, 128))
        reference = run()
        baseline_config = str(tuner.best_config)
        published = dict(batch=batch, tokens=tokens, default_config=baseline_config, candidates=[])
        report["shapes"].append(published)
        for bv, warps, stages in settings:
            config = triton.Config({"BV": bv}, num_warps=warps, num_stages=stages)
            row = dict(bv=bv, warps=warps, stages=stages)
            try:
                with patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", {}):
                    launches = []
                    jit_run = jit.run

                    def capture_launch(*args, **kwargs):
                        compiled = jit_run(*args, **kwargs)
                        launches.append(compiled)
                        return compiled

                    with patch.object(jit, "run", capture_launch):
                        row.update(comparison(run(), reference))
                    if str(tuner.best_config) != str(config):
                        raise RuntimeError(f"Requested config was overridden by {tuner.best_config}")
                    row["resources"] = [dict(spills=k.n_spills, lds=k.metadata.shared, registers=k.n_regs)
                                        for k in dict.fromkeys(launches)]
                baseline_ms, candidate_ms = [], []
                for repeat in range(4):
                    if repeat % 2 == 0:
                        baseline_ms.append(time_operator(run, count=6))
                    with patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", {}):
                        candidate_ms.append(time_operator(run, count=6))
                    if repeat % 2 == 1:
                        baseline_ms.append(time_operator(run, count=6))
                row.update(baseline_ms=baseline_ms, candidate_ms=candidate_ms,
                           speedup=median(a / b for a, b in zip(baseline_ms, candidate_ms, strict=True)))
            except (RuntimeError, ValueError, CompilationError, OutOfResources) as error:
                row["error"] = str(error)[:1500]
            published["candidates"].append(row)
            write_json(out, report)


@contextmanager
def gdn_pullback_config(kernel, bv, warps, stages, *, eligible=None, count_dispatch=None):
    tuner = kernel.fn
    launch = tuner.run
    config = triton.Config({}, num_warps=warps, num_stages=stages)
    tuned_cache = {}

    def run(*args, **kwargs):
        if eligible is not None and not eligible(kwargs):
            return launch(*args, **kwargs)
        # BV changes the inner value loop. Preserve BK and the dG reduction grid.
        kwargs["BV"] = bv
        with (patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", tuned_cache)):
            result = launch(*args, **kwargs)
        if count_dispatch is not None:
            if str(tuner.best_config) != str(config):
                raise RuntimeError("The requested FLA pullback configuration was not used")
            count_dispatch(kwargs)
        return result

    with patch.object(tuner, "run", run):
        yield config


def gdn_pullback_probe(phase, out, report, production_layout):
    from qwen_fla_retain_probe import make_variant
    from qwen_fla_retained_state_verify import SPECS, compare, fixture

    kernel = {"query-key": chunk_bwd_kernel_dqkwg, "wy": prepare_wy_repr_bwd_kernel}[phase]
    tuner, jit = kernel.fn, kernel.fn.fn
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    source = Path(module.__file__).read_bytes()
    report.update(phase=phase, retention="all", chunk_source_sha256=hashlib.sha256(source).hexdigest(),
                  heads=dict(query_key=32 if production_layout else 16, value=32, width=128),
                  recurrent_value_first=not production_layout, shapes=[])
    settings = tuple(product((16, 32, 64), (2, 4, 8), (1, 2)))
    torch.manual_seed(379)

    with tempfile.TemporaryDirectory(prefix="skipllm-fla-pullback-") as tmp:
        operation = make_variant(source.decode(), Path(tmp) / "chunk_retained.py")
        training_shapes = (("math-short", 2, 192, None, False), ("math-wide", 2, 320, None, False),
                           ("fineweb", 1, 1024, None, False)) if production_layout else ()
        for name, batch, length, offsets, initial in (*SPECS, *training_shapes):
            inputs, seq, do, ds = fixture(batch, length, offsets, initial)

            def run():
                q, k, v = inputs[:3]
                if production_layout:
                    q, k = q.repeat_interleave(2, dim=2), k.repeat_interleave(2, dim=2)
                keep_state = initial or not production_layout
                output, final = operation(q, k, v, g=inputs[3], beta=inputs[4],
                                          initial_state=inputs[5] if initial else None,
                                          output_final_state=keep_state, cu_seqlens=seq,
                                          state_v_first=not production_layout,
                                          use_qk_l2norm_in_kernel=True)
                if keep_state:
                    gradients = torch.autograd.grad((output, final), inputs, (do, ds))
                else:
                    gradients = torch.autograd.grad(output, inputs, do)
                    final = output.new_empty(0)
                return output.detach(), final.detach(), *gradients

            reference = run()
            summary = dict(name=name, batch=batch, tokens=length, offsets=offsets, initial_state=initial,
                           default_config=str(tuner.best_config), candidates=[])
            report["shapes"].append(summary)
            for bv, warps, stages in settings:
                row = dict(bv=bv, warps=warps, stages=stages)
                try:
                    launches = []
                    launch = jit.run

                    def capture(*args, **kwargs):
                        compiled = launch(*args, **kwargs)
                        launches.append(compiled)
                        return compiled

                    with (gdn_pullback_config(kernel, bv, warps, stages) as forced,
                          patch.object(jit, "run", capture)):
                        row["changed_bits"] = compare(run(), reference)
                        if not launches or str(tuner.best_config) != str(forced):
                            raise RuntimeError("The requested FLA configuration was not exercised")
                    row["resources"] = [dict(spills=k.n_spills, lds=k.metadata.shared, registers=k.n_regs)
                                        for k in dict.fromkeys(launches)]
                    if not any(row["changed_bits"].values()):
                        readings = []
                        for tuned in (False, True, True, False):
                            scope = gdn_pullback_config(kernel, bv, warps, stages) if tuned else nullcontext()
                            with scope:
                                readings.append(time_operator(run, count=9))
                        row.update(fwd_bwd_ms=readings,
                                   speedup_pct=[100 * (readings[a] / readings[b] - 1) for a, b in ((0, 1), (3, 2))])
                except (RuntimeError, ValueError, CompilationError, OutOfResources) as error:
                    row["error"] = str(error)[:1500]
                summary["candidates"].append(row)
                write_json(out, report)

    if not all(any("fwd_bwd_ms" in row for row in shape["candidates"]) for shape in report["shapes"]):
        raise RuntimeError("No bitwise-exact candidate for at least one GVA shape")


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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gva-only", action="store_true")
    modes.add_argument("--gdn-sft", action="store_true")
    modes.add_argument("--gdn-recurrence", choices=("forward", "backward"))
    modes.add_argument("--gdn-pullback", choices=("query-key", "wy"))
    parser.add_argument("--gdn-production-layout", action="store_true",
                        help="Use repeated Q/K heads and key-first state, as in the SFT backbone")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose only the GCD or GPU selected for measurement")
    torch.set_num_threads(1)
    torch.manual_seed(4)
    report = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), hip=torch.version.hip)
    if args.gva_only:
        report["gva"] = gva_probe()
    elif args.gdn_sft:
        report["gdn_sft"] = gdn_sft_probe()
    elif args.gdn_recurrence:
        gdn_recurrence_probe(args.gdn_recurrence, args.out, report)
    elif args.gdn_pullback:
        gdn_pullback_probe(args.gdn_pullback, args.out, report, args.gdn_production_layout)
    else:
        report["convolution"] = convolution_probe()
        write_json(args.out, report)
        report["gdn"] = gdn_probe()
    write_json(args.out, report)


if __name__ == "__main__":
    main()

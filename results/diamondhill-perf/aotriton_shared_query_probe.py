"""Test packed grouped queries with AOTriton's original forward arithmetic."""

import argparse
import json
from pathlib import Path

import torch
import triton
from fwd_kernel_inner import _attn_fwd_inner
from triton import language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, sequence_attention_output, setup_forward
from native_reader_shared_gqa import run as launch_shared_query


@triton.jit
def compact_block(acc, denom, maximum, query, k_ptr, v_ptr, qpos, column, offset, blocks, scale,
                  kv_stride: tl.constexpr, value_stride: tl.constexpr, rows: tl.constexpr,
                  preload: tl.constexpr, causal: tl.constexpr, inner: tl.constexpr):
    for block in range(blocks):
        start = (offset + block) * 64
        key = tl.load(k_ptr + start * kv_stride)
        if preload:
            value = tl.load(v_ptr + start * value_stride)
        qk = tl.zeros((rows, 64), tl.float32)
        if causal:
            qk = tl.where(qpos[:, None] >= (start + column)[None, :], qk, -float("inf"))
        qk += scale * tl.dot(query, key)
        new_maximum = tl.maximum(maximum, tl.max(qk, 1))
        p = tl.math.exp2(qk - new_maximum[:, None])
        correction = tl.math.exp2(maximum - new_maximum)
        acc *= correction[:, None]
        if not preload:
            value = tl.load(v_ptr + start * value_stride)
        denom = denom * correction + tl.sum(p, 1)
        maximum = new_maximum
        acc = tl.dot(p.to(value.dtype), value, acc=acc)
    return acc, denom, maximum


def run(q, k, v, config, out=None, lse=None):
    if len(config) > 10 and config[10]:
        return launch_shared_query(q, k, v, config, _attn_fwd_inner, out, lse, block=compact_block)
    return launch_shared_query(q, k, v, config, _attn_fwd_inner, out, lse)


def measure(library, batch, mask_tiles, clip_future, compact):
    kwargs = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, 12, 1024, 64, **kwargs)
    k = torch.randn(batch, 3, 1024, 64, **kwargs)
    v = torch.randn(batch, 1024, 2, 3, 64, **kwargs)[:, :, 1].transpose(1, 2)
    baseline = lambda: direct_forward(library, q, k, v, .125, sequence_output=True)
    ref_out, ref_lse = baseline()
    before = time_operator(baseline)
    out = sequence_attention_output(q)
    lse = torch.empty_like(ref_lse)
    record = []
    geometry = ((128, 1, 4), (64, 1, 4), (32, 1, 2), (16, 4, 2), (16, 4, 4), (32, 2, 2), (32, 4, 4))
    modes = ((False, 1, True, True, 0), (True, 1, True, True, 0), (True, 1, False, True, 32),
             (True, 1, True, False, 32), (True, 16, False, True, 32), (False, 1, False, False, 0))
    if mask_tiles:
        geometry = ((128, 1, 4), (16, 4, 2), (32, 4, 4), (32, 4, 2), (32, 2, 2), (64, 2, 4))
        modes = ((True, 8, False, True, 32), (True, 16, False, True, 32), (True, 32, False, True, 32),
                 (False, 16, False, True, 32), (True, 16, True, True, 32), (True, 16, False, True, 16))
    for tokens, sharing, warps in geometry:
        for preload, order, sync, fusion, mfma in modes:
            if batch * (12 // sharing) % order:
                continue
            config = [tokens, sharing, warps, preload, order, sync, fusion, mfma, mask_tiles, clip_future, compact]

            def candidate():
                return run(q, k, v, config, out, lse)
            try:
                candidate()
                same = torch.equal(ref_out.view(torch.int16), out.view(torch.int16))
                same_lse = torch.equal(ref_lse.view(torch.int32), lse.view(torch.int32))
                rel = float((out.float()-ref_out.float()).norm() / ref_out.float().norm())
                max_lse = float((ref_lse-lse).abs().max())
                result = dict(us=time_operator(candidate), exact_output=same, exact_lse=same_lse,
                              output_relative_l2=rel, lse_max_abs=max_lse)
            except (CompilationError, OutOfResources, RuntimeError) as error:
                result = {"error": str(error)[-2000:]}
            record.append({"config": config, **result})
            print(json.dumps({"batch": batch, **record[-1]}, allow_nan=False), flush=True)
    return {"batch": batch, "baseline_us": [before, time_operator(baseline)], "candidates": record}


def verify(library, records):
    results = []
    for record in records:
        batch = record["batch"]
        eligible = [row for row in record["candidates"] if row.get("exact_output") and row.get("exact_lse")
                    and row["config"][1] == 4 and row["config"][8] is True]
        config = min(eligible, key=lambda row: row["us"])["config"]
        kwargs = dict(device="cuda", dtype=torch.bfloat16)
        q = torch.randn(batch, 12, 1024, 64, **kwargs)
        k = torch.randn(batch, 3, 1024, 64, **kwargs)
        v = torch.randn(batch, 1024, 2, 3, 64, **kwargs)[:, :, 1].transpose(1, 2)
        cases = (("random", q, k, v), ("peaked", q * 8, k * 8, v),
                 ("tied_queries", torch.zeros_like(q), k, v),
                 ("signed_zero_values", q, k, v * 0.0))
        measurements = []
        for name, query, key, value in cases:
            expected_out, expected_lse = direct_forward(library, query, key, value, .125, sequence_output=True)
            actual_out, actual_lse = run(query, key, value, config)
            measurements.append({"case": name,
                                 "output_equal": torch.equal(expected_out.view(torch.int16), actual_out.view(torch.int16)),
                                 "lse_equal": torch.equal(expected_lse.view(torch.int32), actual_lse.view(torch.int32))})
        results.append({"batch": batch, "selected": config, "checks": measurements})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-mask-tiles", action="store_true")
    parser.add_argument("--clip-future", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--verify-selected", type=Path)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one HIP GCD")
    if args.clip_future and not args.reference_mask_tiles:
        parser.error("--clip-future requires --reference-mask-tiles")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    if args.verify_selected is not None:
        report = verify(library, json.loads(args.verify_selected.read_text()))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if not all(check["output_equal"] and check["lse_equal"] for entry in report for check in entry["checks"]):
            raise RuntimeError("The selected kernel changed at least one reference output")
        return
    report = []
    for batch in (48, 32):
        report.append(measure(library, batch, args.reference_mask_tiles, args.clip_future, args.compact))
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

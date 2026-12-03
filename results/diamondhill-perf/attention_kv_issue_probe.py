"""Measure independent MFMA issue orders and single-wave dK/dV on gfx90a."""

import argparse
import json
import re
from pathlib import Path

import torch
import triton

from attention_kv_layout_kernels import serial_heads_dkv as candidate_dkv
from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, setup_forward
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv
from shared_scores_attention_probe import build_tensors


def measure(library, batch, reverse, mixed):
    q, k, v, dy, out, lse = build_tensors(library, batch)
    delta = torch.empty_like(lse)
    expected = (torch.empty_like(k), torch.empty_like(v))
    output = (torch.empty_like(k), torch.empty_like(v))
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    grid = (32, batch * 3)
    defaults = dict(num_stages=1, matrix_instr_nonkdim=32, kpack=1)

    def prepare():
        make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)

    def reference():
        tensors = (q, k, v, dy, lse, delta, *expected)
        strides = tuple(t.stride() for t in (q, k, v, dy, *expected))
        return serial_heads_dkv[grid](*tensors, *strides, group, cyclic,
                                      num_warps=2, waves_per_eu=2, **defaults)

    def candidate(issue, dp_t, warps, resident, output_t, layout):
        tensors = (q, k, v, dy, lse, delta, *output)
        strides = tuple(t.stride() for t in (q, k, v, dy, *output))
        return candidate_dkv[grid](*tensors, *strides, group, cyclic, 32, 1, True, True, False, output_t,
                                   issue, dp_t, layout, num_warps=warps, waves_per_eu=resident, **defaults)

    def mismatches():
        return [int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16))) for a, b in zip(expected, output)]

    def resources(kernel):
        assembly = kernel.asm.get("amdgcn", "")
        return dict(vgpr=kernel.n_regs, spills=kernel.n_spills, lds=kernel.metadata.shared,
                    mfma_static=len(re.findall(r"\bv_mfma_", assembly)),
                    ds_static=len(re.findall(r"\bds_(?:read|write)", assembly)))

    prepare()
    native = reference()
    before = time_operator(reference)
    setups = [(issue, transpose_dp, warps, waves, False, 0)
              for warps, waves in ((1, 2), (1, 3), (2, 2), (2, 3))
              for issue in (0, 1, 2, 3) for transpose_dp in (False, True)]
    setups.extend((issue, False, warps, 2, True, 0) for warps in (1, 2, 4) for issue in (0, 2))
    if mixed:
        setups = [(issue, dp_t, warps, 2, False, layout)
                  for issue in (0, 1, 2, 3)
                  for dp_t, warps in ((False, 2), (True, 2), (False, 4))
                  for layout in (1, 2)]
    records = []
    for setting in setups[::-1] if reverse else setups:
        try:
            kernel = candidate(*setting)
            row = dict(us=time_operator(lambda: candidate(*setting)), mismatches=mismatches(), **resources(kernel))
        except (triton.CompilationError, triton.OutOfResources) as error:
            row = dict(error=f"{type(error).__name__}: {str(error)[:1800]}")
        records.append(dict(config=setting, **row))
        print(json.dumps(records[-1], allow_nan=False), flush=True)

    after = time_operator(reference)
    best = min((r for r in records if not any(r.get("mismatches", [1]))), key=lambda r: r["us"], default=None)
    checks = []
    if best:
        for name in ("sharp", "signed-zero"):
            if name == "sharp":
                q = q * 8
            else:
                dy = dy * 0
            out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
            prepare()
            reference()
            candidate(*best["config"])
            checks.append(dict(input=name, mismatches=mismatches()))
    return dict(batch=batch, mixed_outputs=mixed, baseline_us=[before, after], baseline_resources=resources(native),
                trials=records, best_exact=best, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--mixed-outputs", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    library = load_library(args.library)
    setup_forward(library)
    row = measure(library, args.rows // 1024, args.reverse, args.mixed_outputs)
    args.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

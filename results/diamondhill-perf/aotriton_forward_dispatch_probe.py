"""Compare dense AOTriton forward launch schedules at fixed arithmetic tiles."""

import argparse
import importlib
import json
import sys
from pathlib import Path

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

import native_reader_aotriton as aot
from gemm_probe import time_operator


def launch(kernel, q, k, v, y, lse, indices, counter, configuration):
    block_m, warps, waves, preload, multiplier = configuration
    batch = q.size(0)
    units = torch.cuda.get_device_properties(q.device).multi_processor_count
    tiles = 1024 // block_m
    grid = (min(units * multiplier, batch * 12 * tiles),) if multiplier else (tiles, 12, batch)
    strides = {
        f"stride_{name}{axis}": size
        for name, tensor, axes in (("q", q, "zhmk"), ("k", k, "zhnk"),
                                   ("v", v, "zhkn"), ("o", y, "zhmn"))
        for axis, size in zip(axes, tensor.stride(), strict=True)
    }
    counter.zero_()
    kernel[grid](
        Q=q, K=k, V=v, B=None, A=None, Sm_scale=.125, L=lse, Out=y,
        Q_descale=None, K_descale=None, P_scale=None, P_descale=None, V_descale=None,
        **strides, stride_bz=0, stride_bh=0, stride_bm=0, stride_bn=0, stride_az=0, stride_ah=0,
        Num_head_q=12, Num_head_k=3, Num_seqlens=0, cu_seqlens_q=indices, cu_seqlens_k=indices,
        Max_seqlen_q=1024, Max_seqlen_k=1024, BLOCK_DMODEL=64, Head_dim=64, PADDED_HEAD=False,
        ENABLE_DROPOUT=False, dropout_p=0., philox_seed_ptr=None, philox_offset1=None, philox_offset2=0,
        philox_seed_output=None, philox_offset_output=None, RETURN_ENCODED_SOFTMAX=False,
        encoded_softmax=None, CAUSAL_TYPE=3, Window_left=-2147483647, Window_right=-2147483647,
        BIAS_TYPE=0, USE_ALIBI=False, INT8=False, INT8_KV=False, USE_P_SCALE=False,
        PERSISTENT_TYPE=2 if multiplier else 0, persistent_atomic_counter=counter,
        Num_CU=units, GRID_CU_MULTIP=max(1, multiplier), Batch=batch, BLOCK_M=block_m, BLOCK_N=64,
        PRE_LOAD_V=preload, num_warps=warps, num_stages=1, waves_per_eu=waves,
    )


def probe(batch, library, kernel, retune_tiles=False):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, 12, 1024, 64, **opts)
    k = torch.randn(batch, 3, 1024, 64, **opts)
    v = torch.randn(batch, 1024, 2, 3, 64, **opts)[:, :, 1].transpose(1, 2)
    reference, reference_lse = aot.direct_forward(library, q, k, v, .125, sequence_output=True)
    baseline_us = time_operator(lambda: aot.direct_forward(library, q, k, v, .125, sequence_output=True))
    y, lse = torch.empty_like(reference), torch.empty_like(reference_lse)
    indices = torch.zeros(1, dtype=torch.int32, device=q.device)
    counter = torch.zeros((), dtype=torch.int32, device=q.device)
    rows = []
    configurations = [(128, 4, 2, False, copy) for copy in (0, 1, 2, 3, 4, 6, 8, 12)]
    if retune_tiles:
        configurations = [(m, warps, waves, preload, copies)
                          for m, warps in ((32, 2), (64, 2), (64, 4), (128, 4), (128, 8), (256, 8))
                          for waves in (1, 2) for preload in (False, True) for copies in (2, 4)]
    for block_m, warps, waves, preload, multiplier in configurations:
        def forward():
            launch(kernel, q, k, v, y, lse, indices, counter, (block_m, warps, waves, preload, multiplier))

        geometry = dict(multiplier=multiplier, block_m=block_m, warps=warps, waves_per_eu=waves,
                        preload_v=preload)
        try:
            forward()
        except (CompilationError, OutOfResources) as error:
            if not retune_tiles:
                raise
            rows.append(dict(**geometry, error=type(error).__name__))
            print(json.dumps(dict(batch=batch, **rows[-1])), flush=True)
            continue
        equal_out = torch.equal(y.view(torch.int16), reference.view(torch.int16))
        equal_lse = torch.equal(lse.view(torch.int32), reference_lse.view(torch.int32))
        if not torch.allclose(y.float(), reference.float(), atol=.004, rtol=.005):
            raise ValueError(f"Forward mismatch with multiplier {multiplier}")
        row = dict(**geometry, us=time_operator(forward), exact_output=equal_out, exact_lse=equal_lse,
                   lse_max_abs=(lse - reference_lse).abs().max().item())
        rows.append(row)
        print(json.dumps(dict(batch=batch, baseline_us=baseline_us, **row)), flush=True)
    return dict(batch=batch, baseline_us=baseline_us, candidates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retune-tiles", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Select one gfx90a GCD")
    sys.path.insert(0, str(args.source))
    kernel = importlib.import_module("fwd_kernel").attn_fwd
    torch.manual_seed(379)
    library = aot.load_library(args.library)
    aot.setup_forward(library)
    results = []
    for batch in (48, 32):
        results.append(probe(batch, library, kernel, args.retune_tiles))
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

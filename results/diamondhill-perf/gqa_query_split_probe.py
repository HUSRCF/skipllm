"""Separate the full causal tiles from the diagonal tile in the gfx90a dQ kernel."""

import argparse
import json
import math
from pathlib import Path

import torch
import triton

from gemm_probe import time_operator
from native_reader_aotriton import direct_forward, load_library, sequence_attention_output, setup_forward
from native_reader_wave64_attention import make_delta, split_query, tiled_dq


def probe(library, batch):
    kwargs = {"device": "cuda", "dtype": torch.bfloat16}
    q = torch.randn((batch, 12, 1024, 64), **kwargs)
    k = torch.randn((batch, 3, 1024, 64), **kwargs)
    v = torch.randn((batch, 1024, 2, 3, 64), **kwargs)[:, :, 1].transpose(1, 2)
    grad = sequence_attention_output(q)
    grad.normal_()
    frequencies = 10000 ** (-torch.arange(32, device="cuda", dtype=torch.float32) / 32)
    phase = torch.arange(1024, device="cuda", dtype=torch.float32)[:, None] * frequencies
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    dq = sequence_attention_output(q)
    out, lse = direct_forward(library, q, k, v, .125, sequence_output=True)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](out, grad, delta, 1024, 64, out.stride(), grad.stride(), 32, num_warps=4)
    shape = q.stride(), k.stride(), v.stride(), grad.stride(), dq.stride()

    def baseline():
        tiled_dq[(64, batch * 3)](q, k, v, grad, lse, delta, dq, 1024, 64, math.log2(math.e),
                                 *shape, 64, 32, True, True, pair_group=16, reverse_tiles=True,
                                 rope_cos=cos, rope_sin=sin, num_warps=2, num_stages=1,
                                 matrix_instr_nonkdim=32, kpack=1, waves_per_eu=3)

    first = time_operator(baseline)
    reference = dq.clone()
    candidates = []
    for qm, kn, warps, mfma in ((64, 32, 2, 32), (64, 32, 4, 32), (64, 32, 2, 16),
                                (128, 32, 4, 32), (128, 32, 2, 32), (64, 64, 2, 32)):
        for stages in (1, 2, 3):
            def run():
                split_query[(1024 // (qm // 4), batch * 3)](
                    q, k, v, grad, lse, delta, dq, cos, sin, *shape, qm, kn, 16, stages,
                    num_warps=warps, num_stages=1, matrix_instr_nonkdim=mfma, kpack=1, waves_per_eu=3,
                )

            row = {"config": [qm, kn, warps, mfma, stages]}
            try:
                row["us"] = time_operator(run)
                row["exact"] = torch.equal(reference.view(torch.int16), dq.view(torch.int16))
                row["relative_l2"] = float((dq.float() - reference.float()).norm() / reference.float().norm())
            except (RuntimeError, triton.CompilationError) as error:
                row["error"] = str(error)
            candidates.append(row)
            print(json.dumps({"batch": batch, **row}, allow_nan=False), flush=True)
    return {"batch": batch, "baseline_us": [first, time_operator(baseline)], "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    result = []
    for batch in (48, 32):
        result.append(probe(library, batch))
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

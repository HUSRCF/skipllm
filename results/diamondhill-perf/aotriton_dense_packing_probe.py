"""Screen dense GQA gradients against the installed AOTriton bit pattern."""

import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import torch

import native_reader_aotriton as aot
from aotriton_schedule_probe import compare, preprocess_gradient
from gemm_probe import time_operator
from native_reader_wave64_attention import packed_backward, serial_heads_dkv, tiled_dq


def probe(batch, library, preprocess, integrated):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(batch, 12, 1024, 64, **opts)
    k = torch.randn(batch, 3, 1024, 64, **opts)
    v = torch.randn(batch, 1024, 2, 3, 64, **opts)[:, :, 1].transpose(1, 2)
    g = torch.randn(batch, 1024, 12, 64, **opts).transpose(1, 2)
    y, lse = aot.direct_forward(library, q, k, v, .125, sequence_output=True)
    reference = aot.split_backward(library, q, k, v, y, g, lse, .125)
    if integrated:
        def launch():
            return packed_backward(q, k, v, y, g, lse, serial_kv=True)

        exact, errors = compare(reference, launch())
        if not exact:
            raise ValueError(f"Integrated mode diverges from installed AOTriton: {errors}")
        return dict(batch=batch, bitwise_equal=exact, relative_l2=errors,
                    reference_us=time_operator(lambda: aot.split_backward(library, q, k, v, y, g, lse, .125)),
                    candidate_us=time_operator(launch))
    dq, dk, dv = map(torch.empty_like, reference)
    delta = torch.empty_like(lse)
    preprocess_gradient(preprocess, y, g, delta)
    common = q, k, v, g, lse, delta
    strides = tuple(t.stride() for t in (q, k, v, g))
    rows = []
    for packed in (False, True):
        for warps, mfma, kpack in ((2, 16, 1), (2, 16, 2), (2, 32, 1), (4, 16, 1), (4, 32, 1)):
            heads = 3 if packed else 12

            def launch():
                tiled_dq[(32, batch * heads)](*common, dq, 1024, 64, math.log2(math.e), *strides,
                                              dq.stride(), 128 if packed else 32, 16, packed, True,
                                              pair_group=16, reverse_tiles=True, num_warps=warps,
                                              num_stages=1, matrix_instr_nonkdim=mfma, kpack=kpack,
                                              waves_per_eu=3)

            launch()
            exact, errors = compare(reference[:1], (dq,))
            rows.append(dict(direction="dq", packed=packed, warps=warps, mfma=mfma, kpack=kpack,
                             bitwise_equal=exact, relative_l2=errors, us=time_operator(launch)))
    for single_loop in (False, True):
        for warps, mfma, kpack in ((2, 16, 1), (2, 16, 2), (2, 32, 1), (4, 16, 1), (4, 32, 1)):
            def launch():
                serial_heads_dkv[(32, batch * 3)](*common, dk, dv, *strides, dk.stride(), dv.stride(),
                                                  16 if batch == 48 else 32, single_loop,
                                                  num_warps=warps, num_stages=1, matrix_instr_nonkdim=mfma,
                                                  kpack=kpack, waves_per_eu=2)

            launch()
            exact, errors = compare(reference[1:], (dk, dv))
            rows.append(dict(direction="dkv", single_loop=single_loop, warps=warps, mfma=mfma, kpack=kpack,
                             bitwise_equal=exact, relative_l2=errors, us=time_operator(launch)))
    if any(max(row["relative_l2"]) > .005 for row in rows):
        raise ValueError("A packed gradient exceeds the numerical tolerance for this benchmark")
    return dict(batch=batch, candidates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--integrated", action="store_true")
    parser.add_argument("--batches", nargs="+", type=int, default=(48, 32))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Select one gfx90a GCD")
    sys.path.insert(0, str(args.source))
    preprocess = importlib.import_module("bwd_preprocess").bwd_preprocess
    torch.manual_seed(379)
    library = aot.load_library(args.library)
    aot.setup_forward(library)
    results = []
    if not args.integrated and set(args.batches) - {32, 48}:
        parser.error("Exhaustive packed shapes are restricted to 32 and 48 rows")
    for batch in args.batches:
        result = probe(batch, library, preprocess, args.integrated)
        results.append(result)
        print(json.dumps(result), flush=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Measure vectorization of the dense BF16 Qwen vocabulary gradient."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd.cdna3 import buffer_load, buffer_store
from triton.experimental.gluon.language.extra import libdevice

from gemm_probe import time_operator
from qwen_sparse_kl_backward_probe import dense_gradient


@g.jit
def dense_vector(logits, norm, coeff, output, vocab: gl.constexpr, tile: gl.constexpr,
                 vector: gl.constexpr, waves: gl.constexpr, buffered: gl.constexpr):
    row = gl.program_id(0)
    block = gl.program_id(1)
    layout: gl.constexpr = gl.BlockedLayout([vector], [64], [waves], [0])
    col = block * tile + gl.arange(0, tile, layout=layout)
    # The row base uses 64 bits. Buffer offsets remain local to the row.
    base = row.to(gl.int64) * vocab
    if buffered:
        value = buffer_load(logits + base, col, mask=col < vocab, other=0)
    else:
        value = gl.load(logits + base + col, col < vocab, 0)
    gradient = libdevice.exp(value.to(gl.float32) - gl.load(norm + row)) * gl.load(coeff + row)
    if buffered:
        buffer_store(gradient.to(gl.bfloat16), output + base, col, mask=col < vocab)
    else:
        gl.store(output + base + col, gradient, col < vocab)


def measure(rows, vocab):
    logits = torch.randn(rows, vocab, device="cuda", dtype=torch.bfloat16)
    norm = torch.rand(rows, device="cuda") * 12 + 4
    coeff = torch.randn(rows, device="cuda") * .01
    logits[0, :6] = torch.tensor([-100., 0., 1., 30., 64., 80.], dtype=logits.dtype, device=logits.device)
    norm[0] = 80.
    reference, result = torch.empty_like(logits), torch.empty_like(logits)

    def baseline():
        return dense_gradient[(rows, triton.cdiv(vocab, 2048))](
            logits, norm, coeff, reference, vocab, 2048, rows * vocab > 2**31, num_warps=4, enable_fp_fusion=False,
        )

    baseline()
    first = time_operator(baseline)
    candidates = []
    for tile, wave_count, vector, buffered in product((2048, 4096, 8192), (4, 8), (4, 8), (False, True)):
        if tile < 64 * wave_count * vector:
            continue

        def candidate():
            return dense_vector[(rows, triton.cdiv(vocab, tile))](
                logits, norm, coeff, result, vocab, tile, vector, wave_count, buffered,
                num_warps=wave_count, enable_fp_fusion=False,
            )

        settings = dict(tile=tile, waves=wave_count, vector=vector, buffered=buffered)
        try:
            instance = candidate()
            candidates.append(dict(settings, us=time_operator(candidate),
                                   bitwise_equal=torch.equal(result.view(torch.int16), reference.view(torch.int16)),
                                   registers=instance.n_regs, spills=instance.n_spills))
        except (triton.CompilationError, triton.OutOfResources) as error:
            candidates.append(dict(settings, error=str(error)))
    return dict(rows=rows, vocab=vocab, baseline_us=[first, time_operator(baseline)], candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    results = []
    for rows in (8192, 16384):
        result = measure(rows, 248320)
        results.append(result)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

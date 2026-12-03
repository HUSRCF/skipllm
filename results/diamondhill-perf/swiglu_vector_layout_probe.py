"""Check vector loads and stores for production-shaped gfx90a SwiGLU."""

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
from native_reader_wave64_swiglu import swiglu_backward, swiglu_forward


@g.jit
def load(pointer, offset, buffer: gl.constexpr):
    if buffer:
        return buffer_load(pointer, offset).to(gl.float32)
    return gl.load(pointer + offset).to(gl.float32)


@g.jit
def store(values, pointer, offset, buffer: gl.constexpr):
    if buffer:
        buffer_store(values.to(gl.bfloat16), pointer, offset)
    else:
        gl.store(pointer + offset, values)


@g.jit
def swiglu_vector(packed, upstream, output, width: gl.constexpr, block: gl.constexpr,
                  vector: gl.constexpr, waves: gl.constexpr, buffer: gl.constexpr, backward: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([vector], [64], [waves], [0])
    index = gl.program_id(0) * block + gl.arange(0, block, layout=layout)
    offset = index + (index // width) * width
    gate = load(packed, offset, buffer)
    up = load(packed, offset + width, buffer)
    denom = 1.0 + libdevice.exp(-gate)
    if backward:
        grad = load(upstream, index, buffer)
        sigmoid = 1.0 / denom
        grad_silu = (grad * up) * sigmoid
        store(grad_silu * (1.0 + gate * (1.0 - sigmoid)), output, offset, buffer)
        store(grad * (gate / denom), output, offset + width, buffer)
    else:
        store((gate / denom) * up, output, index, buffer)


def variants(rows, exhaustive=False):
    width = 2048
    packed = torch.randn((rows, width * 2), dtype=torch.bfloat16, device="cuda")
    gradient = torch.randn((rows, width), dtype=packed.dtype, device=packed.device)
    if exhaustive:
        encodings = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
        packed[:, :width].copy_(encodings.view(torch.bfloat16).reshape_as(gradient))
    count = gradient.numel()
    measurements = {}
    for backwards in (False, True):
        reference, output = (torch.empty_like(packed if backwards else gradient) for _ in range(2))

        def incumbent():
            grid = (count // 2048,)
            if backwards:
                return swiglu_backward[grid](packed, gradient, reference, count, width, 2048, num_warps=8)
            return swiglu_forward[grid](packed, reference, count, width, 2048, num_warps=8)

        incumbent()
        before = None if exhaustive else time_operator(incumbent)
        candidates = []
        for block, wave_count, vector, buffered in product((1024, 2048, 4096), (4, 8), (2, 4, 8), (False, True)):
            if block < wave_count * 64 * vector or count % block:
                continue
            config = dict(block=block, waves=wave_count, vector=vector, buffered=buffered)

            def candidate():
                return swiglu_vector[(count // block,)](
                    packed, gradient, output, width, block, vector, wave_count, buffered, backwards,
                    num_warps=wave_count,
                )

            try:
                instance = candidate()
                row = dict(config, bitwise_equal=torch.equal(reference.view(torch.int16), output.view(torch.int16)),
                           registers=instance.n_regs, spills=instance.n_spills)
                if not exhaustive:
                    row["us"] = time_operator(candidate)
            except (triton.CompilationError, triton.OutOfResources) as error:
                row = dict(config, error=str(error))
            candidates.append(row)
        measurements["backward" if backwards else "forward"] = {
            "incumbent_us": [before, None if exhaustive else time_operator(incumbent)], "candidates": candidates,
        }
    return dict(rows=rows, exhaustive_encodings=exhaustive, **measurements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    results = []
    for rows, exhaustive in ((32768, False), (49152, False), (32, True)):
        entry = variants(rows, exhaustive)
        results.append(entry)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(json.dumps(entry, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

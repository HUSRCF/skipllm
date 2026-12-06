"""Share the ungated QK product between two value heads in FLA's local dV."""

import argparse
from itertools import product
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from fla.ops.common.chunk_o import chunk_bwd_dv_local
from fla.ops.utils import prepare_chunk_indices
from fla.ops.utils.op import exp2

from gemm_probe import time_operator


@triton.jit(do_not_specialize=["length"])
def paired_local_dv(q, k, gates, upstream, output, offsets, chunks, scale, length,
                    VARLEN: tl.constexpr, UNROLL: tl.constexpr, BV: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    batch_head = tl.program_id(1).to(tl.int64)
    batch, head = batch_head // 16, batch_head % 16
    if VARLEN:
        seq = tl.load(chunks + tile * 2)
        tile = tl.load(chunks + tile * 2 + 1).to(tl.int64)
        start = tl.load(offsets + seq).to(tl.int64)
        length = tl.load(offsets + seq + 1).to(tl.int64) - start
    else:
        start = batch * length
    positions = tile * 64 + tl.arange(0, 64)
    in_bounds = positions < length
    token = start + positions
    k0 = k + token[:, None] * (16 * 128) + head * 128
    q0 = q + token[None, :] * (16 * 128) + head * 128
    channel = tl.arange(0, 32)
    scores = tl.zeros((64, 64), dtype=tl.float32)
    for block in range(4):
        key = tl.load(k0 + (block * 32 + channel[None, :]), mask=in_bounds[:, None], other=0)
        query = tl.load(q0 + (block * 32 + channel[:, None]), mask=in_bounds[None, :], other=0)
        scores += tl.dot(key, query) * scale
    causal = ((positions[:, None] <= positions[None, :])
              & (in_bounds[:, None] & in_bounds[None, :]))
    for member in tl.range(0, 2, loop_unroll_factor=UNROLL):
        value_head = head * 2 + member
        gate = tl.load(gates + token * 32 + value_head, mask=in_bounds, other=0)
        weight = scores * exp2(gate[None, :] - gate[:, None])
        weight = tl.where(causal, weight, 0).to(upstream.dtype.element_ty)
        base = (token[:, None] * 32 + value_head) * 128
        for block in range(128 // BV):
            column = block * BV + tl.arange(0, BV)
            source = tl.load(upstream + base + column[None, :], mask=in_bounds[:, None], other=0)
            result = tl.dot(weight, source)
            tl.store(output + base + column[None, :], result, mask=in_bounds[:, None])


def paired_chunk_bwd_dv_local(*, q, k, do, g, scale, cu_seqlens=None, chunk_indices=None,
                              chunk_size=64):
    batch, length, heads, width = q.shape
    supported = (torch.version.hip is not None and q.is_cuda and chunk_size == 64 and (heads, width) == (16, 128)
                 and k.shape == q.shape and do.shape == (batch, length, 32, 128)
                 and q.dtype == k.dtype == do.dtype == torch.bfloat16 and g is not None
                 and g.shape == do.shape[:3] and g.dtype == torch.float32
                 and q.is_contiguous() and k.is_contiguous() and do.is_contiguous() and g.is_contiguous())
    if not supported:
        repeat = do.size(2) // q.size(2)
        return chunk_bwd_dv_local(q.repeat_interleave(repeat, 2), k.repeat_interleave(repeat, 2), do,
                                  g=g, scale=scale, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices,
                                  chunk_size=chunk_size)
    varlen = cu_seqlens is not None
    if varlen and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    count = len(chunk_indices) if varlen else triton.cdiv(length, chunk_size)
    output = torch.empty_like(do)
    paired_local_dv[(count, batch * heads)](q, k, g, do, output, cu_seqlens, chunk_indices, scale, length,
                                           varlen, 2, 64, num_warps=4, num_stages=3)
    return output


def measure(batch, length, offsets, seed):
    torch.manual_seed(seed)
    device = "cuda"
    shape = (batch, length)
    opts = dict(device=device, dtype=torch.bfloat16)
    q = torch.randn((*shape, 16, 128), **opts) * .125
    k = torch.randn_like(q)
    upstream = torch.randn((*shape, 32, 128), **opts)
    gates = -torch.rand((*shape, 32), dtype=torch.float32, device=device) * 4
    seq = torch.tensor(offsets, device=device) if offsets else None
    chunks = prepare_chunk_indices(seq, 64) if offsets else None
    count = len(chunks) if offsets else triton.cdiv(length, 64)
    output = torch.empty_like(upstream)
    scale = 128**-.5

    def replicated():
        return chunk_bwd_dv_local(q.repeat_interleave(2, 2), k.repeat_interleave(2, 2), upstream,
                                  g=gates, scale=scale, cu_seqlens=seq, chunk_indices=chunks)

    def grouped():
        return chunk_bwd_dv_local(q, k, upstream, g=gates, scale=scale, cu_seqlens=seq, chunk_indices=chunks)

    expected = replicated()
    candidates = []
    for bv, waves, unroll in product((32, 64), (2, 4), (1, 2)):
        def run():
            return paired_local_dv[(count, batch * 16)](
                q, k, gates, upstream, output, seq, chunks, scale, length, bool(offsets), unroll,
                bv, num_warps=waves, num_stages=3)

        compiled = run()
        differences = int((output.view(torch.int16) != expected.view(torch.int16)).sum())
        error = float((output.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))
        timings = [time_operator(fn) for fn in (grouped, run, run, grouped)]
        candidates.append(dict(bv=bv, waves=waves, unroll=unroll, differences=differences,
                               relative_l2=error, abba_us=timings, spills=compiled.n_spills,
                               lds_bytes=compiled.metadata.shared, registers=compiled.n_regs))
    return dict(batch=batch, length=length, offsets=offsets, seed=seed,
                repeated_us=time_operator(replicated), candidates=candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--suite", choices=("math", "long"), required=True)
    args = parser.parse_args()
    if torch.version.hip is None or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    shapes = {"math": ((2, 192, None, 3417), (2, 256, None, 379)),
              "long": ((1, 1024, None, 419), (1, 397, [0, 1, 4, 68, 397], 211))}[args.suite]
    results = []
    for shape in shapes:
        results.append(measure(*shape))
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

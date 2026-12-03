"""Grouped-query forward with the reference AOTriton 0.11.2b reduction order."""

from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys

import torch
import triton
from triton import language as tl

from native_reader_aotriton import direct_forward, sequence_attention_output
from native_reader_wave64_attention import attention_tile, tile_offsets


_EXACT = (32, 4, 4, False, 16, False, True, 32, True, True)
_EXACT_56 = (*_EXACT[:4], 8, *_EXACT[5:])
_INNER_SHA256 = "a2242172b5d08b09f006c58fa1c78cb970b49e3a200d7a807b1f2929d82c8741"


@triton.jit
def reference_block(acc, denom, maximum, query, k_ptr, v_ptr, qpos, column, offset, blocks, scale,
                    kv_stride: tl.constexpr, value_stride: tl.constexpr, rows: tl.constexpr,
                    preload: tl.constexpr, causal: tl.constexpr, inner: tl.constexpr):
    acc, _, _, denom, maximum = inner(
        acc, acc, acc, denom, maximum, scale, query, query, query,
        k_ptr, k_ptr, k_ptr, v_ptr, v_ptr, v_ptr, kv_stride, value_stride, None, 0,
        0, blocks, 0, offset, None, 1024, 1024, 64, 0, 0, 0, 0, None, 1024, 2147483647, 0,
        None, None, None, None, None, IS_CAUSAL=causal,
        BLOCK_M=rows, BLOCK_DMODEL0=64, BLOCK_DMODEL1=0, BLOCK_DMODEL2=0, BLOCK_N=64,
        OFFS_M=qpos, OFFS_N=column, PRE_LOAD_V=preload, MASK_STEPS=causal, ENABLE_DROPOUT=False,
        RETURN_ENCODED_SOFTMAX=False, PADDED_HEAD=False, INT8_GEMM=False, INT8_KV=False, USE_P_SCALE=False,
    )
    return acc, denom, maximum


@triton.jit
def grouped_aot(q, k, v, output, lse, scale, qs: tl.constexpr, ks: tl.constexpr, vs: tl.constexpr,
                os: tl.constexpr, tokens: tl.constexpr, sharing: tl.constexpr, order: tl.constexpr,
                preload: tl.constexpr, sync_diag: tl.constexpr, mask_tiles: tl.constexpr, clip_future: tl.constexpr,
                compute: tl.constexpr, inner: tl.constexpr):
    tile, pair = attention_tile(1024 // tokens, order, False)
    per_sample: tl.constexpr = 12 // sharing
    batch, group = pair // per_sample, pair % per_sample
    kv = group * sharing // 4
    rows: tl.constexpr = tokens * sharing
    row = tl.arange(0, rows)
    qpos = tile * tokens + row % tokens
    head = group * sharing + row // tokens
    width = tl.arange(0, 64)
    column = tl.arange(0, 64)
    query = tl.load(q + tile_offsets(batch, head, qpos, width, qs))
    k_ptr = k + batch * ks[0] + kv * ks[1] + width[:, None] * ks[3] + column[None, :] * ks[2]
    v_ptr = v + batch * vs[0] + kv * vs[1] + column[:, None] * vs[2] + width[None, :] * vs[3]
    scale2 = scale * 1.44269504089
    acc = tl.zeros((rows, 64), tl.float32)
    denom = tl.full((rows,), 1., tl.float32)
    maximum = tl.full((rows,), -3.40282e+38, tl.float32)
    if mask_tiles:
        # Preserve AOTriton's masked-loop boundary for its original 128-query tile.
        first_masked = tile * tokens // 128 * 2
        last_masked = tl.cdiv((tile + 1) * tokens, 64) if clip_future else first_masked + 2
    else:
        first_masked = tile * tokens // 64
        last_masked = tl.cdiv((tile + 1) * tokens, 64)
    if first_masked > 0:
        acc, denom, maximum = compute(acc, denom, maximum, query, k_ptr, v_ptr, qpos, column,
                                      0, first_masked, scale2, ks[2], vs[2], rows, preload, False, inner)
    if sync_diag:
        tl.debug_barrier()
    acc, denom, maximum = compute(acc, denom, maximum, query, k_ptr, v_ptr, qpos, column,
                                  first_masked, last_masked - first_masked, scale2,
                                  ks[2], vs[2], rows, preload, True, inner)
    reciprocal = 1 / denom[:, None]
    tl.store(output + tile_offsets(batch, head, qpos, width, os), acc * reciprocal)
    tl.store(lse + (batch * 12 + head) * 1024 + qpos, (maximum + tl.math.log2(denom)) * 0.6931471824645996)


def run(q, k, v, config, inner, out=None, lse=None, *, block=reference_block):
    tokens, sharing, warps, preload, order, sync, fusion, mfma, mask_tiles, *options = config
    clip_future = bool(options and options[0])
    batch = q.size(0)
    if (q.shape[1:] != (12, 1024, 64) or k.shape != (batch, 3, 1024, 64) or v.shape != k.shape
            or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype):
        raise ValueError("The shared-query probe requires the BF16 FineWeb GQA layout")
    if sharing not in (1, 2, 4) or not 0 < tokens <= 128 or 128 % tokens:
        raise ValueError("The shared-query probe requires complete tiles aligned to the original causal mask")
    if order < 1 or batch * (12 // sharing) % order:
        raise ValueError("The workgroup order must divide the number of batch/head pairs")
    if out is None:
        out = sequence_attention_output(q)
        lse = torch.empty((batch * 12, 1024), device=q.device, dtype=torch.float32)
    grouped_aot[(1024 // tokens, batch * (12 // sharing))](
        q, k, v, out, lse, .125, q.stride(), k.stride(), v.stride(), out.stride(),
        tokens, sharing, order, preload, sync, mask_tiles, clip_future, block, inner, num_warps=warps, num_stages=1,
        waves_per_eu=2, enable_fp_fusion=fusion, matrix_instr_nonkdim=mfma,
    )
    return out, lse


def shared_forward_from_source(source, *, wide_query=False):
    """Load the matching AOTriton inner loop for eligible training batches."""
    source = source.resolve()
    inner_file = source / "fwd_kernel_inner.py"
    if sha256(inner_file.read_bytes()).hexdigest() != _INNER_SHA256:
        raise ValueError("The shared-query forward requires the AOTriton 0.11.2b inner loop")
    sys.path.insert(0, str(source))
    try:
        reference = import_module("fwd_kernel_inner")
    finally:
        sys.path.pop(0)
    if reference.__file__ is None or Path(reference.__file__).resolve() != inner_file:
        raise ValueError(f"Expected the AOTriton forward source from {source}")

    batches = (32, 48, 56, 64) if wide_query else (32, 48)

    def forward(library, q, k, v, scale, *, sequence_output):
        batch = q.size(0)
        if (batch in batches and q.shape[1:] == (12, 1024, 64)
                and k.shape == (batch, 3, 1024, 64) and v.shape == k.shape
                and q.dtype == k.dtype == v.dtype == torch.bfloat16
                and scale == .125 and sequence_output):
            config = _EXACT_56 if batch == 56 else _EXACT
            return run(q, k, v, config, reference._attn_fwd_inner)
        return direct_forward(library, q, k, v, scale, sequence_output=sequence_output)

    return forward

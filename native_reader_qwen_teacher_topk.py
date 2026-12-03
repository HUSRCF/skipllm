"""Screen the BF16 teacher projection before selecting the ordered Top-64."""

import torch
import triton
from triton import language as tl


_REFERENCE_TORCH_BUILD = "78258b9de6f4e44e7b8df165d4651bf2e14acf62"
SCREENED_TOKEN_CHUNKS = (4096, 6144)


@triton.jit
def gather_candidates(logits, cutoff, counts, nan_rows, values, indices, vocab: tl.constexpr,
                      capacity: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1) * tile + tl.arange(0, tile)
    valid = column < vocab
    score = tl.load(logits + row * vocab + column, valid, other=-float("inf"))
    threshold = tl.load(cutoff + row)
    keep = valid & (score >= threshold)
    count = tl.sum(keep.to(tl.int32), 0)
    if count > 0:
        offset = tl.atomic_add(counts + row, count, sem="relaxed")
        slot = offset + tl.cumsum(keep.to(tl.int32), 0) - 1
        active = keep & (slot < capacity)
        tl.store(values + row * capacity + slot, score, active)
        tl.store(indices + row * capacity + slot, column, active)
    if tl.sum((score != score).to(tl.int32), 0):
        tl.atomic_or(nan_rows + row, 1, sem="relaxed")


def screened_top64(logits, sample, capacity, tile, *, reduce_ties=False):
    rows, vocab = logits.shape
    if logits.dtype != torch.bfloat16 or not logits.is_contiguous() or logits.numel() >= 2**31:
        raise ValueError("Expected a contiguous BF16 teacher vocabulary within the index bound")
    # The 64th prefix value is a lower bound on the full-vocabulary cutoff.
    cutoff = logits[:, :sample].topk(64).values[:, -1].contiguous()
    values = logits.new_full((rows, capacity), -float("inf"))
    indices = torch.zeros((rows, capacity), device=logits.device, dtype=torch.int32)
    counts = torch.zeros(rows, device=logits.device, dtype=torch.int32)
    nan_rows = torch.zeros_like(counts)
    gather_candidates[(rows, triton.cdiv(vocab, tile))](
        logits, cutoff, counts, nan_rows, values, indices, vocab, capacity, tile, num_warps=8,
    )
    top = values.topk(65, sorted=True)
    kth = top.values[:, 63]
    invalid = (counts < 64) | (counts > capacity) | ~kth.isfinite() | (kth == 0) | (nan_rows != 0)
    if reduce_ties:
        # Include all strictly larger scores before taking the first tied vocabulary indices.
        order = torch.where(values > kth[:, None], indices,
                            torch.where(values == kth[:, None], indices + vocab, 2 * vocab))
        selected = (order.topk(64, largest=False, sorted=True).values % vocab).long()
    else:
        selected = indices.gather(1, top.indices[:, :64]).long()
        selected = torch.cat((selected[:, :63].sort(dim=1).values, selected[:, 63:]), dim=1)
        invalid |= kth == top.values[:, 64]
    fallback = invalid.nonzero(as_tuple=True)[0]
    if fallback.numel():
        # A single input row can select a different PyTorch sorting kernel.
        multiple = fallback.expand(2) if fallback.numel() == 1 else fallback
        selected[fallback] = logits.index_select(0, multiple).topk(64, sorted=False).indices[:fallback.numel()]
    return selected, counts, fallback


def teacher_top64(logits):
    # Equal-score order belongs to the installed ROCm implementation, not torch.topk's API.
    if (logits.ndim != 2 or logits.size(0) not in SCREENED_TOKEN_CHUNKS or logits.size(1) != 248320
            or not logits.is_contiguous()
            or torch.version.git_version != _REFERENCE_TORCH_BUILD):
        return logits.topk(64, sorted=False).indices
    return screened_top64(logits, 8192, 512, 4096, reduce_ties=True)[0]

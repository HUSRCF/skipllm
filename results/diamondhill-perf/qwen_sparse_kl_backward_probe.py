"""Replay the grouped Top-64 KL loss with direct dense and sparse gradient writes."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from native_reader_qwen35_pilot import grouped_log_probs


@triton.jit
def dense_gradient(logits, norm, coeff, output, vocab: tl.constexpr, block: tl.constexpr, wide: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * block + tl.arange(0, block)
    row_offset = row.to(tl.int64) * vocab if wide else row * vocab
    index = row_offset + col
    raw = tl.load(logits + index, col < vocab, other=0).to(tl.float32)
    total = tl.load(norm + row)
    scale = tl.load(coeff + row)
    tl.store(output + index, libdevice.exp(raw - total) * scale, col < vocab)


@triton.jit
def sparse_correction(logits, norm, coeff, positions, corrections, gold, ce, output,
                      vocab: tl.constexpr, topk: tl.constexpr, wide: tl.constexpr):
    row = tl.program_id(0)
    index = row * topk + tl.arange(0, topk)
    position = tl.load(positions + index).to(tl.int32)
    gold_position = tl.load(gold + row).to(tl.int32)
    correction = tl.load(corrections + index)
    grad_ce = tl.load(ce + row)
    total, scale = tl.load(norm + row), tl.load(coeff + row)
    row_offset = row.to(tl.int64) * vocab if wide else row * vocab
    offset = row_offset + position
    raw = tl.load(logits + offset).to(tl.float32)
    grad = libdevice.exp(raw - total) * scale
    tl.store(output + offset, (grad + tl.where(position == gold_position, -grad_ce, 0)) + correction)
    if tl.sum((position == gold_position).to(tl.int32)) == 0:
        target = row_offset + gold_position
        target_value = tl.load(logits + target).to(tl.float32)
        tl.store(output + target, libdevice.exp(target_value - total) * scale - grad_ce)


def terms(logits, ids, teacher_logp, gold, reverse):
    logits = logits.float()
    logp, total = grouped_log_probs(logits, ids)
    ce = total - logits.gather(1, gold[:, None]).squeeze(1)
    a, b = (logp, teacher_logp) if reverse else (teacher_logp, logp)
    kl = (a.exp() * (a - b)).sum(-1)
    return ce, kl, total, logp


def prepare_gradient(logp, target, grad_kl, grad_ce, reverse):
    if reverse:
        scaled = grad_kl[:, None] * logp.exp()
        group_grad = scaled * (logp - target) + scaled
    else:
        group_grad = -(grad_kl[:, None] * target.exp())
    top = logp[:, :-1].exp()
    mass = top.sum(-1)
    tail_grad = -group_grad[:, -1] / (1 - mass.clamp(max=1 - 1e-7))
    tail_grad = torch.where(mass <= 1 - 1e-7, tail_grad, 0)
    sparse = group_grad[:, :-1] + tail_grad[:, None] * top
    return grad_ce - sparse.sum(-1), sparse


def packed_backward(logits, indices, gold, norm, logp, target, ce, kl, reverse, prepare, block, output):
    coeff, corrections = prepare(logp, target, kl, ce, reverse)
    return write_gradient(logits, indices, gold, norm, coeff, corrections, ce, block, output)


def write_gradient(logits, indices, gold, norm, coeff, corrections, ce, block, output):
    rows, vocab = logits.shape
    wide = rows * vocab > 2**31
    dense_gradient[(rows, triton.cdiv(vocab, block))](
        logits, norm, coeff, output, vocab, block, wide, num_warps=4, enable_fp_fusion=False,
    )
    sparse_correction[(rows,)](logits, norm, coeff, indices, corrections.contiguous(), gold, ce, output,
                               vocab, indices.size(1), wide, num_warps=1, enable_fp_fusion=False)
    return output


def check_wide_offsets(logits, ids, gold, target, ce, kl, normalize, prepare):
    """Compare the complete wide output against contiguous slabs with narrow indices."""
    actual = torch.empty_like(logits)
    narrow = torch.empty_like(logits[:8192])
    checks = []
    for reverse in (False, True):
        with torch.no_grad():
            _, _, norm, logp = normalize(logits, ids, target, gold, reverse)
            coeff, corrections = prepare(logp, target, kl, ce, reverse)
        tensors = logits, ids, gold, norm, coeff, corrections, ce
        write_gradient(*tensors, 2048, actual)
        for start in range(0, logits.size(0), narrow.size(0)):
            batch = slice(start, min(start + narrow.size(0), logits.size(0)))
            stop = batch.stop
            reference = narrow[:stop - start]
            write_gradient(*(tensor[batch] for tensor in tensors), 2048, reference)
            checks.append({"reverse_kl": reverse, "rows": [start, stop],
                           "bitwise_equal": torch.equal(actual[batch].view(torch.int16),
                                                        reference.view(torch.int16))})
    return {"rows": logits.size(0), "vocab": logits.size(1), "checks": checks}


def main():
    from gemm_probe import time_operator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or not 0 < args.rows <= 16384:
        parser.error("Select one ROCm GCD and up to 16384 rows")
    torch.manual_seed(379)
    rows, vocab, topk = args.rows, 248320, 64
    logits = torch.randn((rows, vocab), dtype=torch.bfloat16, device="cuda").requires_grad_()
    columns = torch.arange(rows, device="cuda")[:, None] * 313
    ids = (columns + torch.arange(topk, device="cuda") * 887) % vocab
    gold = torch.where(columns.squeeze(1) % 2 == 0, ids[:, 0], (ids[:, 0] + 23) % vocab)
    with torch.no_grad():
        logits[:8].scatter_(1, ids[:8], 30)
    target = torch.randn((rows, topk + 1), device="cuda").log_softmax(dim=-1)
    ce_grad = torch.full((rows,), 0.3 / rows, device="cuda")
    kl_grad = torch.full((rows,), 0.7 / rows, device="cuda")
    baseline_terms = torch.compile(terms, fullgraph=True, dynamic=False)
    prepare = torch.compile(prepare_gradient, fullgraph=True, dynamic=False)
    if rows > 8192:
        result = check_wide_offsets(logits, ids, gold, target, ce_grad, kl_grad, baseline_terms, prepare)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if not all(check["bitwise_equal"] for check in result["checks"]):
            raise RuntimeError("The wide vocabulary gradient changed relative to the narrow slabs")
        return
    result = {}
    for reverse in (False, True):
        def reference():
            ce, kl, _, _ = baseline_terms(logits, ids, target, gold, reverse)
            return torch.autograd.grad((ce, kl), logits, grad_outputs=(ce_grad, kl_grad))[0]

        with torch.no_grad():
            _, _, norm, logp = baseline_terms(logits, ids, target, gold, reverse)
        expected = reference()
        base = time_operator(reference)
        output = torch.empty_like(logits)
        candidates = []
        for block in (1024, 2048, 4096):
            def trial():
                return packed_backward(logits, ids, gold, norm, logp, target, ce_grad, kl_grad,
                                       reverse, prepare, block, output)

            actual = trial()
            # Compare a uniformly spaced slice without materializing two more full FP32 matrices.
            selection = slice(None, None, 997)
            diff = actual[:, selection].float() - expected[:, selection].float()
            rel = diff.norm() / expected[:, selection].float().norm()
            sparse_ids = torch.cat((ids, gold[:, None]), dim=1)
            exact_sparse = expected.gather(1, sparse_ids).float()
            sparse_rel = (actual.gather(1, sparse_ids).float() - exact_sparse).norm() / exact_sparse.norm()
            compute = time_operator(trial)
            candidates.append({"tile": block, "backward_us": compute, "sample_relative_l2": float(rel),
                               "sample_max_abs_error": float(diff.abs().max()),
                               "selected_and_gold_relative_l2": float(sparse_rel)})
        forward = time_operator(lambda: baseline_terms(logits, ids, target, gold, reverse))
        result["reverse_kl" if reverse else "forward_kl"] = {
            "rows": rows, "vocab": vocab, "compiled_forward_backward_us": base,
            "compiled_forward_only_us": forward, "alternatives": candidates,
        }
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        del expected, output


if __name__ == "__main__":
    main()

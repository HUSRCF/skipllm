"""Overlap streamed vocabulary CE with GEMMs from a neighboring slab."""

import sys
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch
import triton

import native_reader_web_vocab as streamed
from joint_vocab_ce_probe import emit_gradient, online_statistics
from streamed_vocab_probe import main as train_benchmark


def original_row_gradient(logits, labels, scale, loss):
    rows, vocab = logits.shape
    stride = logits.stride(0)
    stats = torch.empty(2 * rows, dtype=torch.float32, device=logits.device)
    online_statistics[(rows,)](logits, labels, loss, stats, rows, vocab,
                               stride, 2048, num_warps=8)
    emit_gradient[(triton.cdiv(vocab, 1024), rows)](
        logits, labels, scale, stats, logits, rows, vocab, stride, 1024, num_warps=4)


@contextmanager
def vocabulary_gradient_scope(row_gradient, use_overlap=False):
    original = streamed.advance_ce
    streams = {}

    def advance(hidden, weight, labels, ce, chunk, scale, weight_gradient=None):
        vocab = weight.size(0)
        if (not hidden.is_cuda or vocab != 50257 or chunk not in (8192, 16384)
                or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return original(hidden, weight, labels, ce, chunk, scale, weight_gradient)
        source = hidden.to(torch.bfloat16)
        cast_weight = weight.to(torch.bfloat16)
        nll = torch.empty_like(labels, dtype=torch.float32)
        hidden_gradient = torch.empty_like(hidden)
        coefficient = scale / labels.numel()
        slices = tuple(slice(start, min(start + chunk, labels.numel()))
                       for start in reversed(range(0, labels.numel(), chunk)))
        stride = triton.cdiv(vocab, 64) * 64
        slabs = [torch.empty_strided((chunk, vocab), (stride, 1), device=hidden.device,
                                    dtype=torch.bfloat16) for _ in range(2 if use_overlap else 1)]
        primary = torch.cuda.current_stream(hidden.device)
        side = None
        if use_overlap:
            side = streams.get(hidden.device)
            if side is None:
                side = streams[hidden.device] = torch.cuda.Stream(device=hidden.device)
            for tensor in (*slabs, labels, nll, coefficient):
                tensor.record_stream(side)

        def project(index):
            region = slices[index]
            count = region.stop - region.start
            logits = slabs[index % len(slabs)][:count]
            torch.mm(source[region], cast_weight.T, out=logits)
            return logits, primary.record_event() if side is not None else None

        logits, ready = project(0)
        for index, region in enumerate(slices):
            if side is not None:
                side.wait_event(ready)
            with torch.cuda.stream(side) if side is not None else nullcontext():
                row_gradient(logits, labels[region], coefficient, nll[region])
            next_logits = None
            if side is not None:
                if index + 1 < len(slices):
                    next_logits = project(index + 1)
                primary.wait_stream(side)
            hidden_gradient[region].copy_(logits @ cast_weight)
            dw = (logits.T @ source[region]).float()
            if weight_gradient is None:
                weight_gradient = dw
            else:
                weight_gradient.add_(dw)
            if index + 1 < len(slices):
                logits, ready = next_logits if side is not None else project(index + 1)
        return nll, hidden_gradient, weight_gradient

    with patch.object(streamed, "advance_ce", advance):
        yield


def run(use_overlap):
    with vocabulary_gradient_scope(original_row_gradient, use_overlap):
        train_benchmark()


if __name__ == "__main__":
    if sys.argv[1:2] not in (["--serial-vocab"], ["--overlap-vocab"]):
        raise SystemExit("Choose --serial-vocab or --overlap-vocab")
    run(sys.argv.pop(1) == "--overlap-vocab")

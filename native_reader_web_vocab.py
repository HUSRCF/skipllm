"""Exact chunkwise vocabulary cross-entropy gradients for FineWeb training."""

import ctypes

import torch


class PackedVocabularyCE:
    """Vectorized gfx90a vocabulary loss and gradient for the 50,257-token head."""

    vocab = 50257
    stride = 50304

    def __init__(self, reference, library, *, forward_chunk=None):
        self.reference = reference
        self.forward_chunk = forward_chunk
        self.library = ctypes.CDLL(str(library.resolve()))
        abi = self.library.packed_vocab_training_abi
        abi.argtypes = ()
        abi.restype = ctypes.c_int
        if abi() != 1:
            raise ValueError("The packed vocabulary library does not implement training ABI 1")
        self.statistics = self.library.packed_vocab_statistics
        self.statistics.argtypes = (ctypes.c_void_p,) * 4 + (
            ctypes.c_int, ctypes.c_uint, ctypes.c_void_p,
        )
        self.statistics.restype = ctypes.c_int
        self.gradient = self.library.packed_vocab_gradient_exact
        self.gradient.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
        self.gradient.restype = ctypes.c_int

    def row_gradient(self, logits, labels, coefficient, loss, stats):
        rows = logits.size(0)
        stream = torch.cuda.current_stream(logits.device).cuda_stream
        # Bits [1:0] through [7:6] select the recorded per-lane add order 1,0,2,3.
        code = self.statistics(logits.data_ptr(), labels.data_ptr(), loss.data_ptr(),
                               stats.data_ptr(), rows, 225, stream)
        if code:
            raise RuntimeError(f"Packed vocabulary statistics launch failed: HIP error {code}")
        code = self.gradient(logits.data_ptr(), logits.data_ptr(), labels.data_ptr(),
                             coefficient.data_ptr(), stats.data_ptr(), rows, 2048, stream)
        if code:
            raise RuntimeError(f"Packed vocabulary gradient launch failed: HIP error {code}")

    def project(self, hidden, weight, logits):
        torch.mm(hidden, weight.T, out=logits)

    def cast_weight(self, weight):
        return weight.bfloat16()

    def allocate_logits(self, hidden, rows):
        return torch.empty_strided((rows, self.vocab), (self.stride, 1),
                                   device=hidden.device, dtype=torch.bfloat16)

    def add_weight_gradient(self, accumulator, partial):
        accumulator.add_(partial)

    def advance(self, hidden, weight, labels, chunk, scale, weight_gradient):
        if (not hidden.is_cuda or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16
                or weight.size(0) != self.vocab or chunk not in (8192, 16384)
                or not labels.is_contiguous() or labels.dtype != torch.int64):
            return advance_ce(hidden, weight, labels, self.reference, chunk, scale, weight_gradient)

        source, cast_weight = hidden.bfloat16(), self.cast_weight(weight)
        nll = torch.empty_like(labels, dtype=torch.float32)
        hidden_gradient = torch.empty_like(hidden)
        coefficient = scale / labels.numel()
        forward_chunk = self.forward_chunk or chunk
        if forward_chunk < chunk or forward_chunk % chunk:
            raise ValueError("The vocabulary forward chunk must be a multiple of the gradient chunk")
        slab_rows = min(forward_chunk, labels.numel())
        slab = self.allocate_logits(hidden, slab_rows)
        for start in reversed(range(0, labels.numel(), forward_chunk)):
            count = min(forward_chunk, labels.numel() - start)
            region = slice(start, start + count)
            logits = slab[:count]
            stats = logits.new_empty(2 * count, dtype=torch.float32)
            self.project(source[region], cast_weight, logits)
            self.row_gradient(logits, labels[region], coefficient, nll[region], stats)
            # Keep the original two backward GEMM shapes and reverse order.
            for offset in reversed(range(0, count, chunk)):
                stop = min(offset + chunk, count)
                backward_rows = slice(start + offset, start + stop)
                gradient = logits[offset:stop]
                hidden_gradient[backward_rows].copy_(gradient @ cast_weight)
                dw = gradient.T @ source[backward_rows]
                if weight_gradient is None:
                    weight_gradient = dw.float()
                else:
                    self.add_weight_gradient(weight_gradient, dw)
        return nll, hidden_gradient, weight_gradient


def advance_ce(hidden, weight, labels, ce, chunk, scale, weight_gradient=None):
    if isinstance(ce, PackedVocabularyCE):
        return ce.advance(hidden, weight, labels, chunk, scale, weight_gradient)
    coefficient = scale / labels.numel()
    nll = torch.empty_like(labels, dtype=torch.float32)
    hidden_gradient = torch.empty_like(hidden)
    detached_weight = weight.detach().requires_grad_(True)
    for start in reversed(range(0, labels.numel(), chunk)):
        region = slice(start, start + chunk)
        with torch.enable_grad():
            detached_hidden = hidden[region].detach().requires_grad_(True)
            values = ce(detached_hidden, detached_weight, labels[region])
            dx, dw = torch.autograd.grad(values, (detached_hidden, detached_weight),
                                          grad_outputs=coefficient.expand_as(values))
        nll[region].copy_(values.detach())
        hidden_gradient[region].copy_(dx)
        if weight_gradient is None:
            weight_gradient = dw
        else:
            weight_gradient.add_(dw)
        del values, dx, dw
    return nll, hidden_gradient, weight_gradient


class StreamedPathCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, ce, chunk, scale):
        # Include the trainer's loss scale before the BF16 gradient conversion.
        scale = torch.as_tensor(scale, device=hidden.device, dtype=torch.float32)
        nll, hidden_gradient, weight_gradient = advance_ce(hidden, weight, labels, ce, chunk, scale)
        ctx.save_for_backward(hidden_gradient, weight_gradient, scale)
        ctx.mark_non_differentiable(nll)
        ctx.set_materialize_grads(False)
        return nll.mean(), nll

    @staticmethod
    def backward(ctx, upstream, _):
        hidden_gradient, weight_gradient, scale = ctx.saved_tensors
        if upstream is None:
            return None, None, None, None, None, None
        multiplier = upstream / scale
        return hidden_gradient * multiplier, weight_gradient * multiplier, None, None, None, None


class StreamedDualCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, deep, short, weight, labels, ce, chunk, fraction, short_weight):
        scale = torch.as_tensor(fraction, device=deep.device, dtype=torch.float32)
        # Normal backward visits the short chunks first, so use one FP32 sum in that order.
        short_nll, short_grad, weight_grad = advance_ce(short, weight, labels, ce, chunk, scale * short_weight)
        deep_nll, deep_grad, weight_grad = advance_ce(deep, weight, labels, ce, chunk, scale, weight_grad)
        ctx.save_for_backward(deep_grad, short_grad, weight_grad, scale)
        ctx.mark_non_differentiable(deep_nll, short_nll)
        ctx.set_materialize_grads(False)
        return deep_nll.mean() + short_weight * short_nll.mean(), deep_nll, short_nll

    @staticmethod
    def backward(ctx, upstream, _deep_nll, _short_nll):
        if upstream is None:
            return (None,) * 8
        deep, short, weight, scale = ctx.saved_tensors
        factor = upstream / scale
        return deep * factor, short * factor, weight * factor, None, None, None, None, None

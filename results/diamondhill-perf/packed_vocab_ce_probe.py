"""Compare single-read packed BF16 logits with compiled vocabulary CE on gfx90a."""

import argparse
import ctypes
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from gemm_probe import time_operator

VOCAB = 50257
STRIDE = 50304


def reference(logits, labels):
    return F.cross_entropy(logits.float(), labels, reduction="none")


def measure(rows, launch):
    logits = torch.empty_strided((rows, VOCAB), (STRIDE, 1), device="cuda", dtype=torch.bfloat16)
    logits.normal_(std=2.0).requires_grad_(True)
    labels = torch.randint(VOCAB, (rows,), device=logits.device)
    labels[::211] = -100
    labels[1:3] = torch.tensor([0, VOCAB - 1], device=logits.device)
    scale = logits.new_tensor(0.25 / rows, dtype=torch.float32)
    upstream = scale.expand(rows)
    compiled = torch.compile(reference, fullgraph=True, dynamic=False)

    def original():
        nll = compiled(logits, labels)
        return nll, torch.autograd.grad(nll, logits, upstream)[0]

    reference_loss, reference_grad = original()
    baseline_us = time_operator(original)
    loss = torch.empty_like(reference_loss)
    grad = torch.empty_strided(logits.shape, logits.stride(), device=logits.device, dtype=logits.dtype)
    buffers = [tensor.data_ptr() for tensor in (logits, labels, scale, loss, grad)]
    stream = torch.cuda.current_stream().cuda_stream
    sample = slice(None, None, max(1, rows // 96))
    denominator = reference_grad[sample].float().norm()
    variants = []
    for threads in (256, 512, 1024):
        for fast in (True, False):
            def candidate():
                error = launch(*buffers, rows, threads, fast, stream)
                if error:
                    raise RuntimeError(f"HIP launch failed for {threads} threads: {error}")

            candidate()
            loss_error = (loss - reference_loss).abs().max().item()
            grad_error = ((grad[sample].float() - reference_grad[sample].float()).norm()
                          / denominator).item()
            if loss_error >= 5e-5 or grad_error >= 2e-4 or grad[::211].count_nonzero().item():
                raise ValueError(f"Inaccurate packed CE: {loss_error=}, {grad_error=}")
            mismatch = (grad.view(torch.int16) != reference_grad.view(torch.int16)).count_nonzero().item()
            result = dict(threads=threads, fast_exp=fast, us=time_operator(candidate),
                          loss_max_abs=loss_error, equal_loss=torch.equal(loss, reference_loss),
                          sample_gradient_relative_l2=grad_error, gradient_bit_mismatches=mismatch,
                          gradient_numel=grad.numel())
            print(json.dumps(dict(rows=rows, baseline_us=baseline_us, **result)), flush=True)
            variants.append(result)
    inplace = logits.detach().clone(memory_format=torch.preserve_format)
    if inplace.stride() != logits.stride():
        inplace = torch.empty_strided(logits.shape, logits.stride(), device=logits.device, dtype=logits.dtype)
        inplace.copy_(logits)
    pointers = [inplace.data_ptr(), labels.data_ptr(), scale.data_ptr(), loss.data_ptr()]
    if launch(*pointers, inplace.data_ptr(), rows, 256, True, stream):
        raise RuntimeError("In-place packed CE launch failed")
    result_loss = loss.clone()
    if launch(*buffers, rows, 256, True, stream):
        raise RuntimeError("Out-of-place packed CE launch failed")
    if not torch.equal(inplace.view(torch.int16), grad.view(torch.int16)) or not torch.equal(result_loss, loss):
        raise ValueError("In-place packed CE differs from distinct input and output")
    return dict(rows=rows, baseline_us=baseline_us, variants=variants)


def load_launcher(path):
    library = ctypes.CDLL(str(path.resolve()))
    launch = library.packed_vocab_ce
    launch.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int, ctypes.c_int, ctypes.c_bool, ctypes.c_void_p)
    launch.restype = ctypes.c_int
    return launch


def train(path, arguments, row_ce, overlap):
    from ddp_probe import main as train_benchmark
    from joint_vocab_ce_probe import online_statistics
    from vocab_stream_overlap_probe import original_row_gradient, vocabulary_gradient_scope

    if row_ce == "exact":
        library = ctypes.CDLL(str(path.resolve()))
        launch = library.packed_vocab_gradient_exact
        launch.argtypes = (ctypes.c_void_p,) * 5 + (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
        launch.restype = ctypes.c_int

        def row_gradient(logits, labels, scale, loss):
            rows = logits.size(0)
            stats = logits.new_empty(2 * rows, dtype=torch.float32)
            online_statistics[(rows,)](logits, labels, loss, stats, rows, VOCAB, STRIDE, 2048, num_warps=8)
            stream = torch.cuda.current_stream(logits.device).cuda_stream
            pointer = logits.data_ptr()
            if launch(pointer, pointer, labels.data_ptr(), scale.data_ptr(), stats.data_ptr(),
                      rows, 2048, stream):
                raise RuntimeError("Packed gradient kernel launch failed")

    elif row_ce == "packed":
        launch = load_launcher(path)

        def row_gradient(logits, labels, scale, loss):
            stream = torch.cuda.current_stream(logits.device).cuda_stream
            if launch(logits.data_ptr(), labels.data_ptr(), scale.data_ptr(), loss.data_ptr(),
                      logits.data_ptr(), logits.size(0), 256, True, stream):
                raise RuntimeError("Packed vocabulary CE kernel launch failed")
    else:
        row_gradient = original_row_gradient

    sys.argv = [sys.argv[0], *arguments]
    with vocabulary_gradient_scope(row_gradient, use_overlap=overlap):
        train_benchmark()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--packed-vocab-train", action="store_true")
    parser.add_argument("--row-ce", choices=("packed", "online", "exact"), default="packed")
    parser.add_argument("--overlap-vocab", action="store_true")
    parser.add_argument("--rows", nargs="+", type=int, default=(8192, 16384))
    args, extra = parser.parse_known_args()
    if (torch.cuda.device_count() != 1
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a"):
        parser.error("Select one gfx90a GCD")
    if args.packed_vocab_train:
        if args.out is None or "--benchmark" not in extra or "--stream-vocab-head" not in extra:
            parser.error("Packed training requires a streamed training benchmark")
        return train(args.library, [*extra, "--out", str(args.out)], args.row_ce, args.overlap_vocab)
    if extra or args.out is None:
        parser.error("Operator benchmarking requires --out")
    torch.manual_seed(379)
    launch = load_launcher(args.library)
    result = []
    for rows in args.rows:
        result.append(measure(rows, launch))
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

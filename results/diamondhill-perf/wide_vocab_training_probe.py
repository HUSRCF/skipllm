"""Test larger native vocabulary slabs with the held-out evaluator unchanged."""

import argparse
import sys

import torch

import ddp_probe
import native_reader_web_train as trainer
from native_reader_web_vocab import PackedVocabularyCE


def packed_vocabulary(projection_rows, keep_weight_order, keep_input_order, accumulation):
    class WidePackedVocabularyCE(PackedVocabularyCE):
        def advance(self, hidden, weight, labels, chunk, scale, weight_gradient):
            forward_rows = projection_rows or chunk
            if (not hidden.is_cuda or not torch.is_autocast_enabled("cuda")
                    or torch.get_autocast_dtype("cuda") != torch.bfloat16
                    or weight.size(0) != self.vocab or not labels.is_contiguous()
                    or labels.dtype != torch.int64 or forward_rows % chunk):
                return super().advance(hidden, weight, labels, chunk, scale, weight_gradient)
            source, cast_weight = hidden.bfloat16(), weight.bfloat16()
            nll = torch.empty_like(labels, dtype=torch.float32)
            hidden_gradient = torch.empty_like(hidden)
            coefficient = scale / labels.numel()
            slab = torch.empty_strided((min(forward_rows, labels.numel()), self.vocab), (self.stride, 1),
                                       device=hidden.device, dtype=torch.bfloat16)
            weight_rows = chunk if keep_weight_order else forward_rows
            for start in reversed(range(0, labels.numel(), forward_rows)):
                count = min(forward_rows, labels.numel() - start)
                region = slice(start, start + count)
                logits = slab[:count]
                stats = logits.new_empty(2 * count, dtype=torch.float32)
                torch.mm(source[region], cast_weight.T, out=logits)
                self.row_gradient(logits, labels[region], coefficient, nll[region], stats)
                if not keep_input_order:
                    hidden_gradient[region].copy_(logits @ cast_weight)
                for offset in reversed(range(0, count, weight_rows)):
                    local = slice(offset, min(offset + weight_rows, count))
                    rows = slice(start + local.start, start + local.stop)
                    if keep_input_order:
                        hidden_gradient[rows].copy_(logits[local] @ cast_weight)
                    dw = logits[local].T @ source[rows]
                    if weight_gradient is None:
                        weight_gradient = dw.float()
                    elif accumulation == "triton":
                        from vocab_accumulation_probe import accumulate
                        from triton import cdiv

                        n = dw.numel()
                        accumulate[(cdiv(n, 4096),)](weight_gradient, dw, n, 4096, num_warps=4)
                    else:
                        weight_gradient.add_(dw if accumulation == "mixed" else dw.float())
            return nll, hidden_gradient, weight_gradient

    return WidePackedVocabularyCE


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, description=__doc__)
    parser.add_argument("--probe-projection-rows", type=int, choices=(32768, 49152))
    parser.add_argument("--probe-keep-weight-order", action="store_true")
    parser.add_argument("--probe-keep-input-order", action="store_true")
    parser.add_argument("--probe-accumulation", choices=("mixed", "triton"))
    opts, arguments = parser.parse_known_args()
    if "--benchmark" not in arguments or "--packed-vocab-library" not in arguments:
        parser.error("Use the native packed vocabulary training benchmark")
    if opts.probe_keep_input_order and not opts.probe_keep_weight_order:
        parser.error("Both backward GEMMs must retain their original subdivision")
    if opts.probe_projection_rows or opts.probe_accumulation:
        trainer.PackedVocabularyCE = packed_vocabulary(opts.probe_projection_rows, opts.probe_keep_weight_order,
                                                        opts.probe_keep_input_order, opts.probe_accumulation)
    sys.argv = [sys.argv[0], *arguments]
    ddp_probe.main()


if __name__ == "__main__":
    main()

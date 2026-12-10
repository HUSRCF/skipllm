"""Use the matching long-sequence RMSNorm kernel at Qwen decoder norms."""

import torch

from eager_rms import fused_rms


def install_rms(model):
    modules = [m for m in model.modules()
               if type(m).__name__ == "Qwen3_5RMSNorm" and m.weight.shape == (4096,)]
    if len(modules) != 2 * model.full_depth + 1:
        raise ValueError("Expected the input, post-attention and final Qwen3.5-9B RMSNorm modules")
    counts = {}

    def replace(module):
        original = module.forward

        def forward(hidden):
            if (not module.training or hidden.ndim != 3 or hidden.size(0) != 1
                    or hidden.size(1) < 1024 or hidden.dtype != torch.bfloat16 or not hidden.is_contiguous()):
                return original(hidden)
            rows = hidden.size(1)
            counts[rows] = counts.get(rows, 0) + 1
            tile = ("full", 512, 4) if rows >= 2048 else ("full", 2048, 8)
            return fused_rms(hidden, module.weight, module.eps, tile)

        module.forward = forward

    for norm in modules:
        replace(norm)
    return counts

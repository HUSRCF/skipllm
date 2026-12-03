"""Use padded weight storage in FFN forward and replay the dense pullback."""

import argparse
import sys
from unittest.mock import patch

import torch
from torch import nn

from native_reader_wave64_ffn import padded_ffn_forward


def padded_scope():
    original = nn.Linear.forward

    def linear(layer, inputs):
        if ((layer.in_features, layer.out_features) not in ((768, 4096), (2048, 768)) or inputs.ndim != 3
                or inputs.size(0) not in (32, 48) or inputs.size(1) != 1024
                or layer.bias is not None or not torch.is_grad_enabled()
                or not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return original(layer, inputs)
        return padded_ffn_forward(inputs.bfloat16(), layer.weight.bfloat16())

    return patch.object(nn.Linear, "forward", linear)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    _, remaining = parser.parse_known_args()
    if not torch.version.hip or "--benchmark" not in remaining or "--compile-projections" not in remaining:
        parser.error("Use the compiled ROCm benchmark")
    from ddp_probe import main

    sys.argv = [sys.argv[0], *remaining]
    with padded_scope():
        main()

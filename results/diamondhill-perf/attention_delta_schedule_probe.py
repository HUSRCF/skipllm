"""Time alternative exact launches for the standalone attention delta reduction."""

import argparse
import json
from pathlib import Path

import torch

from attention_delta_probe import tensors
from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import make_delta


def measure(library, batch, reverse):
    _, _, _, output, lse, _, _ = tensors(batch, library)
    kwargs = dict(device=output.device, dtype=output.dtype)
    upstream = torch.randn((batch, 1024, 12, 64), **kwargs).transpose(1, 2)
    delta = torch.empty_like(lse)
    control = (32, 4, 0)
    settings = [(rows, waves, order) for rows in (16, 32, 64, 128)
                for waves in (2, 4, 8) for order in range(3)]
    if reverse:
        settings.reverse()

    def run(config):
        rows, waves, order = config
        tiles = 1024 // rows
        grid = ((tiles, batch * 12), (batch * 12, tiles), (12 * tiles, batch))[order]
        return make_delta[grid](output, upstream, delta, 1024, 64, output.stride(), upstream.stride(),
                                rows, order, num_warps=waves)

    def check(config, expected):
        delta.fill_(float("nan"))
        run(config)
        return torch.equal(delta.view(torch.int32), expected.view(torch.int32))

    run(control)
    expected = delta.clone()
    before = time_operator(lambda: run(control))
    results = []
    for config in settings:
        results.append(dict(config=config, exact=check(config, expected), us=time_operator(lambda: run(config))))
    after = time_operator(lambda: run(control))
    upstream[..., ::16] = -0.0
    upstream[..., 1::16] = 0.0
    upstream[..., 2::16] *= 32
    run(control)
    expected.copy_(delta)
    for row in results:
        row["stress_exact"] = check(row["config"], expected)
    return dict(batch=batch, control_us=[before, after], candidates=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one idle ROCm GCD")
    torch.manual_seed(379)
    library = load_library(args.library)
    setup_forward(library)
    results = [measure(library, batch, args.reverse) for batch in (32, 48)]
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

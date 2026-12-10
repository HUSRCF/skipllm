"""Interpret the Triton indexing on tiny CPU inputs whose dot products are exact."""

import json
from pathlib import Path

import torch

from conv_probe import candidate, stock


def main():
    torch.set_num_threads(1)
    torch.manual_seed(829)
    results = []
    for length in (1, 2, 3, 4, 31, 32, 33, 65):
        for channels in (7, 33):
            feature = torch.randint(-8, 9, (1, length, channels)).to(torch.bfloat16) / 16
            weight = torch.randint(-8, 9, (channels, 4)).to(torch.bfloat16) / 8
            for layout in ("projected", "contiguous"):
                x = feature.transpose(1, 2)
                if layout == "contiguous":
                    x = x.contiguous()
                expected = stock(x, weight)
                for order in ("forward", "reverse"):
                    actual = candidate(x, weight, (16, 32, 4), order)
                    assert actual.stride() == (channels * (length + 3), length + 3, 1)
                    assert torch.equal(expected.contiguous().view(torch.int16), actual.view(torch.int16)), (
                        length, channels, layout, order,
                    )
                    results.append(dict(length=length, channels=channels, layout=layout, order=order, exact=True))
    Path("conv-cpu.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

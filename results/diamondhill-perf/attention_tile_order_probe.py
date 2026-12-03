"""Measure causal attention CTA order with identical tile arithmetic."""

import argparse
import json
import math
from pathlib import Path

import torch

import native_reader_aotriton as aot
from gemm_probe import time_operator
from native_reader_wave64_attention import make_delta, packed_dkv, tiled_dq


def probe(batch, library, layout):
    length, width, pairs = 1024, 64, batch * 3

    def sequence_major(heads):
        return torch.randn(batch, length, heads, width, device="cuda", dtype=torch.bfloat16).transpose(1, 2)

    upstream = sequence_major(12)
    if layout == "training":
        # Layout captured at the Inductor attention boundary.
        q, k = (torch.randn(batch, heads, length, width, device="cuda", dtype=torch.bfloat16)
                for heads in (12, 3))
        packed_kv = torch.randn(batch, length, 2, 3, width, device="cuda", dtype=torch.bfloat16)
        v = packed_kv[:, :, 1].transpose(1, 2)
    else:
        q, k, v = sequence_major(12), sequence_major(3), sequence_major(3)
    output, lse = aot.direct_forward(library, q, k, v, .125, sequence_output=True)
    delta = torch.empty_like(lse)
    make_delta[(length // 32, batch * 12)](
        output, upstream, delta, length, width, output.stride(), upstream.stride(), 32, num_warps=4,
    )
    common = q, k, v, upstream, lse, delta
    stride = tuple(tensor.stride() for tensor in (q, k, v, upstream))
    scale = math.log2(math.e)
    options = dict(num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1)

    def query(gradients, group, reverse):
        (dq,) = gradients
        tiled_dq[(length // 16, pairs)](
            *common, dq, length, width, scale, *stride, dq.stride(), 64, 32,
            True, True, pair_group=group, reverse_tiles=reverse, waves_per_eu=3, **options,
        )

    def key_value(gradients, group, reverse):
        dk, dv = gradients
        packed_dkv[(length // 32, pairs)](
            *common, dk, dv, None, length, width, scale, *stride, dk.stride(), dv.stride(),
            64, 32, False, True, pair_group=group, reverse_tiles=reverse, waves_per_eu=2, **options,
        )

    record = dict(batch=batch, layout=layout, strides=[list(s) for s in stride], directions={})
    for name, operator, inputs in (("dq", query, (q,)), ("dkv", key_value, (k, v))):
        baseline, candidate = (tuple(torch.empty_like(value) for value in inputs) for _ in range(2))
        operator(baseline, 1, False)
        readings = []
        for group in (1, 2, 4, 8, 16, pairs):
            for reverse in (False, True):
                operator(candidate, group, reverse)
                if not all(torch.equal(left, right) for left, right in zip(baseline, candidate, strict=True)):
                    raise ValueError(f"{name} changes a gradient at group={group}, reverse={reverse}")
                readings.append(dict(pair_group=group, reverse_tiles=reverse,
                                     us=time_operator(lambda: operator(candidate, group, reverse))))
        replay = time_operator(lambda: operator(baseline, 1, False))
        report = dict(configurations=readings, baseline_repeat_us=replay)
        record["directions"][name] = report
        print(json.dumps(dict(batch=batch, direction=name, **report)), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--batch", type=int, nargs="+", choices=(32, 48), default=(48, 32))
    parser.add_argument("--layout", choices=("sequence", "training"), default="sequence")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    library = aot.load_library(args.library)
    aot.setup_forward(library)
    args.out.write_text(json.dumps([probe(batch, library, args.layout) for batch in args.batch], indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Measure overlapping KV gradients with the complete query projection pullback."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv, split_query
from shared_scores_attention_probe import build_tensors


def measure(library, batch):
    query, key, value, upstream, output, lse = build_tensors(library, batch)
    rows, width = batch * 1024, 768
    hidden = torch.randn((rows, width), device=query.device, dtype=query.dtype)
    weight = torch.randn((width, width), device=query.device, dtype=query.dtype) * .02
    frequencies = 10000 ** (-torch.arange(32, device=query.device, dtype=torch.float32) / 32)
    phase = torch.arange(1024, device=query.device, dtype=torch.float32)[:, None] * frequencies
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    strides = tuple(tensor.stride() for tensor in (query, key, value, upstream))
    primary = torch.cuda.current_stream(query.device)

    def operation(side, mode):
        delta = torch.empty_like(lse)
        dq = query.new_empty((batch, 1024, 12, 64)).transpose(1, 2)
        dk, dv = torch.empty_like(key), torch.empty_like(value)
        make_delta[(32, batch * 12)](output, upstream, delta, 1024, 64, output.stride(), upstream.stride(),
                                     32, num_warps=4)
        common = query, key, value, upstream, lse, delta

        def key_value_gradients():
            serial_heads_dkv[(32, batch * 3)](
                *common, dk, dv, *strides, dk.stride(), dv.stride(), *SERIAL_KV_SCHEDULE[batch],
                num_warps=2, num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2,
            )

        if side is not None:
            side.wait_stream(primary)
            with torch.cuda.stream(side):
                key_value_gradients()
        split_query[(32, batch * 3)](
            *common, dq, cos, sin, *strides, dq.stride(), 128, 32, 16, 1,
            num_warps=4, num_stages=1, matrix_instr_nonkdim=32, kpack=1, waves_per_eu=3,
        )
        if side is None:
            key_value_gradients()
        elif mode == "attention":
            primary.wait_stream(side)
        d_projected = dq.transpose(1, 2).reshape(rows, width)
        d_hidden = d_projected @ weight
        d_weight = d_projected.T @ hidden
        if mode == "query-pullback" and side is not None:
            primary.wait_stream(side)
        return dq, dk, dv, d_hidden, d_weight

    def baseline():
        return operation(None, "serial")

    before = time_operator(baseline)
    expected = baseline()
    results = []
    for priority in (0, -1):
        side = torch.cuda.Stream(device=query.device, priority=priority)
        for mode in ("attention", "query-pullback"):
            actual = operation(side, mode)
            exact = [torch.equal(x.view(torch.int16), y.view(torch.int16))
                     for x, y in zip(actual, expected, strict=True)]
            if not all(exact):
                raise RuntimeError(f"{batch} rows, {mode}, priority {priority} changes the pullback")
            results.append(dict(mode=mode, priority=priority, bitwise_equal=exact,
                                us=time_operator(lambda: operation(side, mode))))
    return dict(batch=batch, baseline_us=[before, time_operator(baseline)], candidates=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    library = load_library(args.library)
    setup_forward(library)
    results = []
    for batch in (32, 48):
        result = measure(library, batch)
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

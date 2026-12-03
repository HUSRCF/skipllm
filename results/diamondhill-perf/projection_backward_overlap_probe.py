"""Measure independent projection dX and dW on one versus two streams of one GCD."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator


def measure(rows, width, outputs, side):
    hidden = torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(outputs, width, device="cuda", dtype=hidden.dtype)
    upstream = torch.randn(rows, outputs, device="cuda", dtype=hidden.dtype)
    dx = torch.empty_like(hidden)
    dw = torch.empty_like(weight)
    primary = torch.cuda.current_stream()

    def serial(pointwise):
        torch.mm(upstream, weight, out=dx)
        if pointwise:
            dx.add_(hidden)
        torch.mm(upstream.T, hidden, out=dw)

    def parallel(pointwise):
        side.wait_stream(primary)
        with torch.cuda.stream(side):
            torch.mm(upstream.T, hidden, out=dw)
        torch.mm(upstream, weight, out=dx)
        if pointwise:
            dx.add_(hidden)
        primary.wait_stream(side)

    records = []
    for pointwise in (False, True):
        serial(pointwise)
        expected = dx.clone(), dw.clone()
        parallel(pointwise)
        exact = torch.equal(dx, expected[0]) and torch.equal(dw, expected[1])
        if not exact:
            raise ValueError("Stream scheduling changed a projection gradient")
        records.append(dict(add_residual=pointwise, exact_gradients=exact,
                            serial_us=time_operator(lambda: serial(pointwise)),
                            parallel_us=time_operator(lambda: parallel(pointwise))))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(args.table)):
        raise ValueError(f"Cannot load {args.table}")
    side = torch.cuda.Stream()
    rows = []
    for tokens in (32768, 49152):
        for name, width, output in (("q-or-out", 768, 768), ("kv", 768, 384),
                                     ("gate-up", 768, 4096), ("down", 2048, 768)):
            outcome = dict(shape=name, tokens=tokens, measurements=measure(tokens, width, output, side))
            rows.append(outcome)
            print(json.dumps(outcome, allow_nan=False), flush=True)
    args.out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

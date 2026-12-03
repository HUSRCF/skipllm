"""Bound the gains of deferring and batching Native Reader weight gradients."""

import argparse
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from native_reader_training_bench import configure_tunable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tuning", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.version.hip or not args.tuning.is_file():
        raise RuntimeError("Select one ROCm GCD and a read-only tuning table")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    configure_tunable(args)
    records = []
    for name, count, width, outputs in (("query", 18, 768, 768), ("gate-up", 8, 768, 4096),
                                         ("down", 8, 2048, 768)):
        shape = (count, 32768)
        inputs = torch.randn((*shape, width), device="cuda", dtype=torch.bfloat16)
        grads = torch.randn((*shape, outputs), device="cuda", dtype=torch.bfloat16) * 0.01
        slices = tuple(zip(grads.unbind(), inputs.unbind(), strict=True))

        def serial():
            return tuple(grad.T @ value for grad, value in slices)

        def stacked():
            return torch.bmm(grads.transpose(1, 2), inputs)

        def pack_then_compute():
            left, right = (torch.stack(parts) for parts in zip(*slices, strict=True))
            return torch.bmm(left.transpose(1, 2), right)

        reference, candidate = torch.stack(serial()).float(), stacked().float()
        error = float((reference - candidate).norm() / reference.norm())
        if not error < 0.015:
            raise ValueError(f"{name} batched dW relative L2 {error}")
        del reference, candidate
        row = dict(projection=name, batches=count, rows=32768, width=width, outputs=outputs,
                   serial_us=time_operator(serial), strided_batched_us=time_operator(stacked),
                   pack_and_batched_us=time_operator(pack_then_compute), relative_l2=error)
        records.append(row)
        print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

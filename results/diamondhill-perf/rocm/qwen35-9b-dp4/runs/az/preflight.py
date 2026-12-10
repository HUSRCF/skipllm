"""Check every scheduled tail shape on HIP 0–3 against the actual GEMM path."""

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch.cuda import tunable

from math_vocab import TILE
from vocab_accumulate import VOCAB, WIDTH, compare, fused, measures


BASE = Path("/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206")
RUN = Path(__file__).resolve().parent


def worker(part, rows):
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(True)
    tunable.tuning_enable(False)
    assert tunable.read_file(str(BASE / "dp4-sft-gemm-20261206i/scan/tuned.csv"))
    opts = dict(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(419)
    hidden = torch.randn((128, WIDTH), **opts)
    gradients = torch.randn((128, VOCAB), **opts) * 0.005
    base = torch.randn((VOCAB, WIDTH), **opts) * 0.1
    expected = torch.empty_like(base)
    candidate = torch.empty_like(base)
    partial = torch.empty_like(base)

    def check(expected, candidate):
        count = torch.zeros((), device="cuda", dtype=torch.int64)
        for a, b in zip(expected.split(16384), candidate.split(16384), strict=True):
            count.add_(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
        return count.item()

    results = []
    for size in rows:
        dy, h = gradients[:size], hidden[:size]

        def standard():
            torch.mm(dy.T, h, out=partial)
            expected.add_(partial)

        expected.copy_(base)
        candidate.copy_(base)
        standard()
        kernel = fused(dy, h, candidate, TILE)
        different = check(expected, candidate)
        entry = dict(rows=size, bits_different=different, spilled_registers=kernel.n_spills,
                     elements=expected.numel())
        if different:
            entry["parity"] = compare(expected, candidate)
        else:
            entry["stock"] = measures(standard, repeats=5, warmup=1)
            entry["fused"] = measures(lambda: fused(dy, h, candidate, TILE), repeats=5, warmup=1)
        results.append(entry)
        (RUN / f"tail-{part}.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(entry), flush=True)


def main():
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]), [int(value) for value in sys.argv[2:]])
        return
    counts = json.loads((RUN / "schedule.json").read_text())["chunks"]
    sizes = sorted(map(int, counts), key=lambda size: (counts[str(size)], size), reverse=True)
    lease_group = importlib.import_module("run-diamondhill").lease_group
    group = (0, 1, 2, 3)
    with lease_group(group), ExitStack() as files:
        processes = []
        for part, device in enumerate(group):
            if not sizes[part::4]:
                continue
            environment = {name: value for name, value in os.environ.items()
                           if name not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            environment["ROCR_VISIBLE_DEVICES"] = str(device)
            argv = [sys.executable, "-u", __file__, str(part), *map(str, sizes[part::4])]
            log = files.enter_context((RUN / f"tail-{part}.log").open("w"))
            processes.append(subprocess.Popen(argv, env=environment, stdout=log, stderr=subprocess.STDOUT))
        statuses = [process.wait() for process in processes]
    if any(statuses):
        raise SystemExit(f"Shape test failed: {statuses}")
    results = [row for part in range(len(processes))
               for row in json.loads((RUN / f"tail-{part}.json").read_text())]
    assert {row["rows"] for row in results} == set(sizes)
    eligible = sorted(row["rows"] for row in results if row["bits_different"] == 0
                      and row["spilled_registers"] == 0
                      and row["fused"]["median_ms"] < row["stock"]["median_ms"])
    (RUN / "fast-sizes.json").write_text(json.dumps(eligible) + "\n")
    print(f"{len(eligible)} of {len(sizes)} shapes exactly match BF16 and run faster.")


if __name__ == "__main__":
    main()

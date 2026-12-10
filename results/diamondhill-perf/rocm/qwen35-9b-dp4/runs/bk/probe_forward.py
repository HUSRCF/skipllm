"""Compare grouped BF16 vocabulary projection with the current Qwen3.5-9B linear calls."""

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
from torch.cuda import tunable
from torch.nn.functional import linear


RUN = Path(__file__).resolve().parent
TABLE = (Path("/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206")
         / "dp4-sft-gemm-20261206i/scan/tuned.csv")
VOCABULARY, WIDTH, ROWS = 248_320, 4096, 128


def paired_forward(features, weight):
    joined = torch.stack(features)
    return torch.bmm(joined, weight.T.expand(len(features), -1, -1))


def errors(reference, candidate):
    different = torch.zeros((), device="cuda", dtype=torch.int64)
    squared = torch.zeros((), device="cuda", dtype=torch.float64)
    target = torch.zeros_like(squared)
    worst = torch.zeros((), device="cuda", dtype=torch.float32)
    for a, b in zip(reference.flatten(0, 1).split(16), candidate.flatten(0, 1).split(16), strict=True):
        different.add_((a.view(torch.int16) != b.view(torch.int16)).count_nonzero())
        delta = a.float() - b.float()
        squared.add_(delta.square().sum(dtype=torch.float64))
        target.add_(a.float().square().sum(dtype=torch.float64))
        torch.maximum(worst, delta.abs().amax(), out=worst)
    return dict(different=different.item(), elements=reference.numel(),
                relative_l2=(squared / target).sqrt().item(), max_abs=worst.item())


def measure(fn, times=9):
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
             for _ in range(times)]
    for begin, end in pairs:
        begin.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b) for a, b in pairs]


def worker(rank):
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(True)
    tunable.tuning_enable(False)
    assert tunable.read_file(str(TABLE)) and tunable.get_results()
    torch.manual_seed(3847 + rank)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((VOCABULARY, WIDTH), **opts) * .02
    rows = []
    for group, scale in ((2, 1.0), (2, 0.04), (3, 1.0), (4, 1.0)):
        parts = [torch.randn((ROWS, WIDTH), **opts) * (scale * (index + 1)) for index in range(group)]

        def standard():
            return tuple(linear(part, weight) for part in parts)

        def batched():
            return paired_forward(parts, weight)

        def wide():
            return linear(torch.cat(parts), weight).view(group, ROWS, VOCABULARY)

        reference = torch.stack(standard())
        checks = {}
        for name, candidate in (("bmm", batched), ("wide_linear", wide)):
            check = errors(reference, candidate())
            samples = [measure(standard), measure(candidate), measure(candidate), measure(standard)]
            check["separate_ms"] = median(samples[0] + samples[3])
            check["candidate_ms"] = median(samples[1] + samples[2])
            checks[name] = check
        report = dict(rank=rank, group=group, scale=scale, **checks)
        rows.append(report)
        (RUN / f"forward-{rank}.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(report), flush=True)


def main():
    if len(sys.argv) == 2:
        worker(int(sys.argv[1]))
        return
    devices = (0, 1, 2, 3)
    reserve = importlib.import_module("run-diamondhill").lease_group
    with reserve(devices), ExitStack() as outputs:
        jobs = []
        for device in devices:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(device)
            log = outputs.enter_context((RUN / f"forward-{device}.log").open("w"))
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(device)],
                                         env=env, stdout=log, stderr=subprocess.STDOUT))
        statuses = [job.wait() for job in jobs]
    if any(statuses):
        raise SystemExit(f"Vocabulary forward screen failed: {statuses}")


if __name__ == "__main__":
    main()

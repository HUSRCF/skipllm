"""Verify torch.bmm with allocated outputs on realistic BF16 dlogits."""

from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import torch
from torch.nn import functional as F
from torch.cuda import tunable

from grouped_replay_dx import pair_dx
from probe_dx import TABLE, VOCABULARY, WIDTH, ROWS, measure, parity


RUN = Path(__file__).resolve().parent


def worker(rank):
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(True)
    tunable.tuning_enable(False)
    assert tunable.read_file(str(TABLE))
    torch.manual_seed(9047 + rank)
    options = dict(dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((VOCABULARY, WIDTH), **options) * .02

    def supervised(scale):
        logits = (torch.randn((ROWS, VOCABULARY), **options) * scale).requires_grad_()
        gold = torch.randint(VOCABULARY, (ROWS,), device="cuda")
        loss = F.cross_entropy(logits.float(), gold, reduction="sum")
        return torch.autograd.grad(loss, logits)[0]

    results = []
    for left, right in [(supervised(0.5), supervised(2.0)), (supervised(6.0), supervised(1.0)),
                        tuple(torch.randn((ROWS, VOCABULARY), **options) * .004 for _ in range(2))]:
        def separate():
            return left @ weight, right @ weight

        def paired():
            return pair_dx(left, right, weight)

        expected = torch.stack(separate())
        check = parity(paired(), expected)
        times = [measure(separate), measure(paired), measure(paired), measure(separate)]
        results.append(dict(parity=check, separate_ms=median(times[0] + times[3]),
                            paired_ms=median(times[1] + times[2])))
    (RUN / f"confirm-{rank}.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results), flush=True)


def main():
    if len(sys.argv) == 2:
        worker(int(sys.argv[1]))
        return
    devices = (0, 1, 2, 3)
    reserve = importlib.import_module("run-diamondhill").lease_group
    with reserve(devices), ExitStack() as outputs:
        jobs = []
        for rank in devices:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(rank)
            log = outputs.enter_context((RUN / f"confirm-{rank}.log").open("w"))
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(rank)],
                                         env=env, stdout=log, stderr=subprocess.STDOUT))
        statuses = [job.wait() for job in jobs]
    if any(statuses):
        raise SystemExit(f"Grouped dX confirmation failed: {statuses}")
    cases = [row for rank in devices for row in json.loads((RUN / f"confirm-{rank}.json").read_text())]
    if all(row["parity"]["different"] == 0 for row in cases):
        (RUN / "exact-bmm").write_text("1\n")


if __name__ == "__main__":
    main()

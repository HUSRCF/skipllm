"""Compare grouped Qwen3.5-9B vocabulary dX against the production 128-row GEMM."""

import ctypes as ct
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


RUN = Path(__file__).resolve().parent
ROOT = Path("/media/PM4500/skipllm")
TABLE = ROOT / "results/qwen35-9b-native-probe-20261206/dp4-sft-gemm-20261206i/scan/tuned.csv"
LIBRARY = ROOT / "diamondhill-perf/runs/parity-lt-runtime-tuning/libtune.so"
VOCABULARY, WIDTH, ROWS = 248_320, 4096, 128


class Trial(ct.Structure):
    _fields_ = [("algorithm", ct.c_int), ("microseconds", ct.c_float), ("workspace", ct.c_uint64)]


class Lt:
    def __init__(self, features, weights, output):
        library = ct.CDLL(str(LIBRARY))
        self.scan, self.replay = library.scan_vocab_gemm, library.replay_vocab_gemm
        specification = [ct.c_int] * 8 + [ct.c_void_p] * 4
        specification += [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.c_int]
        for fn in (self.scan, self.replay):
            fn.argtypes = specification
            fn.restype = ct.c_int
        self.features = features
        self.weights = weights
        self.output = output
        self.workspace = torch.empty(64 * 1024**2, dtype=torch.uint8, device="cuda")

    def args(self):
        return (WIDTH, self.features.size(0), VOCABULARY, 0, 0, WIDTH, VOCABULARY, WIDTH,
                self.weights.data_ptr(), self.features.data_ptr(), self.output.data_ptr(),
                self.workspace.data_ptr(), self.workspace.numel(), torch.cuda.current_stream().cuda_stream)

    def all_trials(self):
        records = (Trial * 96)()
        count = self.scan(*self.args(), records, -len(records))
        if count <= 0:
            raise RuntimeError(f"hipBLASLt grouped-dX scan returned {count}")
        return sorted([dict(index=row.algorithm, us=row.microseconds, workspace=row.workspace)
                       for row in records[:count]], key=lambda row: row["us"])

    def pick(self, index):
        record = Trial()
        if self.replay(*self.args(), ct.byref(record), index) != 1:
            return None
        return dict(index=index, us=record.microseconds, workspace=record.workspace)


def parity(actual, reference):
    assert torch.isfinite(actual).all()
    difference = actual.float() - reference.float()
    return dict(different=int(torch.count_nonzero(actual.view(torch.int16) != reference.view(torch.int16))),
                elements=actual.numel(), relative_l2=float(difference.norm() / reference.float().norm()),
                max_abs=float(difference.abs().amax()))


def measure(fn, samples=9):
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(samples)]
    for start, stop in events:
        start.record()
        fn()
        stop.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(stop) for start, stop in events]


def worker(rank, group):
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(True)
    tunable.tuning_enable(False)
    assert tunable.read_file(str(TABLE)) and tunable.get_results()
    opts = dict(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(2797 + rank)
    weight = torch.randn((VOCABULARY, WIDTH), **opts) * .02
    inputs = [torch.randn((ROWS, VOCABULARY), **opts) * (0.002 + index / 1000) for index in range(group)]
    joined = torch.cat(inputs)
    output = torch.empty((group * ROWS, WIDTH), **opts)
    reference = torch.empty_like(output)

    def single():
        for source, target in zip(inputs, reference.split(ROWS), strict=True):
            torch.mm(source, weight, out=target)

    def wide():
        torch.mm(joined, weight, out=output)

    def wide_with_pack():
        torch.mm(torch.cat(inputs), weight, out=output)

    def batched():
        torch.bmm(joined.view(group, ROWS, VOCABULARY), weight.expand(group, -1, -1),
                  out=output.view(group, ROWS, WIDTH))

    def batched_with_pack():
        torch.bmm(torch.cat(inputs).view(group, ROWS, VOCABULARY), weight.expand(group, -1, -1),
                  out=output.view(group, ROWS, WIDTH))

    def torch_entry(fn, with_pack):
        fn()
        output_check = parity(output, reference)
        times = [measure(single), measure(fn), measure(with_pack), measure(single)]
        return dict(parity=output_check, reference_ms=median(times[0] + times[3]),
                    matmul_ms=median(times[1]), packed_ms=median(times[2]))

    single()
    entry = dict(rank=rank, group=group, torch_2d=torch_entry(wide, wide_with_pack),
                 torch_3d=torch_entry(batched, batched_with_pack))
    (RUN / f"dx-{rank}.json").write_text(json.dumps(entry, indent=2) + "\n")
    print(json.dumps(entry), flush=True)

    lt = Lt(joined, weight, output)
    scans = lt.all_trials()
    replays = []
    for choice in scans[:48]:
        row = lt.pick(choice["index"])
        if row is not None:
            row["parity"] = parity(output, reference)
            replays.append(row)
    entry["lt"] = dict(scanned=len(scans), rerun=replays,
                       exact=[row for row in replays if row["parity"]["different"] == 0])
    (RUN / f"dx-{rank}.json").write_text(json.dumps(entry, indent=2) + "\n")
    print(json.dumps(dict(rank=rank, group=group, fastest={**min(replays, key=lambda x: x["us"])},
                          exact=len(entry["lt"]["exact"]))), flush=True)


def main():
    if len(sys.argv) == 3:
        worker(*map(int, sys.argv[1:]))
        return
    devices = (0, 1, 2, 3)
    lease = importlib.import_module("run-diamondhill").lease_group
    with lease(devices), ExitStack() as outputs:
        jobs = []
        for rank, group in enumerate((2, 3, 4, 2)):
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(rank)
            log = outputs.enter_context((RUN / f"dx-{rank}.log").open("w"))
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(rank), str(group)],
                                         env=env, stdout=log, stderr=subprocess.STDOUT))
        statuses = [job.wait() for job in jobs]
    if any(statuses):
        raise SystemExit(f"Vocabulary input-gradient probes failed: {statuses}")


if __name__ == "__main__":
    main()

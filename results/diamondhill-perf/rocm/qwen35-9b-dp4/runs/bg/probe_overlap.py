"""Measure paired replay dW and dX with the training BLAS table."""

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

from qwen_replay_vocab import VOCABULARY, WIDTH, _accumulate_weight_gradient, _accumulate_weight_pair
from replay_weight_stream import ReplayWeightStream


RUN = Path(__file__).resolve().parent
TABLE = (Path("/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206") /
         "dp4-sft-gemm-20261206i/scan/tuned.csv")
CHUNKS = 16


def worker(rank):
    assert torch.version.hip and torch.cuda.device_count() == 1
    torch.backends.cuda.preferred_blas_library("cublaslt")
    tunable.enable(True)
    tunable.tuning_enable(False)
    assert tunable.read_file(str(TABLE)) and tunable.get_results()
    device = torch.device("cuda")
    opts = dict(device=device, dtype=torch.bfloat16)
    torch.manual_seed(2183 + rank)
    weight = torch.randn((VOCABULARY, WIDTH), **opts) * 0.02
    panels = [(torch.randn((128, VOCABULARY), **opts) * 0.005,
               torch.randn((128, WIDTH), **opts)) for _ in range(CHUNKS)]

    def backward(queue, *, copy_input):
        dw, pending = None, None
        dxs = []
        for dy, hidden in panels:
            upstream = dy.clone() if copy_input else dy
            if dw is None:
                dw = upstream.T @ hidden
            elif pending is None:
                pending = upstream, hidden
            else:
                dispatch = _accumulate_weight_pair if queue is None else queue.enqueue
                dispatch(*pending, upstream, hidden, dw)
                pending = None
            dxs.append(upstream @ weight)
        if queue is not None:
            queue.finish()
        if pending is not None:
            _accumulate_weight_gradient(*pending, dw)
        return dw, dxs

    def exact(expected, actual):
        dw0, xs0 = expected
        dw1, xs1 = actual
        assert all(torch.equal(x.view(torch.int16), y.view(torch.int16))
                   for x, y in zip(dw0.split(16384), dw1.split(16384), strict=True))
        assert all(torch.equal(x.view(torch.int16), y.view(torch.int16)) for x, y in zip(xs0, xs1, strict=True))

    def measure(queue, dynamic, count):
        ticks = []
        for _ in range(count):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            result = backward(queue, copy_input=dynamic)
            stop.record()
            torch.cuda.synchronize()
            ticks.append(dict(ms=start.elapsed_time(stop),
                              peak_additional_bytes=torch.cuda.max_memory_allocated() - before))
            del result
        return ticks

    stats = []
    for dynamic in (False, True):
        reference = backward(None, copy_input=dynamic)
        for depth in (1, 2, 4):
            queue = ReplayWeightStream(device, depth)
            exact(reference, backward(queue, copy_input=dynamic))
            assert queue.calls == 7
            measure(None, dynamic, 1)
            measure(queue, dynamic, 1)
            samples = [measure(None, dynamic, 5), measure(queue, dynamic, 5),
                       measure(queue, dynamic, 5), measure(None, dynamic, 5)]
            stock, candidate = samples[0] + samples[3], samples[1] + samples[2]
            row = dict(depth=depth, cloned_upstream=dynamic, bitwise_equal=True, head_elements=weight.numel(),
                       single_ms=median(item["ms"] for item in stock),
                       overlap_ms=median(item["ms"] for item in candidate),
                       single_peak_additional_bytes=max(item["peak_additional_bytes"] for item in stock),
                       overlap_peak_additional_bytes=max(item["peak_additional_bytes"] for item in candidate),
                       timings={"single": stock, "overlap": candidate})
            row["speed_ratio"] = row["single_ms"] / row["overlap_ms"]
            stats.append(row)
            print(json.dumps({key: value for key, value in row.items() if key != "timings"}), flush=True)
            (RUN / f"overlap-{rank}.json").write_text(json.dumps(stats, indent=2) + "\n")
        del reference


def main():
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]))
        return
    devices = (0, 1, 2, 3)
    lease = importlib.import_module("run-diamondhill").lease_group
    with lease(devices), ExitStack() as outputs:
        jobs = []
        for device in devices:
            env = {key: value for key, value in os.environ.items()
                   if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
            env["ROCR_VISIBLE_DEVICES"] = str(device)
            log = outputs.enter_context((RUN / f"overlap-{device}.log").open("w"))
            jobs.append(subprocess.Popen([sys.executable, "-u", __file__, str(device)],
                                         env=env, stdout=log, stderr=subprocess.STDOUT))
        statuses = [job.wait() for job in jobs]
    if any(statuses):
        raise SystemExit(f"Replay overlap probe failed: {statuses}")


if __name__ == "__main__":
    main()

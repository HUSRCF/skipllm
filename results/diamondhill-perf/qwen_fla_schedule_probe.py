"""Replay the retained Qwen FLA chunk with alternate gfx90a launch schedules."""

import argparse
from contextlib import ExitStack, contextmanager
from copy import copy
import importlib
from itertools import product
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.autotuner import Autotuner
from triton.runtime.errors import OutOfResources

from gemm_probe import time_operator
from qwen_fla_chunk_probe import call, compare, inputs
from qwen_fla_retain_probe import make_variant


OPERATORS = {
    "output": ("common.chunk_o", "chunk_fwd_kernel_o"),
    "value_grad": ("common.chunk_o", "chunk_bwd_kernel_dv_local"),
    "qkwg_grad": ("common.chunk_o", "chunk_bwd_kernel_dqkwg"),
    "state": ("common.chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"),
    "state_grad": ("common.chunk_delta_h", "chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64"),
    "solve": ("gated_delta_rule.chunk_fwd", "chunk_gated_delta_rule_fwd_kkt_solve_kernel"),
    "wy_grad": ("gated_delta_rule.wy_fast", "prepare_wy_repr_bwd_kernel"),
}


def get_tuner(module, name):
    kernel = getattr(importlib.import_module(f"fla.ops.{module}"), name)
    while not isinstance(kernel, Autotuner) and hasattr(kernel, "fn"):
        kernel = kernel.fn
    if not isinstance(kernel, Autotuner):
        raise TypeError(f"No Triton autotuner for {name}")
    return kernel


@contextmanager
def fixed_schedule(tuner, config):
    with patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", {}):
        yield


def schedule_record(config):
    return {"tile": config.kwargs, "warps": config.num_warps, "stages": config.num_stages}


def measure(tuner, compute, reference, retain):
    base = tuner.best_config
    before = time_operator(compute)
    candidates = []
    for warps, stages in product((2, 4, 8), (1, 2, 3)):
        if warps == base.num_warps and stages == base.num_stages:
            continue
        candidate = copy(base)
        candidate.num_warps, candidate.num_stages = warps, stages
        row = schedule_record(candidate)
        try:
            with fixed_schedule(tuner, candidate):
                actual = compute()
                row["exact"] = all(torch.equal(a, b) for a, b in zip(actual, reference, strict=True))
                if not row["exact"]:
                    row["relative_l2"] = compare(actual, reference)
                row["us"] = time_operator(compute)
        except (CompilationError, OutOfResources) as error:
            row["error"] = str(error)
        candidates.append(row)
        if row.get("exact") and row["us"] < retain[0]:
            retain[:] = row["us"], candidate
    return {"baseline": schedule_record(base), "baseline_us": [before, time_operator(compute)],
            "candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(8, 24), default=8)
    parser.add_argument("--operators", nargs="+", choices=tuple(OPERATORS), default=tuple(OPERATORS))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or os.getenv("FLA_CACHE_MODE", "disabled") != "disabled":
        parser.error("Select one ROCm GCD with the FLA file cache disabled")
    source = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    tuners = {label: get_tuner(*OPERATORS[label]) for label in args.operators}
    report = {"batch": args.batch, "context": 512, "heads": 16, "head_dim": 128, "operators": {}}
    with tempfile.TemporaryDirectory(prefix="qwen-fla-schedule-") as directory:
        retained = make_variant(Path(source.__file__).read_text(), Path(directory) / "chunk_retained.py")
        data, gradient = inputs(args.batch, 512, 379)

        def compute():
            return call(data, gradient, 64, False, False, operation=retained)

        reference = compute()
        selected = {}
        for label, tuner in tuners.items():
            choice = [float("inf"), None]
            entry = measure(tuner, compute, reference, choice)
            report["operators"][label] = entry
            if choice[0] < min(entry["baseline_us"]) * .995:
                selected[label] = choice[1]
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(label, json.dumps(entry, allow_nan=False), flush=True)
        if selected:
            baseline_us = time_operator(compute)
            fixtures = []
            for batch, seed in ((args.batch, 379), (args.batch, 211), (args.batch // 2, 147)):
                data, gradient = inputs(batch, 512, seed)
                fixtures.append((batch, seed, data, gradient, compute()))
            with ExitStack() as stack:
                for label, config in selected.items():
                    stack.enter_context(fixed_schedule(tuners[label], config))
                checks = []
                for batch, seed, data, gradient, expected in fixtures:
                    actual = compute()
                    checks.append({"batch": batch, "seed": seed, "relative_l2": compare(actual, expected),
                                   "exact": all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))})
                data, gradient = inputs(args.batch, 512, 379)
                adjusted_us = time_operator(compute)
            data, gradient = inputs(args.batch, 512, 379)
            report["combined"] = {"schedules": {label: schedule_record(config) for label, config in selected.items()},
                                  "baseline_us": [baseline_us, time_operator(compute)],
                                  "selected_us": adjusted_us, "checks": checks}
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

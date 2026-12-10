"""Reserve HIP 0–3 and test one disjoint set of tiles per GCD."""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from contextlib import ExitStack

base = Path("/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206")
table = base / "dp4-sft-gemm-20261206i/scan/tuned.csv"
run = Path(__file__).resolve().parent
wide = os.environ.get("WIDE_TILE_SWEEP") == "1"
group = (0, 1, 2, 3)
lease_group = importlib.import_module("run-diamondhill").lease_group

with lease_group(group), ExitStack() as files:
    processes = {}
    for part, device in enumerate(group):
        environment = {
            name: value for name, value in os.environ.items()
            if name not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")
        }
        environment.update(ROCR_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS="1")
        argv = [sys.executable, "-u", str(run / "vocab_accumulate.py"),
                "--part", str(part), "--out", str(run / f"part-{part}.json"),
                "--table", str(table)]
        if wide:
            argv.append("--wide")
        log = files.enter_context((run / f"part-{part}.log").open("w"))
        processes[part] = subprocess.Popen(argv, env=environment, stdout=log, stderr=subprocess.STDOUT)
    result = {part: process.wait() for part, process in processes.items()}
(run / "progress.json").write_text(json.dumps(result, indent=2) + "\n")
if any(result.values()):
    raise SystemExit(1)

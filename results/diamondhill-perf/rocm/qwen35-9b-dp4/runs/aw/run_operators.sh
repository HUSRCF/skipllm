#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-operators' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
/home/pc/anaconda3/envs/gemma4-cpu/bin/python -u - <<'PY'
from contextlib import ExitStack
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

group = (0, 1, 2, 3)
lease_group = importlib.import_module("run-diamondhill").lease_group
with lease_group(group), ExitStack() as logs:
    jobs = {}
    for hip in group:
        env = {k:v for k,v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
        env["ROCR_VISIBLE_DEVICES"] = str(hip)
        argv = [sys.executable, "-u", "probe_swiglu.py", "--part", str(hip), "--out", f"part-{hip}.json"]
        log = logs.enter_context(Path(f"part-{hip}.log").open("w"))
        jobs[hip] = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
    result = {hip: job.wait() for hip, job in jobs.items()}
Path("progress.json").write_text(json.dumps(result, indent=2) + "\n")
if any(result.values()):
    raise SystemExit(1)
PY

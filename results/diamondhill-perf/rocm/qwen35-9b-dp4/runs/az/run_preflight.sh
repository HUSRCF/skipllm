#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-preflight' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
"$python_bin" -u audit_math_shapes.py
"$python_bin" -u preflight.py

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-kernels' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
"$python_bin" check_order.py
"$python_bin" -u probe_kernels.py

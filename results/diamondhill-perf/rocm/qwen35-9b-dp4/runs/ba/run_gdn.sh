#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-gdn' EXIT
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$PWD/fla-private:$PWD:$base/code:$root/diamondhill-perf/code:$root/qwen35-reader-pilot/deps/fla-0.6.0:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
"$python_bin" -u probe_gdn.py

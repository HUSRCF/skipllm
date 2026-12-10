#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-single-audit' EXIT
while [[ ! -f overall-production ]]; do
    [[ -e "/proc/$(cat production.pid)" ]] || exit 1
    sleep 6
done
test "$(cat overall-production)" = 0
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
/home/pc/anaconda3/envs/gemma4-cpu/bin/python -u probe_single.py

#!/usr/bin/env bash
set -euo pipefail
trap 'status=$?; printf "%s\n" "$status" > overall-rounding' EXIT
while [[ ! -f overall-trace ]]; do [[ -d /proc/$(cat trace.pid) ]] || exit 1; sleep 5; done
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root" OMP_NUM_THREADS=1
/home/pc/anaconda3/envs/gemma4-cpu/bin/python -u conv_rounding.py

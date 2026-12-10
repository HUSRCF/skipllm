#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-exact' EXIT
while [[ ! -f event-profile/overall-events ]]; do
    [[ -d /proc/$(cat event-profile/events.pid) ]] || exit 1
    sleep 4
done
root=/media/PM4500/skipllm
base=$root/results/qwen35-9b-native-probe-20261206
export PYTHONPATH="$PWD:$base/code:$root/diamondhill-perf/code:$root" OMP_NUM_THREADS=1
/home/pc/anaconda3/envs/gemma4-cpu/bin/python -u conv_exact.py

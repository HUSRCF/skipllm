#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd -- "$(dirname -- "$0")"
trap 'rc=$?; printf "%s\n" "$rc" > finished' EXIT
sha256sum --quiet --check SHA256SUMS
predecessor=/media/PM4500/skipllm/diamondhill-perf/runs/qwen35-4b-native-three-path-20261203t164123z/packed/finished
for attempt in {1..36}; do
    if [[ -f "$predecessor" ]]; then break; fi
    sleep 10
done
[[ -f "$predecessor" ]]
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
env -u PYTHONPATH amd-smi process -g 6 7 --json | "$py" -c 'import json,sys; a=json.load(sys.stdin); assert len(a)==2 and not any(isinstance(p["process_info"],dict) for d in a for p in d["process_list"])'
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLA_CACHE_MODE=disabled
export PYTHONPATH="$PWD:/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0"
timeout --kill-after=12s 7m "$py" -u operators.py --out mi250-operators.json

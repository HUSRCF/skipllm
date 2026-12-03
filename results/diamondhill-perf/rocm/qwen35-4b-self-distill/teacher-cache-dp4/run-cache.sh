#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
cd -- "$(dirname -- "$0")"
trap 'rc=$?; printf "%s\n" "$rc" > job-exit' EXIT
sha256sum --quiet --check SHA256SUMS
skipllm_previous=/media/PM4500/skipllm/diamondhill-perf/runs/qwen35-4b-gdn-steps-20261203t165432z/forward/finished
for attempt in {1..60}; do
    if [[ -f "$skipllm_previous" ]]; then break; fi
    sleep 5
done
[[ -f "$skipllm_previous" ]]
root=/media/PM4500/skipllm
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
env -u PYTHONPATH amd-smi process -g 2 3 --json | "$py" -c 'import json,sys; a=json.load(sys.stdin); assert len(a)==2 and not any(isinstance(p["process_info"],dict) for d in a for p in d["process_list"])'
PYTHONPATH="$PWD/code:$root/qwen35-reader-pilot/deps/fla-0.6.0" ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \
    timeout --kill-after=12s 8m "$py" -u cache-teacher.py --model "$root/models/Qwen3.5-4B" \
    --fixture math-probe.npz --out teacher-targets.npz --report cache-report.json --fla-conv > cache.log 2>&1
bash run.sh 0,1,2,3 cached-teacher

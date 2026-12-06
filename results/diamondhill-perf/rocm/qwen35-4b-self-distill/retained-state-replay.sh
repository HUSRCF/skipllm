#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
trap 'printf "%s\n" "$?" > finished' EXIT
root=/media/PM4500/skipllm
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
base="$root/diamondhill-perf/runs/qwen35-4b-sft-retained-fla-dp4-bxw42hm2"
env -u PYTHONPATH -u PYTHONSAFEPATH amd-smi process -g 4 5 --json |
    "$py" -c 'import json, sys; cards = json.load(sys.stdin); assert len(cards) == 2 and not any(isinstance(p["process_info"], dict) for card in cards for p in card["process_list"])'
export ROCR_VISIBLE_DEVICES=6 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD:$base/code:$root/qwen35-reader-pilot/deps/fla-0.6.0"
export PYTORCH_ALLOC_CONF=expandable_segments:True
for kind in math fineweb; do
    timeout --kill-after=12s 5m "$py" -P sft-single-gcd-profile.py --model "$root/models/Qwen3.5-4B" \
        --data "$base/registered" --kind "$kind" --math-width 256 --compare-fla-state "$base/tuning.csv" \
        --out "$kind.json" > "$kind.log" 2>&1
done

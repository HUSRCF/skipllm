#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
hip="${1:-6}"
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
pilot=/media/PM4500/skipllm/qwen35-reader-pilot
mock=/media/PM4500/skipllm/math-cot-mock-v1
root=runs/parity-qwen-math-cot-head
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/qwen-math-cot-head:$pilot/scale-preflight/formal-code:$PWD/code/qwen-vocab6144:$PWD/code/qwen-fla-chunks:$PWD/code:$pilot/deps/fla-0.6.0"
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
mkdir -p "$root"
extra=()
mode=packed
if [[ "${2:-}" == ragged ]]; then
    extra=(--ragged)
    mode=ragged
fi
timeout --kill-after=12s 360s "$py" -u -m qwen_math_cot_head_probe "$mock/b8-t512.npz" \
    --out "$root/$mode-hip$hip.json" "${extra[@]}"

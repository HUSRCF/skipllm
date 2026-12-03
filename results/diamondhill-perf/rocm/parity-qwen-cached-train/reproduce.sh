#!/bin/bash
set -euo pipefail
ulimit -c 0
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=/media/PM4500/skipllm/diamondhill-perf
cd "$root"
pilot=/media/PM4500/skipllm/qwen35-reader-pilot
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
out="$root/runs/parity-qwen-cached-train"
fixture="$out/mock-mmap"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$source_dir:$pilot/scale-preflight/formal-code:$pilot/deps/fla-0.6.0:$root/code"
mode="$1"
case "$mode" in
    fixture)
        mkdir -p "$out"
        "$py" -m qwen_cached_ddp_probe --fixture "$fixture" \
            --from-mock /media/PM4500/skipllm/math-cot-mock-v1/b8-t512.npz
        exit
        ;;
    ddp|dynamic-dp2) smi=(2 3); export ROCR_VISIBLE_DEVICES=0,1 ;;
    dynamic|dynamic-512|dynamic-joined) smi=(6 7); export ROCR_VISIBLE_DEVICES=4 ;;
    static18|static18-resume|static18-continuous|dynamic-512-r2|dynamic-joined-r2)
        smi=(4 5); export ROCR_VISIBLE_DEVICES=6 ;;
    *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
if [[ "$mode" == ddp ]]; then
    timeout --kill-after=12s 120s "$py" -m torch.distributed.run --standalone --nproc-per-node=2 \
        -m qwen_cached_ddp_probe --fixture "$fixture" --out "$out/ddp.json"
    exit
fi
arm="$mode"
launcher=()
options=()
init=()
destination="$out/$mode"
if [[ "$mode" == dynamic-dp2 ]]; then
    arm=dynamic
    launcher=(-m torch.distributed.run --standalone --nproc-per-node=2)
fi
if [[ "$mode" == dynamic-512 || "$mode" == dynamic-joined ||
      "$mode" == dynamic-512-r2 || "$mode" == dynamic-joined-r2 ]]; then
    arm=dynamic
    if [[ "$mode" == dynamic-512 || "$mode" == dynamic-512-r2 ]]; then
        options=(--no-joint-vocab --chunk 512)
    fi
fi
if [[ "$mode" == static18-resume ]]; then
    arm=static18
    destination="$out/$arm"
    test -f "$destination/resume.pt"
else
    if [[ "$mode" == static18-continuous ]]; then arm=static18; fi
    init=(--init-weights "$pilot/train-1b-pair/model-only/$arm.pt")
fi
timeout --kill-after=12s 450s "$py" "${launcher[@]}" -m native_reader_qwen35_pilot \
    --arm "$arm" --model /media/PM4500/skipllm/models/Qwen3.5-0.8B \
    --data "$fixture" --out "$destination" "${init[@]}" "${options[@]}" \
    --steps "${STEPS:-4}" --batch 8 --accumulate 1 --deep-warmup 0 --short-ramp 1 \
    --log-every 1 --dev-rows 2 --fla-conv --compile-writer --compile-reader

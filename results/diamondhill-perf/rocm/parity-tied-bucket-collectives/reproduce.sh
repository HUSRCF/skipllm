#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-tied-bucket-collectives
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HSA_NO_SCRATCH_RECLAIM=1
export PYTHONPATH="$PWD/code/tied-bucket-collectives:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
check_idle() {
    amd-smi process --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==8 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
}
run() {
    local name="$1" mode="$2" out="$root/$1"
    local options=()
    local profile=() markers=() steps=16 stable=15 warm=4 audit_step=4
    case "$mode" in
      baseline) ;;
      split32) options=(--probe-split-large-reduction-mib 32) ;;
      scatter-gather|reduce-broadcast) options=(--probe-large-bucket-collective "$mode") ;;
      *) exit 2 ;;
    esac
    if [[ "${COLLECTIVE_TRACE:-0}" == 1 ]]; then
        profile=(rocprofv3 --selected-regions --kernel-trace --marker-trace --hip-runtime-trace
                 --rccl-trace --output-format csv --output-directory "$PWD/$out/trace" --)
        markers=(--probe-roctx --probe-trace-step 7)
        steps=8
        stable=7
    elif [[ "${FIRST_UPDATE_AUDIT:-0}" == 1 ]]; then
        steps=2
        stable=1
        warm=1
        audit_step=1
    fi
    check_idle
    mkdir "$out"
    timeout --signal=TERM --kill-after=12s 360s env -u NCCL_PROTO -u NCCL_ALGO -u NCCL_P2P_READ_ENABLE -u NCCL_CUMEM_ENABLE \
        "${profile[@]}" "$py" -m torch.distributed.run --standalone --nproc-per-node=8 --numa-binding exclusive \
        --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step "$audit_step" --probe-cpu-init \
        "${markers[@]}" \
        --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
        --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope \
        --micro 32 --batch-rows 512 --head-chunk 16384 --seed 379 \
        --steps "$steps" --bench-warmup "$warm" --warm-steps "$warm" --stable-steps "$stable" --log-every 1 --eval-every 8 --memory-gib 56 \
        --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
        --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv \
        "${options[@]}" > "$out/step.log" 2>&1
    test -s "$out/done.json"
}
if [[ "${1:-}" == first-update ]]; then
    export FIRST_UPDATE_AUDIT=1
    for mode in baseline reduce-broadcast scatter-gather split32; do
        run "first-$mode" "$mode"
    done
elif [[ "${1:-}" == micro ]]; then
    mkdir "$root/micro"
    for mode in all-reduce reduce-broadcast reduce-scatter-all-gather broadcast; do
        check_idle
        timeout --signal=TERM --kill-after=12s 75s env -u NCCL_PROTO -u NCCL_ALGO -u NCCL_P2P_READ_ENABLE -u NCCL_CUMEM_ENABLE \
            "$py" -m torch.distributed.run --standalone --nproc-per-node=8 --numa-binding exclusive \
            --module rccl_probe --collective "$mode" --dtype float32 --sizes 1 25 147 \
            --out "$root/micro/$mode.json" > "$root/micro/$mode.log" 2>&1
    done
elif (( $# == 2 )); then
    run "$1" "$2"
else
    run baseline-a baseline
    run reduce-broadcast reduce-broadcast
    run scatter-gather scatter-gather
    run split32 split32
    run baseline-b baseline
fi

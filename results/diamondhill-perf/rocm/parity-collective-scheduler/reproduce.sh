#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-collective-scheduler
python_run=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HSA_NO_SCRATCH_RECLAIM=1
export PYTHONPATH="$PWD/code/collective-scheduler:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
run() {
  local name="$1" rows="$2" micro="$3"
  shift 3
  local out="$root/$name"
  amd-smi process --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==8 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  mkdir "$out"
  timeout --signal=TERM --kill-after=12s 320s env -u NCCL_PROTO -u NCCL_ALGO -u NCCL_P2P_READ_ENABLE -u NCCL_CUMEM_ENABLE \
    "$python_run" -m torch.distributed.run --standalone --nproc-per-node=8 --numa-binding exclusive \
    --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step 6 --probe-cpu-init \
    --data validation-data-16m --out "$out" --benchmark --benchmark-eval --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head \
    --micro "$micro" --batch-rows "$rows" --head-chunk 16384 --seed 379 \
    --steps 28 --bench-warmup 4 --warm-steps 4 --stable-steps 27 --log-every 1 --eval-every 14 --memory-gib 56 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv --aotriton-sequence-output \
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv "$@" \
    > "$out/step.log" 2>&1
  cat "$out/done.json"
}
schedule=(--probe-schedule-delays 0 0 0 0 0 4 4 0 0 12 12 0 0 40 40 0)
case "${1:-}" in
  large-control) run large-control 512 32 ;;
  large-overlap) run large-overlap 512 32 "${schedule[@]}" ;;
  large-delay4) run large-delay4 512 32 --probe-schedule-delays 4 ;;
  large-repeat) run large-repeat 512 32 ;;
  small-control) run small-control 64 8 ;;
  small-overlap) run small-overlap 64 8 "${schedule[@]}" ;;
  small-delay40) run small-delay40 64 8 --probe-schedule-delays 40 ;;
  small-repeat) run small-repeat 64 8 ;;
  '') for run_name in large-control large-overlap small-control small-overlap; do bash "$0" "$run_name"; done ;;
  *) exit 2 ;;
esac

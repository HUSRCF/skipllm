#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES="${DP_PROBE_HIP_PAIR:-0,1}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export HSA_NO_SCRATCH_RECLAIM=1
export PYTHONPATH="$PWD/code/rccl-protocol-dp2:$PWD/code/serial-kv-production:$PWD/code/collective-overlap-next:$PWD/code/tail-micro-validation:$PWD/code"
python_run=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root="${DP_PROBE_OUTPUT:-runs/parity-rccl-protocol-dp2}"
steps="${DP_PROBE_STEPS:-8}"
warmup="${DP_PROBE_WARMUP:-3}"
stable=$((steps - 1))
IFS=, read -r -a ranks <<< "$ROCR_VISIBLE_DEVICES"
mkdir -p "$root"
idle() {
  local devices
  case "$ROCR_VISIBLE_DEVICES" in
    0,1) devices=(2 3) ;;
    6,7) devices=(4 5) ;;
    2,3,4,5) devices=(0 1 6 7) ;;
    *) return 1 ;;
  esac
  amd-smi process -g "${devices[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==int(sys.argv[1]) and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])' "${#ranks[@]}"
}
run() {
  local name="$1" protocol="$2"
  shift 2
  idle
  local out="$root/$name"
  mkdir "$out"
  local launch=() marks=()
  if [[ "$name" == trace-* ]]; then
    launch=(rocprofv3 --selected-regions --kernel-trace --marker-trace --hip-runtime-trace --rccl-trace --output-format csv --output-directory "$PWD/$out/trace" --)
    marks=(--probe-roctx --probe-trace-step 5)
  fi
  local env_args=(-u NCCL_PROTO -u NCCL_ALGO -u NCCL_P2P_READ_ENABLE -u NCCL_CUMEM_ENABLE)
  if [[ "$protocol" != auto ]]; then
    env_args+=("NCCL_PROTO=$protocol")
  fi
  timeout --signal=TERM --kill-after=12s 260s env "${env_args[@]}" NCCL_DEBUG="${DP_PROBE_RCCL_LOG:-INFO}" NCCL_DEBUG_SUBSYS=ENV,INIT,TUNING \
    "${launch[@]}" "$python_run" -m torch.distributed.run --standalone --nproc-per-node="${#ranks[@]}" \
    --module ddp_probe --probe-audit "$out/audit.json" --probe-audit-step 2 --probe-cpu-init "${marks[@]}" \
    --data validation-data-16m --out "$out" --benchmark --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro 32 --batch-rows 512 --head-chunk 16384 \
    --steps "$steps" --bench-warmup "$warmup" --warm-steps "$warmup" --stable-steps "$stable" --log-every 1 --memory-gib 58 --seed 379 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so \
    --gfx90a-attention wave64-serial-kv "$@" > "$out/step.log" 2>&1
  cat "$out/done.json"
}
if (($#)); then
  run "$@"
else
  run auto-a auto
  run simple Simple
  run ll LL
  run ll128 LL128
  run deferred auto --probe-deferred-reduction
  run auto-b auto
fi

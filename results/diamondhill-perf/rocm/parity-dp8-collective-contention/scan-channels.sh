#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
out_root=runs/parity-dp8-collective-contention
mkdir -p "$out_root"
export ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 HSA_NO_SCRATCH_RECLAIM=1
export PYTHONPATH="$PWD/code/communication-schedule:$PWD/code/tail-micro-validation:$PWD/code"
python_run=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
run() {
  local trial="$1"
  shift
  amd-smi process --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==8 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
  local out="$out_root/$trial"
  mkdir "$out"
  env "$@" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV NCCL_DEBUG_FILE="$PWD/$out/rccl.%p.log" timeout --signal=TERM --kill-after=12s 140s "$python_run" -m torch.distributed.run --standalone --nproc-per-node=8 code/communication-schedule/ddp_probe.py \
    --probe-audit "$out/audit.json" --probe-audit-step 2 --probe-cpu-init --data validation-data-16m --out "$out" \
    --benchmark --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu \
    --micro 32 --batch-rows 512 --head-chunk 16384 --steps 14 --bench-warmup 4 --warm-steps 4 --stable-steps 12 --log-every 1 \
    --memory-gib 55 --tuning-table runs/parity-vocab-lt-scan-gcd2/tuning.csv \
    --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
  cat "$out/done.json"
}
run default-a
run channels4-a NCCL_MAX_NCHANNELS=4
run channels8-a NCCL_MAX_NCHANNELS=8
run channels32 NCCL_MIN_NCHANNELS=32 NCCL_MAX_NCHANNELS=32
run channels8-b NCCL_MAX_NCHANNELS=8
run channels4-b NCCL_MAX_NCHANNELS=4
run default-b

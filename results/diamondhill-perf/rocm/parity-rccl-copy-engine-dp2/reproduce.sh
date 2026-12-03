#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=6,7 OMP_NUM_THREADS=1 HSA_NO_SCRATCH_RECLAIM=1 PYTHONPATH="$PWD/code"
root=runs/parity-rccl-copy-engine-dp2
mkdir -p "$root"
run() {
  local name="$1" operation="$2"
  shift 2
  amd-smi process -g 4 5 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
  timeout --signal=TERM --kill-after=7s 90s env -u NCCL_CUMEM_ENABLE -u RCCL_CE_ALLREDUCE -u RCCL_FORCE_CE_ALLREDUCE \
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,TUNING,REG "$@" \
    /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m torch.distributed.run --standalone --nproc-per-node=2 \
    --module rccl_probe --out "$root/$name.json" --collective "$operation" --dtype float32 \
    --sizes 1 25 147 --iterations 40 > "$root/$name.log" 2>&1
  cat "$root/$name.json"
}
run default all-reduce
run ce all-reduce RCCL_CE_ALLREDUCE=1 RCCL_FORCE_CE_ALLREDUCE=1 NCCL_CUMEM_ENABLE=1 || true
run registered all-reduce RCCL_CE_ALLREDUCE=1 NCCL_CTA_POLICY=2 NCCL_CUMEM_ENABLE=1 || true
run scatter-gather reduce-scatter-all-gather
run broadcast broadcast

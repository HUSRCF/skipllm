#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
mode="${1:-original}"
case "$mode" in
  original) out=runs/parity-large-exact/entry56; head=() ;;
  streamed) out=runs/parity-large-exact/entry56-stream; head=(--stream-vocab-head) ;;
  *) exit 2 ;;
esac
amd-smi process -g 2 3 --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==2 and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])'
mkdir "$out"
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
timeout --signal=TERM --kill-after=12s 195s rocprofv3 --selected-regions --kernel-trace --marker-trace \
  --output-format csv --output-directory "$PWD/$out/trace" -- /home/pc/anaconda3/envs/gemma4-cpu/bin/python \
  -m torch.distributed.run --standalone --nproc-per-node=1 --module ddp_probe --probe-roctx --probe-trace-step 3 \
  --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init --data validation-data-16m --out "$out" \
  --benchmark --layers 36 --dynamic --deep-only-steps 0 --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu \
  --micro 56 --batch-rows 64 --head-chunk 8192 --steps 4 --bench-warmup 2 --warm-steps 2 --stable-steps 3 \
  --log-every 1 --memory-gib 61.5 --tuning-table runs/parity-attention-two-seeds/projection-lt-micro56/tuning.csv \
  --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so \
  --gfx90a-attention wave64-serial-kv "${head[@]}" > "$out/step.log" 2>&1
cat "$out/done.json"

#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
export ROCR_VISIBLE_DEVICES=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/vocab-stream-overlap:$PWD/code/attention-production:$PWD/code/tail-micro-validation:$PWD/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
run() {
  local name="$1" module="$2"
  shift 2
  amd-smi process -g 6 7 --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
  local out="runs/parity-vocab-stream-overlap/$name"
  mkdir -p "$(dirname "$out")"
  mkdir "$out"
  timeout --signal=TERM --kill-after=12s 220s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
    --module "$module" "$@" --stream-vocab-joint --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
    --data validation-data-16m --out "$out" --benchmark --layers 36 --dynamic --deep-only-steps 0 \
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro 48 --batch-rows 512 --head-chunk 16384 \
    --steps 6 --bench-warmup 3 --warm-steps 3 --stable-steps 5 --log-every 1 --memory-gib 56 \
    --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
    --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
  cat "$out/done.json"
}
run overlap vocab_stream_overlap_probe --overlap-vocab
run serial vocab_stream_overlap_probe --serial-vocab
run reference streamed_vocab_probe

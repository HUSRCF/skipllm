#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
smi_gpu="$1"
smi_sibling="$2"
hip_gpu="$3"
name="$4"
module="$5"
mode="$6"
amd-smi process -g "$smi_gpu" "$smi_sibling" --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
out="runs/parity-attention-factorial-211/$name"
mkdir -p "$(dirname "$out")"
mkdir "$out"
export ROCR_VISIBLE_DEVICES="$hip_gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/attention-pairs:$PWD/code/attention-search-next:$PWD/code/tail-micro-validation:$PWD/code:$PWD/deps-ck"
timeout --signal=TERM --kill-after=12s 630s /home/pc/anaconda3/envs/gemma4-cpu/bin/python -m torch.distributed.run --standalone --nproc-per-node=1 \
  --module "$module" "$mode" --stream-vocab-joint --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
  --data validation-data-16m --out "$out" --benchmark --benchmark-eval --seed 211 --layers 36 --dynamic --deep-only-steps 0 \
  --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro 48 --batch-rows 512 --head-chunk 16384 \
  --steps 32 --bench-warmup 8 --warm-steps 8 --stable-steps 28 --log-every 4 --eval-every 8 --memory-gib 56 \
  --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
  --aotriton-sequence-output --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
cat "$out/done.json"

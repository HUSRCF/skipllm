#!/bin/bash
set -euo pipefail
cd /media/PM4500/skipllm/diamondhill-perf
smi_gpu="$1"
smi_sibling="$2"
hip_gpu="$3"
name="$4"
variant="$5"
amd-smi process -g "$smi_gpu" "$smi_sibling" --json | python3 -c 'import json,sys;x=json.load(sys.stdin);assert len(x)==2 and not any(isinstance(p,dict) and isinstance(p.get("process_info"),dict) for v in x for p in v["process_list"])'
out="runs/parity-attention-tile-order/$name"
mkdir "$out"
export ROCR_VISIBLE_DEVICES="$hip_gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
prefix=""
if [[ "$variant" == grouped ]]; then prefix="$PWD/code/attention-tile-order:"; fi
export PYTHONPATH="$prefix$PWD/code/attention-production:$PWD/code/tail-micro-validation:$PWD/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
timeout --signal=TERM --kill-after=12s 230s rocprofv3 --selected-regions --kernel-trace --marker-trace \
  --output-format csv --output-directory "$PWD/$out/trace" -- "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
  --module streamed_vocab_probe --stream-vocab-joint --probe-roctx --probe-trace-step 5 \
  --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
  --data validation-data-16m --out "$out" --benchmark --seed 211 --layers 36 --dynamic --deep-only-steps 0 \
  --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --micro 48 --batch-rows 512 --head-chunk 16384 \
  --steps 7 --bench-warmup 3 --warm-steps 3 --stable-steps 6 --log-every 1 --memory-gib 56 \
  --tuning-table runs/parity-large-micro-router-grain/b48-tuning-complete/tuning.csv \
  --aotriton-sequence-output --gfx90a-attention wave64 --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so > "$out/step.log" 2>&1
cat "$out/done.json"

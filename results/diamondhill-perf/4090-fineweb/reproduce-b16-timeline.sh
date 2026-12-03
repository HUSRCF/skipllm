#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /data/zhuoxu/hipfire/skipllm
data="$1"
out="$2"
scratch="$3"
[[ -z "$(nvidia-smi --id=7 --query-compute-apps=pid,used_gpu_memory --format=csv,noheader)" ]]
export CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH="$PWD:$PWD/results/diamondhill-perf"
py=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
mkdir "$out"
timeout --signal=TERM --kill-after=10s 310s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 \
  --module streamed_vocab_probe --stream-vocab-joint --probe-audit "$out/audit.json" --probe-audit-step 1 --probe-cpu-init \
  --probe-cuda-trace "$scratch" --probe-trace-step 5 \
  --data "$data" --out "$out" --benchmark --layers 36 --dynamic --deep-only-steps 0 --seed 379 \
  --router-group-rows 8 --compile-projections --compile-head --micro 16 --batch-rows 512 --head-chunk 8192 \
  --steps 8 --bench-warmup 3 --warm-steps 3 --stable-steps 7 --log-every 1 --memory-gib 23.2 > "$out/step.log" 2>&1
"$py" results/diamondhill-perf/web_kernel_budget.py "$scratch" --cuda-trace --out "$out/budget.json"

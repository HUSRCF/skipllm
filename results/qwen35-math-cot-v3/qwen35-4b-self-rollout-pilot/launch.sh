#!/usr/bin/env bash
set -euo pipefail
cd /data/zhuoxu/hipfire/skipllm
stage=results/qwen35-math-cot-v3/qwen35-4b-self-rollout-pilot
model=/data/zhuoxu/models/qwen3.5/Qwen3.5-4B
data=/data/zhuoxu/datasets/skipllm-math-cot/registered-v3/train-expansion
python=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
exec 9>"$stage/pilot.lock"
flock -n 9
printf '%s\n' "$$" >"$stage/pilot.pid"
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
"$python" -u qwen_math_cot_v3_sample.py --data "$data" --model "$model"     --student-tokenizer "$model" --devices 3 --question-limit 384     --out "$stage" --origin v3_qwen35_4b_self 9>&-
CUDA_VISIBLE_DEVICES='' "$python" -u qwen_math_cot_v3.py verify --data "$data"     --raw "$stage"/shard-0-of-1/batch-*.jsonl --allow-partial     --tokenizer "$model" --out "$stage/verification" 9>&-

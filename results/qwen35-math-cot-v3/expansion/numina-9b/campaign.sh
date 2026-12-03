#!/usr/bin/env bash
set -euo pipefail

cd /data/zhuoxu/hipfire/skipllm
stage=results/qwen35-math-cot-v3/expansion/numina-9b
registry=/data/zhuoxu/datasets/skipllm-math-cot/registered-v3/train-expansion
student=/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B
python=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2

exec 9>"$stage/campaign.lock"
flock -n 9
printf "%s\n" "$$" > "$stage/campaign.pid"
for i in $(seq 1 120); do
    if test -s "$registry/plan.json"; then break; fi
    sleep 2
done
test -s "$registry/plan.json"
pids=()
for shard in 0 1; do
    first=$((4 + shard * 2))
    second=$((first + 1))
    "$python" -u qwen_math_cot_v3_sample.py --data "$registry" --model models/Qwen3.5-9B         --student-tokenizer "$student" --out "$stage" --devices "$first" "$second"         --num-shards 2 --shard-index "$shard" >"$stage/gpu-$first-$second.log" 2>&1 9>&- &
    pids+=("$!")
    printf '%s\n' "$!" > "$stage/gpu-$first-$second.pid"
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        printf 'Rollout worker %s failed\n' "$pid" >&2
        failed=1
    fi
done
if (( failed )); then exit 1; fi
CUDA_VISIBLE_DEVICES='' "$python" -u qwen_math_cot_v3.py verify --data "$registry"     --raw "$stage"/shard-*-of-2/batch-*.jsonl --tokenizer "$student" --out "$registry/verified-9b"
CUDA_VISIBLE_DEVICES='' "$python" -u qwen_math_cot_v3_expand.py assemble     --sft-splits results/qwen35-math-cot-v2-sft/splits     --verified "$registry/verified-9b/answer-verified.jsonl" results/qwen35-math-cot-v3/legacy-recovery/answer-verified.jsonl     --out "$registry/sft-splits-9b"

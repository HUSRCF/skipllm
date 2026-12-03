#!/usr/bin/env bash
set -euo pipefail

cd /data/zhuoxu/hipfire/skipllm
stage=results/qwen35-math-cot-v3/expansion/numina-reserve
main=results/qwen35-math-cot-v3/expansion/numina-9b
root=/data/zhuoxu/datasets/skipllm-math-cot/registered-v3
student=/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B
python=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=2

exec 9>"$stage/gate.lock"
flock -n 9
printf '%s\n' "$$" >"$stage/gate.pid"
splits="$root/train-expansion/sft-splits-9b"
while ! test -s "$splits/sft-split-plan.json"; do
    if ! kill -0 "$(cat "$main/campaign.pid")" 2>/dev/null; then
        echo 'Main campaign finished without a verified SFT split'
        exit 1
    fi
    sleep 30
done
count=$(jq -er '.train_questions' "$splits/sft-split-plan.json")
echo "Main batch produced $count accepted training questions including the baseline"
if (( count < 60000 )); then
    registry="$root/train-reserve"
    test -s "$registry/plan.json"
    pids=()
    for shard in 0 1; do
        first=$((4 + shard * 2))
        second=$((first + 1))
        "$python" -u qwen_math_cot_v3_sample.py --data "$registry" --model models/Qwen3.5-9B             --student-tokenizer "$student" --out "$stage" --devices "$first" "$second"             --num-shards 2 --shard-index "$shard" >"$stage/gpu-$first-$second.log" 2>&1 9>&- &
        pids+=("$!")
        printf '%s\n' "$!" >"$stage/gpu-$first-$second.pid"
    done
    failed=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then
            printf 'Reserve worker %s failed\n' "$pid" >&2
            failed=1
        fi
    done
    if (( failed )); then exit 1; fi
    CUDA_VISIBLE_DEVICES='' "$python" -u qwen_math_cot_v3.py verify --data "$registry"         --raw "$stage"/shard-*-of-2/batch-*.jsonl --tokenizer "$student" --out "$registry/verified-9b"
    splits="$registry/sft-splits-9b"
    CUDA_VISIBLE_DEVICES='' "$python" -u qwen_math_cot_v3_expand.py assemble         --sft-splits results/qwen35-math-cot-v2-sft/splits         --verified "$root/train-expansion/verified-9b/answer-verified.jsonl" "$registry/verified-9b/answer-verified.jsonl"             results/qwen35-math-cot-v3/legacy-recovery/answer-verified.jsonl --out "$splits"
fi
CUDA_VISIBLE_DEVICES='' "$python" -u qwen_math_cot_sft.py prepare-data --sft-split-dir "$splits"     --replay-bank "$root/replay-1024" --out "$root/train-tokenized-9b"

#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=/media/PM4500/skipllm
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$run/code:$root/qwen35-reader-pilot/deps/fla-0.6.0"
export ROCR_VISIBLE_DEVICES="$1" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
IFS=, read -ra ids <<< "$ROCR_VISIBLE_DEVICES"
trap 'rc=$?; printf "%s\n" "$rc" > "$run/finished"' EXIT
cd "$run"
sha256sum --quiet --check SHA256SUMS

env -u PYTHONPATH python3 - "$ROCR_VISIBLE_DEVICES" <<'PY' > topology.json
import json
import subprocess
import sys

def get(*command):
    return json.loads(subprocess.check_output(command, text=True))

buses = get('rocm-smi', '--showbus', '--json')
devices = {d['bdf'].lower(): d for d in get('amd-smi', 'list', '--json')}
processes = {d['gpu']: d['process_list'] for d in get('amd-smi', 'process', '--json')}
selected = [devices[buses[f'card{i}']['PCI Bus'].lower()] for i in sys.argv[1].split(',')]
for device in selected:
    if any(isinstance(p['process_info'], dict) for p in processes[device['gpu']]):
        raise SystemExit(f"GCD {device['bdf']} is busy")
print(json.dumps(selected, indent=2))
PY

measure() {
    local name=$1
    shift
    local module=qwen_native_skip_sft
    if [[ "$name" == legacy* ]]; then module=legacy_sft_head; fi
    if [[ "$name" == hybrid* ]]; then module=conv_sft_benchmark; fi
    if [[ "$name" == retained* ]]; then module=sft_retained_fla; fi
    timeout --kill-after=15s "${SFT_PAIR_TIMEOUT:-10m}" "$py" -m torch.distributed.run --standalone --nproc-per-node="${#ids[@]}" \
        -m "$module" worker --model "$root/models/Qwen3.5-4B" --mode dyn20_32 \
        --data fixture --out "$run/$name" --bf16-zero --max-steps "${SFT_PAIR_STEPS:-8}" \
        --benchmark-warmup "${SFT_PAIR_WARMUP:-2}" \
        --math-micro-per-step 2 --batch-math 2 --batch-fineweb 1 --log-every 1 "$@" > "$name.log" 2>&1
}

case "${2:-forward}" in
    reverse)
        measure reuse
        measure legacy
        ;;
    forward)
        measure legacy
        measure reuse
        ;;
    vocab-memory)
        measure checkpoint
        measure no-checkpoint --no-vocab-checkpoint
        ;;
    abba)
        measure legacy-first
        measure reuse-first
        measure reuse-last
        measure legacy-last
        ;;
    middle-memory)
        measure all --no-vocab-checkpoint
        measure middle --no-vocab-checkpoint --checkpoint-long-middle-only
        ;;
    joint-head)
        options=(--no-vocab-checkpoint --checkpoint-long-middle-only --chunk 512 --math-micro-per-step 8)
        measure separate "${options[@]}"
        measure joint "${options[@]}" --joint-vocab
        ;;
    conv-hybrid)
        options=(--no-vocab-checkpoint --checkpoint-long-middle-only --chunk 512 --math-micro-per-step 8)
        measure torch-first "${options[@]}"
        measure hybrid-first "${options[@]}"
        measure hybrid-last "${options[@]}"
        measure torch-last "${options[@]}"
        ;;
    fla-conv-backward-cli)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --chunk 512 --math-micro-per-step 8)
        measure torch "${options[@]}"
        measure fla-backward "${options[@]}" --fla-conv-backward
        ;;
    conv-hybrid-subval)
        options=(--data "$run/registered" --benchmark-eval --no-vocab-checkpoint
                 --checkpoint-long-middle-only --chunk 512 --math-micro-per-step 8
                 --eval-batch 2 --log-every 10)
        export SFT_PAIR_STEPS="${SFT_PAIR_STEPS:-256}" SFT_PAIR_WARMUP="${SFT_PAIR_WARMUP:-25}"
        export SFT_PAIR_TIMEOUT="${SFT_PAIR_TIMEOUT:-45m}"
        measure hybrid "${options[@]}"
        measure torch "${options[@]}"
        ;;
    oracle-kl)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --chunk 512 --math-micro-per-step 8)
        measure oracle-first "${options[@]}"
        measure oracle-reused-first "${options[@]}" --reuse-oracle-kl
        measure oracle-reused-last "${options[@]}" --reuse-oracle-kl
        measure oracle-last "${options[@]}"
        ;;
    oracle-kl-audit)
        timeout --kill-after=15s 8m "$py" code/oracle-kl-audit.py --model "$root/models/Qwen3.5-4B" \
            --data "$run/registered" --out "$run/oracle-kl-audit.json" > oracle-kl-audit.log 2>&1
        ;;
    batch-counts)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --chunk 512 --math-micro-per-step 8)
        measure counts-original-first "${options[@]}"
        measure counts-precomputed-first "${options[@]}" --precompute-batch-counts
        measure counts-precomputed-last "${options[@]}" --precompute-batch-counts
        measure counts-original-last "${options[@]}"
        ;;
    math-padding)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --chunk 512 --math-micro-per-step 8)
        measure pad64-first "${options[@]}"
        measure pad32-first "${options[@]}" --math-pad-to-multiple 32
        measure pad32-last "${options[@]}" --math-pad-to-multiple 32
        measure pad64-last "${options[@]}"
        ;;
    writer-batching)
        timeout --kill-after=15s 8m "$py" code/writer-batching.py --model "$root/models/Qwen3.5-4B" \
            --data "$run/registered" --out "$run/writer-batching.json" > writer-batching.log 2>&1
        ;;
    writer-localize)
        ROCR_VISIBLE_DEVICES="${ids[0]}" \
            timeout --kill-after=15s 8m "$py" code/writer-batching.py --model "$root/models/Qwen3.5-4B" \
            --data "$run/registered" --localize --out "$run/writer-localize.json" > writer-localize.log 2>&1
        ;;
    gdn-sft)
        ROCR_VISIBLE_DEVICES="${ids[0]}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$run/triton-cache}" \
            timeout --kill-after=15s 15m "$py" code/operators.py --gdn-sft \
            --out "$run/gdn-sft.json" > gdn-sft.log 2>&1
        ;;
    padding-and-counts)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --chunk 512 --math-micro-per-step 8)
        measure baseline-first "${options[@]}"
        measure pad32-first "${options[@]}" --math-pad-to-multiple 32
        measure counts-first "${options[@]}" --precompute-batch-counts
        measure counts-last "${options[@]}" --precompute-batch-counts
        measure pad32-last "${options[@]}" --math-pad-to-multiple 32
        measure baseline-last "${options[@]}"
        ;;
    paired-writer)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --fla-conv-backward --precompute-batch-counts --chunk 512 --math-micro-per-step 8)
        measure baseline-first "${options[@]}"
        measure paired-first "${options[@]}" --pair-equal-writer
        measure paired-last "${options[@]}" --pair-equal-writer
        measure baseline-last "${options[@]}"
        ;;
    paired-writer-online)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --fla-conv-backward --precompute-batch-counts --chunk 512 --math-micro-per-step 8
                 --router-mask-warmup 0)
        measure baseline "${options[@]}"
        measure paired "${options[@]}" --pair-equal-writer
        ;;
    paired-writer-subval)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --fla-conv-backward --precompute-batch-counts --chunk 512 --math-micro-per-step 8
                 --router-mask-warmup 32 --benchmark-eval --eval-batch 2 --log-every 8)
        measure paired "${options[@]}" --pair-equal-writer
        measure baseline "${options[@]}"
        ;;
    tuned-gemm|tuned-gemm-vocab-tail)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --fla-conv-backward --precompute-batch-counts --chunk 512 --math-micro-per-step 8
                 --router-mask-warmup 0)
        baseline=()
        if [[ "$2" == tuned-gemm-vocab-tail ]]; then baseline=(--gemm-table "$run/baseline.csv"); fi
        measure baseline-first "${options[@]}" "${baseline[@]}"
        measure tuned-first "${options[@]}" --gemm-table "$run/tuning.csv"
        measure tuned-last "${options[@]}" --gemm-table "$run/tuning.csv"
        measure baseline-last "${options[@]}" "${baseline[@]}"
        ;;
    retained-fla)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --fla-conv-backward --precompute-batch-counts --chunk 512 --math-micro-per-step 8
                 --router-mask-warmup 0 --gemm-table "$run/tuning.csv" --benchmark-eval --eval-batch 2)
        measure baseline-first "${options[@]}"
        measure retained-first "${options[@]}"
        measure retained-last "${options[@]}"
        measure baseline-last "${options[@]}"
        ;;
    retained-short-kl)
        options=(--data "$run/registered" --no-vocab-checkpoint --checkpoint-long-middle-only
                 --fla-conv-backward --precompute-batch-counts --chunk 512 --math-micro-per-step 8
                 --router-mask-warmup 0 --gemm-table "$run/tuning.csv" --benchmark-eval --eval-batch 2)
        measure retained-control-first "${options[@]}"
        measure retained-sparse-first "${options[@]}" --probe-sparse-short-kl
        measure retained-sparse-last "${options[@]}" --probe-sparse-short-kl
        measure retained-control-last "${options[@]}"
        ;;
    registered)
        options=(--bf16-zero --no-vocab-checkpoint --chunk 512 --math-micro-per-step 8
                 --batch-math 2 --batch-fineweb 1 --epochs 2 --eval-batch 2 --eval-every 246 --log-every 10)
        dynamic=(--checkpoint-long-middle-only)
        if [[ "${SKIPLLM_SFT_VARIANT:-separate}" == joint ]]; then dynamic+=(--joint-vocab); fi
        for arm in dyn20_32 static24_l1_16_l25_32; do
            arm_options=()
            if [[ "$arm" == dyn20_32 ]]; then arm_options=("${dynamic[@]}"); fi
            timeout --kill-after=20s 3h "$py" -m torch.distributed.run --standalone --nproc-per-node="${#ids[@]}" \
                -m qwen_native_skip_sft worker --model "$root/models/Qwen3.5-4B" --mode "$arm" \
                --data "$run/registered" --out "$run/$arm" "${options[@]}" "${arm_options[@]}" > "$arm.log" 2>&1
        done
        ;;
    *) exit 2 ;;
esac

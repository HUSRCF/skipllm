#!/bin/bash
set -euo pipefail
ulimit -c 0
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=/media/PM4500/skipllm
pilot="$root/qwen35-reader-pilot"
perf="$root/diamondhill-perf"
out="${COT_RUN_DIR:-$perf/runs/parity-qwen-cot-real}"
inputs="${COT_INPUT_DIR:-$out/inputs}"
cache="${COT_CACHE_DIR:-$out/cache}"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$source_dir:$source_dir/../../../..:$source_dir/../..:$perf/code/qwen-cached-train-v3:$pilot/deps/fla-0.6.0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
mode="$1"
case "$mode" in
    score) smi=(4 5); export ROCR_VISIBLE_DEVICES=6 ;;
    audit|gradient|pack-gradient|pack-trim-gradient|pack-vocab-2304|pack-vocab-4096|pack-vocab-sparse-profile|pack-vocab-dense-profile|pack-vocab-dense-writer-profile|pack-vocab-sparse-trim32|pack-vocab-sparse-trim128)
        smi=(2 3); export ROCR_VISIBLE_DEVICES=0 ;;
    reference|candidate|pack-trim-accum|pack-trim-b16|pack-trim-b32-x3|pack-trim-b48-x2|pack-vocab-sparse-b32-x3|pack-vocab-sparse-b48-x2|pack-writer-gradient)
        smi=(6 7); export ROCR_VISIBLE_DEVICES=4 ;;
    candidate-r2|trim|pack-reference|pack-reader|pack-kernel|pack-trim|pack-trim-b16-x2|pack-trim-b32|pack-vocab-control|pack-vocab-merge|pack-vocab-dense|pack-vocab-dense-writer|pack-vocab-dense-b48-x2|pack-vocab-dense-writer-b48-x2|pack-vocab-sparse|pack-vocab-sparse-writer)
        smi=(4 5); export ROCR_VISIBLE_DEVICES=6 ;;
    normalization|trim-dp2|pack-dp2) smi=(6 7); export ROCR_VISIBLE_DEVICES=4,5 ;;
    *) exit 2 ;;
esac
if [[ -n "${COT_SINGLE_GCD:-}" ]]; then
    [[ "${ROCR_VISIBLE_DEVICES}" != *,* ]]
    case "$COT_SINGLE_GCD" in
        0) smi=(2 3) ;;
        4) smi=(6 7) ;;
        6) smi=(4 5) ;;
        *) exit 2 ;;
    esac
    export ROCR_VISIBLE_DEVICES="$COT_SINGLE_GCD"
fi
amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
if [[ "$mode" == pack-kernel ]]; then
    timeout --kill-after=12s 90s "$py" -u -m qwen_reader_varlen_probe --out "$out/padded-varlen.json"
    exit
fi
if [[ "$mode" == score || "$mode" == audit ]]; then
    extra=()
    if [[ "$mode" == audit ]]; then extra=(--audit-existing); fi
    timeout --kill-after=12s 450s "$py" -u -m qwen_math_cot_cache \
        --teacher "$root/models/Qwen3.5-9B" --student-tokenizer "$root/models/Qwen3.5-0.8B" \
        --train "$inputs/train.jsonl" --dev "$inputs/dev.jsonl" \
        --out "$cache" --context 512 --batch 16 --projection-chunk 1024 --shard-rows 128 "${extra[@]}"
    exit
fi
if [[ "$mode" == gradient || "$mode" == pack-gradient || "$mode" == pack-trim-gradient || "$mode" == pack-writer-gradient ]]; then
    extra=()
    report="$out/trim-gradients.json"
    if [[ "$mode" == pack-gradient ]]; then
        extra=(--pack-reader)
        report="$out/pack-gradients.json"
    elif [[ "$mode" == pack-trim-gradient ]]; then
        extra=(--trim-packed)
        report="$out/pack-trim-gradients.json"
    elif [[ "$mode" == pack-writer-gradient ]]; then
        extra=(--pack-writer --vocab-chunk 4096)
        report="$out/pack-writer-gradients.json"
    fi
    timeout --kill-after=12s 240s "$py" -u -m qwen_cot_trim_probe \
        --model "$root/models/Qwen3.5-0.8B" --weights "$pilot/train-1b-pair/model-only/dynamic.pt" \
        --cache "$cache" --out "$report" "${extra[@]}"
    exit
fi
launcher=()
if [[ "$mode" == normalization || "$mode" == trim-dp2 || "$mode" == pack-dp2 ]]; then
    launcher=(-m torch.distributed.run --standalone --nproc-per-node=2)
fi
if [[ "$mode" == normalization ]]; then
    timeout --kill-after=12s 120s "$py" "${launcher[@]}" -m qwen_cached_ddp_probe \
        --fixture "$cache" --out "$out/normalization.json" --trim-multiple 64
    exit
fi
options=()
module=native_reader_qwen35_pilot
steps=24
dev_rows=8
batch=8
accumulate=1
if [[ "$mode" == reference ]]; then
    options=(--chunk 512 --no-joint-vocab)
elif [[ "$mode" == candidate-r2 || "$mode" == trim || "$mode" == trim-dp2 ]]; then
    steps=48
    if [[ "$mode" != candidate-r2 ]]; then options=(--cached-trim-multiple 128); fi
    if [[ "$mode" == trim-dp2 ]]; then
        steps=4
        dev_rows=2
    fi
elif [[ "$mode" == pack-reference || "$mode" == pack-reader ]]; then
    steps=48
    if [[ "$mode" == pack-reader ]]; then options=(--cached-pack-reader); fi
elif [[ "$mode" == pack-dp2 ]]; then
    steps=4
    dev_rows=2
    options=(--cached-pack-reader)
elif [[ "$mode" == pack-trim ]]; then
    steps=48
    options=(--cached-pack-reader --cached-trim-multiple 128)
elif [[ "$mode" == pack-trim-accum || "$mode" == pack-trim-b16 ]]; then
    steps=48
    options=(--cached-pack-reader --cached-trim-multiple 128)
    if [[ "$mode" == pack-trim-accum ]]; then
        accumulate=2
    else
        batch=16
        options+=(--cached-loss-group-rows 8)
    fi
elif [[ "$mode" == pack-trim-b16-x2 || "$mode" == pack-trim-b32 ]]; then
    steps=32
    options=(--cached-pack-reader --cached-trim-multiple 128 --cached-loss-group-rows 8)
    if [[ "$mode" == pack-trim-b16-x2 ]]; then
        batch=16
        accumulate=2
    else
        batch=32
    fi
elif [[ "$mode" == pack-trim-b32-x3 || "$mode" == pack-trim-b48-x2 ]]; then
    steps=24
    options=(--cached-pack-reader --cached-trim-multiple 128 --cached-loss-group-rows 8 --cached-align-epoch-updates)
    if [[ "$mode" == pack-trim-b32-x3 ]]; then
        batch=32
        accumulate=3
    else
        batch=48
        accumulate=2
    fi
elif [[ "$mode" == pack-vocab-control || "$mode" == pack-vocab-merge ]]; then
    steps=32
    batch=32
    options=(--cached-pack-reader --cached-trim-multiple 128 --cached-loss-group-rows 8 --chunk 2304)
    if [[ "$mode" == pack-vocab-merge ]]; then options+=(--cached-merge-vocab); fi
elif [[ "$mode" == pack-vocab-2304 || "$mode" == pack-vocab-4096 ]]; then
    steps=32
    batch=32
    options=(--cached-pack-reader --cached-trim-multiple 128 --cached-loss-group-rows 8
             --cached-merge-vocab --chunk "${mode##*-}")
elif [[ "$mode" == pack-vocab-dense* || "$mode" == pack-vocab-sparse* ]]; then
    steps=32
    batch=32
    trim=128
    if [[ "$mode" == pack-vocab-sparse-trim32 ]]; then trim=32; fi
    options=(--cached-pack-reader --cached-trim-multiple "$trim" --cached-loss-group-rows 8
             --cached-merge-vocab --chunk 4096)
    if [[ "$mode" == pack-vocab-sparse* ]]; then module=qwen_cot_sparse_vocab_probe; fi
    if [[ "$mode" == pack-vocab-*-x[23] ]]; then
        steps=24
        options+=(--cached-align-epoch-updates)
        if [[ "$mode" == *-b32-x3 ]]; then
            accumulate=3
        else
            batch=48
            accumulate=2
        fi
    fi
    if [[ "$mode" == pack-vocab-*-profile ]]; then
        module=qwen_cot_rocprof_probe
        export COT_PROFILE_FIRST_STEP=25 ROCPROFILER_START_DISABLED=1
        if [[ "$mode" == pack-vocab-sparse-profile ]]; then export COT_PROFILE_SPARSE=1; fi
        mkdir -p "$out/trace"
        launcher=(rocprofv3 --kernel-trace --marker-trace --memory-copy-trace -f csv -d "$out/trace" -- "$py" -u)
    fi
    if [[ "$mode" == pack-vocab-*-writer* ]]; then options+=(--cached-pack-writer); fi
fi
export PYTORCH_ALLOC_CONF=expandable_segments:True
test ! -e "$out/$mode"
if [[ "$mode" != pack-vocab-*-profile ]]; then launcher=("$py" -u "${launcher[@]}"); fi
timeout --kill-after=12s 450s "${launcher[@]}" -m "$module" \
    --arm dynamic --model "$root/models/Qwen3.5-0.8B" --data "$cache" \
    --out "$out/$mode" --init-weights "$pilot/train-1b-pair/model-only/dynamic.pt" \
    --steps "${STEPS:-$steps}" --batch "$batch" --accumulate "$accumulate" --dev-rows "${COT_DEV_ROWS:-$dev_rows}" \
    --deep-warmup 0 --short-ramp 1 --log-every 1 --fla-conv --compile-writer --compile-reader "${options[@]}"

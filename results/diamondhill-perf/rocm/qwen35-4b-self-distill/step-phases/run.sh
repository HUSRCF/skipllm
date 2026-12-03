#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

run=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=/media/PM4500/skipllm
pilot="$root/qwen35-reader-pilot"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export PYTHONPATH="$run/code:$pilot/deps/fla-0.6.0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export ROCR_VISIBLE_DEVICES="${1:-0,1,2,3}"
IFS=, read -ra devices <<< "$ROCR_VISIBLE_DEVICES"
world=${#devices[@]}
trap 'rc=$?; printf "%s\n" "$rc" > "$run/finished"' EXIT

cd "$run"
sha256sum --quiet --check SHA256SUMS
env -u PYTHONPATH amd-smi process --json > "$run/preflight.json"
"$py" - "$ROCR_VISIBLE_DEVICES" <<'PY' > "$run/topology.json"
import json
import os
import subprocess
import sys
import torch

physical = [int(item) for item in sys.argv[1].split(',')]
devices = json.loads(subprocess.check_output(['rocm-smi', '--showbus', '--json'], text=True))
smi_env = {key: value for key, value in os.environ.items() if key not in {'PYTHONPATH', 'PYTHONSAFEPATH'}}
smi = json.loads(subprocess.check_output(['amd-smi', 'list', '--json'], text=True, env=smi_env))
by_bdf = {card['bdf'].lower(): card['gpu'] for card in smi}
processes = {card['gpu']: card['process_list'] for card in json.load(open('preflight.json'))}
for device in physical:
    bdf = devices[f'card{device}']['PCI Bus'].lower()
    if any(isinstance(item.get('process_info'), dict) for item in processes[by_bdf[bdf]]):
        raise SystemExit(f'GCD {device} is busy')
print(json.dumps(dict(hip=physical, devices=[torch.cuda.get_device_name(i) for i in range(len(physical))])))
PY

bench() {
    local name=$1
    shift
    timeout --kill-after=15s 18m "$py" -m torch.distributed.run --standalone --nproc-per-node="$world" \
        -m native_reader_qwen35_pilot_speed \
        --model "$root/models/Qwen3.5-4B" --data "$pilot/data-1b-t512" --out "$run/$name.json" \
        --zero-optimizer \
        --route-objective teacher-boundary --route-writer-grad --route-deep-rate .30 --route-group-rows 2 \
        --warm 4 --steps 10 \
        --dev-rows 8 --dev-batch 2 "$@" > "$run/$name.log" 2>&1
}

case "${2:-pair}" in
    pair)
        bench baseline --native-mode dyn20_32 --batch 2 --accumulate 2 --chunk 256
        bench candidate --native-mode dyn20_32 --batch 2 --accumulate 2 --chunk 512 \
            --no-vocab-checkpoint --joint-vocab --fla-conv --parity
        ;;
    static)
        bench static24 --native-mode static24_l1_16_l25_32 --batch 2 --accumulate 2 --chunk 512 \
            --no-vocab-checkpoint --fla-conv --parity
        ;;
    bucket)
        bench unbucketed --native-mode dyn20_32 --batch 2 --accumulate 2 --chunk 256
        bench bucketed --native-mode dyn20_32 --batch 2 --accumulate 2 --chunk 256 --zero-bucket-params
        bench vocab-512 --native-mode dyn20_32 --batch 2 --accumulate 2 --chunk 512 \
            --zero-bucket-params --no-vocab-checkpoint --joint-vocab --parity
        ;;
    memory)
        bench static24 --native-mode static24_l1_16_l25_32 --batch 2 --accumulate 2 --chunk 256 --zero-bucket-params
        bench batch4-checkpoint --native-mode dyn20_32 --batch 4 --accumulate 1 --chunk 512 \
            --zero-bucket-params --joint-vocab --parity-microbatch 2
        ;;
    triplet)
        bench three-heads --native-mode dyn20_32 --math-probe "$run/math-probe.npz" \
            --batch 2 --accumulate 2 --chunk 512 --zero-bucket-params --no-vocab-checkpoint
        bench joint-head --native-mode dyn20_32 --math-probe "$run/math-probe.npz" \
            --batch 2 --accumulate 2 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab --parity
        ;;
    packed)
        bench padded --native-mode dyn20_32 --math-probe "$run/math-probe.npz" --fla-conv \
            --batch 2 --accumulate 2 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab
        bench packed --native-mode dyn20_32 --math-probe "$run/math-probe.npz" --fla-conv --pack-native-middle \
            --batch 2 --accumulate 2 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab --parity
        bench checkpoint-middle --native-mode dyn20_32 --math-probe "$run/math-probe.npz" --fla-conv \
            --batch 4 --accumulate 1 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab \
            --checkpoint-native-middle
        ;;
    trim)
        options=(--native-mode dyn20_32 --math-probe "$run/math-probe.npz" --batch 2 --accumulate 2
                 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab)
        bench fla-512 "${options[@]}" --fla-conv --parity
        bench torch-512 "${options[@]}"
        bench fla-trim64 "${options[@]}" --fla-conv --math-trim-multiple 64
        ;;
    gdn|gdn-reverse)
        options=(--native-mode dyn20_32 --math-probe "$run/math-probe.npz" --batch 2 --accumulate 2
                 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab --fla-conv)
        if [[ "$2" == gdn ]]; then
            bench baseline "${options[@]}"
            bench gva-value-first "${options[@]}" --native-gdn gva-value-first --parity
        else
            bench gva-value-first "${options[@]}" --native-gdn gva-value-first --parity
            bench baseline "${options[@]}"
            bench value-first "${options[@]}" --native-gdn value-first --parity
        fi
        ;;
    cached-teacher)
        options=(--native-mode dyn20_32 --math-probe "$run/math-probe.npz" --batch 2 --accumulate 2
                 --chunk 512 --zero-bucket-params --no-vocab-checkpoint --joint-vocab --fla-conv)
        bench cached "${options[@]}" --math-teacher-cache "$run/teacher-targets.npz"
        bench online "${options[@]}"
        ;;
    diagnose)
        options=(--native-mode dyn20_32 --math-probe "$run/math-probe.npz" --batch 2 --chunk 512
                 --zero-bucket-params --no-vocab-checkpoint --joint-vocab --stage-timing
                 --warm 2 --steps 5 --dev-rows 0)
        bench fla-accum2 "${options[@]}" --fla-conv --accumulate 2
        bench fla-accum8 "${options[@]}" --fla-conv --accumulate 8
        bench torch-accum2 "${options[@]}" --accumulate 2
        ;;
    *) exit 2 ;;
esac

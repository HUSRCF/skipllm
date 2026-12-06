#!/usr/bin/env bash
# Time and validate a backward candidate with the same 128 cached-CoT updates per arm.
set -euo pipefail
cd -- "$(dirname -- "$0")"
trap 'printf "%s\n" "$?" > finished' EXIT
root=/media/PM4500/skipllm
perf="$root/diamondhill-perf"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export ROCR_VISIBLE_DEVICES=0 PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$PWD:$perf/code/qwen-cot-sparse-vocab-v1:$perf/code/qwen-cached-train-v3:$root/qwen35-reader-pilot/deps/fla-0.6.0"
candidate=${1:-saved}
case "$candidate" in saved|masked-gold|retained-fla|state-fla) ;; *) exit 2 ;; esac
case "${2:-forward}" in
    forward) arms=(dense "$candidate") ;;
    reverse) arms=("$candidate" dense) ;;
    *) exit 2 ;;
esac

for arm in "${arms[@]}"; do
    env -u PYTHONPATH -u PYTHONSAFEPATH amd-smi process -g 2 3 --json |
        "$py" -c 'import json, sys; cards = json.load(sys.stdin); assert len(cards) == 2 and not any(isinstance(p["process_info"], dict) for card in cards for p in card["process_list"])'
    timeout --kill-after=12s 6m "$py" -P -c '
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

import torch

import native_reader_qwen35_pilot as pilot
from qwen_cot_sparse_vocab_probe import cached_masked_gold_terms, cached_saved_terms

arm = sys.argv.pop(1)
candidate = {"dense": None, "saved": cached_saved_terms, "masked-gold": cached_masked_gold_terms,
             "retained-fla": None, "state-fla": None}[arm]

def checksum(tensors):
    checksum = hashlib.sha256()
    for tensor in tensors:
        data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        checksum.update(memoryview(data))
    return checksum.hexdigest()

def audit_save(path, model, opt, step, _design):
    parameters = list(model.parameters())
    state = [opt.state[p] for p in parameters]
    result = {"step": step, "weights": checksum(parameters),
              "gradients": checksum(p.grad for p in parameters),
              "moments": {name: checksum(value[name] for value in state)
                          for name in ("exp_avg", "exp_avg_sq", "step")}}
    path.with_name("update-audit.json").write_text(json.dumps(result, indent=2) + "\n")

def retain_teacher_delta(teacher, mode):
    from qwen_fla_retain_probe import retained_delta_scope

    configure_delta(teacher, mode)
    blocks = [layer.linear_attn for layer in teacher.layers if hasattr(layer, "linear_attn")]
    retention = "state" if arm == "state-fla" else "all"
    select, _, source_hash = scope.enter_context(retained_delta_scope(blocks, track=False, retention=retention))
    select(True)
    print(json.dumps({"retained_fla": True, "retention": retention, "source_sha256": source_hash,
                      "delta_blocks": len(blocks)}), flush=True)
    return "fla.ops.gated_delta_rule.chunk_retained" + ("_state" if retention == "state" else "")

with ExitStack() as scope:
    scope.enter_context(patch.object(pilot, "save", audit_save))
    if arm in ("retained-fla", "state-fla"):
        configure_delta = pilot.configure_delta_kernel
        scope.enter_context(patch.object(pilot, "configure_delta_kernel", retain_teacher_delta))
    pilot.main(cached_vocab_terms=candidate)
' "$arm" --arm dynamic --model "$root/models/Qwen3.5-0.8B" \
        --init-weights "$root/qwen35-reader-pilot/train-1b-pair/model-only/dynamic.pt" \
        --data "$perf/runs/parity-qwen-cot-real/cache" --out "$PWD/$arm" --steps 128 --seconds 290 \
        --batch 32 --accumulate 1 --chunk 4096 --deep-warmup 0 --short-ramp 1 --lr 0.0001 \
        --cached-pack-reader --cached-loss-group-rows 8 --cached-merge-vocab --cached-trim-multiple 128 \
        --compile-vocab --compile-writer --compile-reader --fla-conv --joint-vocab --no-vocab-checkpoint \
        --route-objective teacher-boundary --route-writer-grad --route-deep-rate 0.31 --dev-rows 64 \
        --eval-every 32 --log-every 1 > "$arm.log" 2>&1
done

#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
base=runs/parity-qwen-fla-chunks/native-smoke
pilot=/media/PM4500/skipllm/qwen35-reader-pilot
hip=${HIP_DEVICE:-6}
chunk=${TOKEN_CHUNK:-4096}
batch=$((chunk / 512))
case "$hip" in
    0) smi=(2 3) ;;
    4) smi=(6 7) ;;
    6) smi=(4 5) ;;
    *) exit 2 ;;
esac
variant=bf16
if [[ "${SCREENED:-0}" == 1 ]]; then
    variant=screened
    base="runs/parity-qwen-fla-chunks/native-screened-smoke-hip$hip"
fi
if [[ "$chunk" != 4096 ]]; then base="$base-chunk$chunk"; fi
export ROCR_VISIBLE_DEVICES="$hip" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="${QWEN_NATIVE_CODE:-$PWD/code/qwen-fla-native}:$PWD/code/qwen-fla-chunks:$PWD/code:$pilot/deps/fla-0.6.0"
if [[ "${VERIFY_ONLY:-0}" != 1 ]]; then
    amd-smi process -g "${smi[@]}" --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
    mkdir "$base"
    for label in reference "$variant"; do
        extra=()
        if [[ "$label" == bf16 || "$variant" == screened ]]; then extra+=(--teacher-topk-bf16); fi
        if [[ "$label" == screened ]]; then extra+=(--teacher-topk-screened); fi
        timeout --kill-after=12s 280s "$py" -m native_reader_qwen35_pilot \
            --arm dynamic --model /media/PM4500/skipllm/models/Qwen3.5-0.8B --data "$pilot/data" \
            --out "$base/$label" --batch "$batch" --accumulate 1 --steps 4 --seconds 240 \
            --deep-warmup 0 --short-ramp 1 --route-writer-grad --route-objective teacher-boundary \
            --topk 64 --chunk "$chunk" --eval-every 4 --save-every 4 --log-every 1 --dev-rows "$batch" \
            --compile-reader --compile-vocab --no-vocab-checkpoint --joint-vocab \
            --fla-conv --compile-writer --compile-teacher "${extra[@]}" >"$base/$label.log" 2>&1
    done
fi
"$py" - "$base" "$variant" <<'PY'
import json
from pathlib import Path
import sys
import torch

base = Path(sys.argv[1])
variant = sys.argv[2]
a, b = (torch.load(base / label / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
        for label in ("reference", variant))
assert a["step"] == b["step"] == 4
changed_option = "teacher_topk_screened" if variant == "screened" else "teacher_topk_bf16"
assert b["design"].pop(changed_option) is True
assert a["design"] == b["design"]
assert a["model"].keys() == b["model"].keys()
assert all(torch.equal(value, b["model"][key]) for key, value in a["model"].items())
x, y = (obj["optimizer"] for obj in (a, b))
assert x["param_groups"] == y["param_groups"] and x["state"].keys() == y["state"].keys()
for key, moments in x["state"].items():
    assert moments.keys() == y["state"][key].keys()
    assert all(torch.equal(value, y["state"][key][name]) for name, value in moments.items())
unstable = {"wall", "memory_gib", "tokens_per_second"}
curves = [[{k: v for k, v in json.loads(line).items() if k not in unstable}
           for line in (base / label / "curve.jsonl").read_text().splitlines()]
          for label in ("reference", variant)]
assert len(curves[0]) == 4 and curves[0] == curves[1]
for step in (0, 4):
    assert (base / "reference" / f"dev-step-{step}.json").read_bytes() == (
        base / variant / f"dev-step-{step}.json").read_bytes()
(base / "verification.json").write_text(json.dumps({"steps": 4, "matching_model": True,
    "matching_optimizer": True, "matching_training": True, "matching_validation": True,
    "changed_option": changed_option}, indent=2) + "\n")
PY

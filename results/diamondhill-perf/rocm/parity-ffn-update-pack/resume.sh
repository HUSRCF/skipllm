#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
root=runs/parity-ffn-update-pack/resume-native
export ROCR_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONPATH="$PWD/code/ffn-stage-native:$PWD/code/vocab-mixed-production:$PWD/code/query-rope-native:$PWD/code/query-rope-fusion:$PWD/code/attention-wide-exact:$PWD/code/serial-kv-production:$PWD/code/tail-micro-validation:$PWD/code"
amd-smi process -g 2 3 --json | "$py" -c 'import json,sys; g=json.load(sys.stdin); assert len(g)==2 and not any(isinstance(p["process_info"],dict) for d in g for p in d["process_list"])'
mkdir "$root"
train=(--data validation-data-16m --layers 36 --dynamic --deep-only-steps 0
    --router-group-rows 8 --compile-projections --compile-head --wave64-swiglu --stream-vocab-head --wave64-query-rope
    --micro 32 --batch-rows 128 --head-chunk 16384 --seed 379 --steps 4 --warm-steps 1 --stable-steps 3
    --log-every 1 --eval-every 4 --save-every 4 --memory-gib 56
    --tuning-table runs/parity-ffn-strides/padded.csv --wave64-padded-ffn --wave64-stage-ffn-weights --aotriton-sequence-output
    --aotriton-split-library runs/parity-attention-layout-gcd6/liblayout.so --gfx90a-attention wave64-serial-kv
    --packed-vocab-library runs/parity-vocab-fused-exact/libfused.so)
launch=(timeout --kill-after=12s 300s "$py" -m torch.distributed.run --standalone --nproc-per-node=1 --module native_reader_web_train)
"${launch[@]}" "${train[@]}" --out "$root/control" > "$root/control.log" 2>&1
touch "$root/pause"
"${launch[@]}" "${train[@]}" --out "$root/interrupted" --pause-file "$root/pause" > "$root/interrupted.log" 2>&1
"$py" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["step"]==1 and r["paused"]' "$root/interrupted/checkpoint.json"
rm "$root/pause"
"${launch[@]}" "${train[@]}" --out "$root/interrupted" --pause-file "$root/pause" > "$root/resumed.log" 2>&1
"$py" - "$root" <<'PY'
import json
from pathlib import Path
import sys
import torch

root = Path(sys.argv[1])
control, resumed = (torch.load(root / name / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
                    for name in ("control", "interrupted"))
assert control["step"] == resumed["step"] == 4
assert control["design"] == resumed["design"]
assert control["model"].keys() == resumed["model"].keys()
assert not any("_ffn_staged_" in key for key in resumed["model"])
assert all(torch.equal(value, resumed["model"][key]) for key, value in control["model"].items())
a, b = (run["optimizer"] for run in (control, resumed))
assert a["param_groups"] == b["param_groups"] and a["state"].keys() == b["state"].keys()
for key, moments in a["state"].items():
    assert moments.keys() == b["state"][key].keys()
    assert all(torch.equal(value, b["state"][key][name]) for name, value in moments.items())
metrics = ("step", "deep_ce", "short_ce", "router_bce", "grad_norm")
curves = [[json.loads(line) for line in (root / name / "curve.jsonl").read_text().splitlines()]
          for name in ("control", "interrupted")]
assert len(curves[0]) == len(curves[1]) == 4
assert all(all(x[k] == y[k] for k in metrics) for x, y in zip(*curves, strict=True))
assert (root / "control" / "dev.jsonl").read_bytes() == (root / "interrupted" / "dev.jsonl").read_bytes()
(root / "verification.json").write_text(json.dumps({"paused_at": 1, "completed": 4, "matching_model": True,
    "matching_optimizer": True, "matching_training": True, "matching_validation": True,
    "staging_buffers_excluded_from_checkpoint": True}, indent=2) + "\n")
PY

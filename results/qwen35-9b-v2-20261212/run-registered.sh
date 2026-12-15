#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exec 9>registered-controller.lock
flock -n 9
while ! test -s ../final-inputs.SHA256; do
  sleep 30
done
(cd .. && sha256sum --check --quiet final-inputs.SHA256)
test -e data || ln -s ../data data
test -s final-inputs.SHA256 || sha256sum code/SHA256SUMS schedule.json data/sft-data-manifest.json \
  ../gsm1k-seal.json ../replay-staged/replay-manifest.json > final-inputs.SHA256
sha256sum --check --quiet final-inputs.SHA256
bash train-diamondhill.sh smoke
/home/pc/anaconda3/envs/gemma4-cpu/bin/python - <<'PY'
import json
from pathlib import Path

bench=json.loads(Path("smoke-ckpt-512/benchmark.json").read_text())
sec=bench["seconds"]/bench["timed_steps"]
peak=bench["max_reserved_gib"]
result={"seconds_per_update":sec,"reserved_gib":peak,"sft_hours":3916*sec/3600,
        "speed_gate":17.0,"memory_gate_gib":59.0,"passed":sec<=17.0 and peak<59.0}
p=Path("smoke-gate.json")
t=p.with_suffix(".tmp")
t.write_text(json.dumps(result,indent=2)+"\n")
t.replace(p)
print(json.dumps(result),flush=True)
raise SystemExit(0 if result["passed"] else 42)
PY
tmux new-session -d -s skipllm-9b-v2-dynamic 'bash train-diamondhill.sh dynamic >>dynamic-controller.log 2>&1'
tmux new-session -d -s skipllm-9b-v2-controls 'bash train-diamondhill.sh controls >>controls-controller.log 2>&1'

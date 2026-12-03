#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
trap 'rc=$?; printf "%s\n" "$rc" > job-exit' EXIT
sha256sum --quiet --check UPLOADSUMS
source=/media/PM4500/skipllm/diamondhill-perf/runs/qwen35-4b-sft-pair-20261203t170849z
mkdir preflight training
cp -r "$source/fixture" preflight/
cp -r sft-pair.sh code preflight/
(cd preflight && sha256sum sft-pair.sh fixture/* code/*.py > SHA256SUMS)
(cd preflight && SFT_PAIR_STEPS=6 SFT_PAIR_WARMUP=2 bash sft-pair.sh 0,1,2,3 joint-head) || true
variant=$(python3 - <<'PY'
from pathlib import Path
import json
p=Path('preflight')
base=p/'separate/benchmark.json'; test=p/'joint/benchmark.json'
if not base.exists():
    raise SystemExit('The verified separate SFT preflight failed')
mode='separate'; record=dict(mode=mode,reason='joint_preflight_unavailable')
if test.exists():
    a=json.loads(base.read_text()); b=json.loads(test.read_text())
    x=[json.loads(line) for line in (p/'separate/curve.jsonl').read_text().splitlines()]
    y=[json.loads(line) for line in (p/'joint/curve.jsonl').read_text().splitlines()]
    aliases=('math_deep_ce','math_inter_ce','fineweb_1024_ce')
    max_diff=max(abs(u[k]-v[k]) for u,v in zip(x,y,strict=True) for k in aliases)
    gain=b['supervised_tokens_per_second']/a['supervised_tokens_per_second']-1
    if b['max_reserved_gib'] < 60 and max_diff < .002 and gain > 0:
        mode='joint'
    record=dict(mode=mode, max_ce_difference=max_diff, gain=gain, reserved_gib=b['max_reserved_gib'],
                same_sampled_weights=b['sampled_weights_sha256']==a['sampled_weights_sha256'])
Path('decision.json').write_text(json.dumps(record,indent=2)+'\n')
print(mode)
PY
)
cp -r sft-pair.sh code training/
mv registered training/
(cd training && sha256sum sft-pair.sh registered/* code/*.py > SHA256SUMS)
(cd training && SKIPLLM_SFT_VARIANT="$variant" bash sft-pair.sh 0,1,2,3 registered)

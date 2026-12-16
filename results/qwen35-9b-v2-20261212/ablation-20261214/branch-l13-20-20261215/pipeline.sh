#!/bin/bash
# One experiment. No submission of a complete Stage 2.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
exec 7>train-schedule.lock
flock -n 7
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
scheduled=$(TZ=America/Chicago date --date='2026-12-15 11:59:00' +%s)
report_exit(){
    result=$?
    echo "$(date -Is) EXIT $result"
}
trap report_exit EXIT
phase_step(){
    python3 -I -B -S - "$1" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])/'resume'/'latest.json'
print(json.loads(p.read_bytes())['progress']['step'] if p.exists() else 0)
PY
}
wait_for(){
    local seconds
    seconds=$(($1-$(date +%s)))
    if ((seconds>0));then sleep "$seconds";fi
}
echo "Queued $(date -Is) target $scheduled"
sha256sum --strict --quiet -c PIPELINE.SHA256
python3 -I -B verify_stage.py smoke
wait_for "$((scheduled-38))"
exec 9>pipeline.lock
flock -w 300 9
sha256sum --strict --quiet -c PIPELINE.SHA256
bash check-inputs.sh
python3 -I -B -S check-host.py
wait_for "$scheduled"
date -Is
if [[ -f complete.json ]];then exit 0;fi
seam=seam-l13_20
if [[ ! -e "$seam/done.json" ]];then
    if (( $(phase_step "$seam") < 400 )); then
        bash train.sh warm-a
    fi
    if (( $(phase_step "$seam") == 400 )); then
        python3 -I -B verify_stage.py boundary
    fi
    test -s "$seam/boundary-400/latest.json"
    bash train.sh warm-b
fi
numactl --cpunodebind=1 --preferred=1 "$py" -I -B verify_stage.py seam
if (( $(phase_step align-800) < 800 )); then
    if [[ -s tuning/selected/SIGNED.SHA256 ]]; then
        sha256sum --quiet -c --strict tuning/selected/SIGNED.SHA256
        echo "Selected tested settings"
        bash tuning/selected/align.sh align
    else
        echo "Reference settings"
        bash train.sh align
    fi
fi
numactl --cpunodebind=1 --preferred=1 "$py" -I -B verify_stage.py align

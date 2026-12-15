#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>finish.lock
flock -n 9
while tmux has-session -t '=skipllm-gpqa-cap-format' 2>/dev/null; do sleep 8; done
test "$(find four-v1 four-v2 native-v1 native-v2 -name done.json | wc -l)" = 8
bash score.sh
python -B report.py
sha256sum inputs.py inventory.json plan.json worker.py dispatch.py check-format.py score.sh score-diagnostic.py report.py finish.sh README.md summary.json items.csv */*/recipe.json */*/done.json */*/progress.jsonl > SHA256SUMS.tmp
mv -T SHA256SUMS.tmp SHA256SUMS
sha256sum -c --strict --quiet SHA256SUMS
date -Is

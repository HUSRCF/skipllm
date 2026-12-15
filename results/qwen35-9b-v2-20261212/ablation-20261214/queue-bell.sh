#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while tmux has-session -t '=native-v2-main' 2>/dev/null; do
    if [[ $(find ../evaluation-v2-controls/arms/native32/decode -name raw.jsonl 2>/dev/null | wc -l) == 32 ]]; then break; fi
    sleep 20
done
exec bash bell-local.sh

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > overall-threshold' EXIT
python3 instrument.py
status=0
for spec in normal-before normal-1536 normal-after stress-1536; do
  data=4096
  args=()
  if [[ "$spec" == stress-* ]]; then data=4096-stress; fi
  if [[ "$spec" == *-1536 ]]; then args=(--checkpoint-interleaved-threshold 1536); fi
  if ! bash run_context.sh 4096 "$data" "$spec" 9 "${args[@]}"; then status=1; fi
done
exit "$status"

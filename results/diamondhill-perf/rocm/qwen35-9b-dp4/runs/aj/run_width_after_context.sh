#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
trap 'status=$?; printf "%s\n" "$status" > width-finished' EXIT
parent=$1
while kill -0 "$parent" 2>/dev/null && [[ ! -s finished ]]; do
  sleep 8
done
[[ $(cat finished) == 0 ]]
overall=0
for fixture in 2048-stress 2048; do
  budget=9
  if [[ $(cat "$fixture-all.exit") != 0 ]]; then
    [[ $(cat "$fixture-all-budget7.exit") == 0 ]]
    budget=7
  fi
  printf '%s Starting width comparison for %s at %s GiB\n' "$(date -u +%FT%TZ)" "$fixture" "$budget"
  if ! bash width/run_context.sh 2048 "$fixture" "$fixture-width" "$budget"; then
    overall=1
  fi
done
exit "$overall"

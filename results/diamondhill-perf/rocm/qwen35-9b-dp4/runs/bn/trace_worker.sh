#!/usr/bin/env bash
set -euo pipefail
python_bin=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
if [[ ${LOCAL_RANK:-} == 0 ]]; then
    exec rocprofv3 --selected-regions --kernel-trace --marker-trace --stats --output-format csv \
      --output-directory "$REPLAY_TRACE_DIR" -- "$python_bin" "$@"
fi
exec "$python_bin" "$@"

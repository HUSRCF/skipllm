retry_dir="$run_dir/checkpoint-io-retry"
(cd "$retry_dir" && sha256sum --strict --check --quiet SHA256SUMS)
SKIPLLM_CHECKPOINT_IO_SHA256=$(sha256sum "$retry_dir/qwen_sft_resume.py")
export SKIPLLM_CHECKPOINT_IO_SHA256="${SKIPLLM_CHECKPOINT_IO_SHA256%% *}"
export PYTHONPATH="$retry_dir:$PYTHONPATH"
"$py" -c '
import importlib.util
from pathlib import Path
import sys

expected = Path(sys.argv[1]).resolve()
sys.path.insert(0, sys.argv[2])
origin = Path(importlib.util.find_spec("qwen_sft_resume").origin).resolve()
if origin != expected:
    raise SystemExit(f"Checkpoint retry module did not activate: {origin}")
' "$retry_dir/qwen_sft_resume.py" "$run_dir/code"
printf '[checkpoint] Bounded write retries enabled, module SHA256 %s\n' "$SKIPLLM_CHECKPOINT_IO_SHA256"

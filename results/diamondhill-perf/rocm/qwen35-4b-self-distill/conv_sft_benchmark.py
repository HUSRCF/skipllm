"""Run the ordinary SFT worker with the experimental Conv1d backward."""

from pathlib import Path
from runpy import run_path

import qwen_native_skip_sft
from native_reader_qwen35_pilot import qwen_kernels


if __name__ == "__main__":
    audit = run_path(str(Path(__file__).with_name("conv-audit.py")))
    qwen_kernels.causal_conv1d_fn = audit["stock_forward_fla_backward"]
    qwen_native_skip_sft.main()

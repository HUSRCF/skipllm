"""Run the ordinary SFT worker with the experimental Conv1d backward."""

import sys

import qwen_native_skip_sft


if __name__ == "__main__":
    sys.argv.append("--fla-conv-backward")
    qwen_native_skip_sft.main()

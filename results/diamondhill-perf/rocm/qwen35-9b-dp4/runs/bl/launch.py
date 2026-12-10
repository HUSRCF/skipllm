"""Stage the combined 4096 benchmark from a clean paired-forward snapshot."""

from pathlib import Path
from subprocess import run
import tarfile
from tempfile import TemporaryFile


def main():
    experiment = Path(__file__).resolve().parent
    runs = experiment.parent
    probe = runs.parent
    source = probe.parents[1]
    files = [
        experiment / "instrument_combined.py",
        experiment / "run_combined.sh",
        runs / "ax" / "eager_rms.py",
        runs / "ax" / "rms_training.py",
        runs / "aw" / "eager_swiglu.py",
        runs / "aw" / "swiglu_training.py",
        probe / "hard_ce_probe.py",
        source / "qwen_sparse_kl_train_probe.py",
        source / "qwen_sparse_kl_backward_probe.py",
    ]
    command = r"""
set -euo pipefail
runs=/media/P4501/skipllm-runs
base=$runs/qwen35-9b-grouped-forward-20261207bk
test "$(cat "$base/overall-training")" = 0
run_dir=$(mktemp -d "$runs/qwen35-9b-combined-4096-20261207bl.XXXXXX")
cd "$run_dir"
cp -a "$base"/{data,run_context.sh,qwen_native_skip_sft.py,qwen_native_skip.py,qwen_replay_vocab.py,qwen_sft_resume.py,qwen_tiled_adamw.py,qwen_zero.py,native_reader_qwen35.py,native_reader_qwen35_pilot.py} .
tar -xf -
bash -n run_combined.sh
nohup bash run_combined.sh > combined-wrapper.log 2>&1 < /dev/null &
printf '%s\n' "$!" > combined.pid
printf '%s\n' "$run_dir"
"""
    with TemporaryFile() as bundle:
        with tarfile.open(fileobj=bundle, mode="w") as tar:
            for file in files:
                tar.add(file, arcname=file.name)
        bundle.seek(0)
        run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "DiamondHill", command],
            stdin=bundle, check=True)


if __name__ == "__main__":
    main()

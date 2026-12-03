"""Run matched TorchTitan and ReaderLM cases when a local 4090 becomes idle."""

import json
import os
import subprocess
import sys
from pathlib import Path


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FLA = ROOT / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
sys.path.insert(0, str(ROOT))

from native_reader_gpu_availability import TIMING_GPU_BUSY, TIMING_GPU_ENV, run_on_idle_4090


CASES = (
    ("native-micro4", ("--micro", "4", "--accumulate", "4")),
    ("native-compiled4", ("--micro", "4", "--accumulate", "4", "--compile-blocks")),
    ("native-compiled8", ("--micro", "8", "--accumulate", "2", "--compile-blocks")),
    ("native-micro16", ("--micro", "16")),
    ("native-compiled16", ("--micro", "16", "--compile-blocks")),
    ("native-compiled16-repeat", ("--micro", "16", "--compile-blocks")),
    ("native-compiled16-32k", ("--micro", "16", "--accumulate", "2", "--compile-blocks")),
    ("native-compiled16-48k", ("--micro", "16", "--accumulate", "3", "--compile-blocks")),
    ("native-dynamic8", ("--layers", "36", "--dual", "--micro", "8", "--accumulate", "2", "--compile-blocks")),
    ("titan-b8-eager", ("--model", "titan", "--micro", "8")),
    ("titan-b8-regional", ("--model", "titan", "--micro", "8", "--compile-blocks")),
    ("titan-b16-regional", ("--model", "titan", "--micro", "16", "--compile-blocks")),
    ("titan-b16-real-rope", ("--model", "titan", "--micro", "16", "--compile-blocks", "--real-rope")),
    ("titan-b16-real-rope-32k", ("--model", "titan", "--micro", "16", "--compile-blocks", "--real-rope", "--accumulate", "2")),
    ("qwen-b2-base", ("--batch", "2", "--accumulate", "4", "--chunk", "256")),
    ("qwen-b2-compiled", ("--batch", "2", "--accumulate", "4", "--chunk", "256", "--compile-reader", "--compile-vocab")),
    ("qwen-b4-compiled", ("--batch", "4", "--accumulate", "2", "--chunk", "256", "--compile-reader", "--compile-vocab")),
)


def run_cases():
    directory = OUT / "4090"
    directory.mkdir(exist_ok=True)
    for name, options in CASES:
        output = directory / f"{name}.json"
        if output.is_file():
            continue
        if name.startswith("qwen-"):
            model_root = Path("/data/zhuoxu/models/qwen3.5")
            command = [sys.executable, "-u", str(ROOT / "native_reader_qwen35_pilot_speed.py"),
                       "--model", str(model_root / "Qwen3.5-0.8B"), "--data", "/data/zhuoxu/datasets/skipllm-qwen35-reader-1b-t512",
                       "--weights", str(model_root / "reader-pilot-mi250-36864/dynamic.pt"), "--no-vocab-checkpoint",
                       "--route-objective", "teacher-boundary", "--route-writer-grad", "--steps", "20", "--warm", "5"]
        else:
            command = [sys.executable, "-u", str(ROOT / "native_reader_training_bench.py"), "--compile-head",
                       "--steps", "32", "--warm", "6"]
        command.extend(("--out", str(output), *options))
        logfile = directory / f"{name}.log"
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (OUT / "runtime-v022", FLA))))
        with logfile.open("a") as log:
            print(json.dumps(command), file=log, flush=True)
            try:
                completed = subprocess.run(command, stdout=log, stderr=log, timeout=540, cwd=ROOT, env=environment)
            except subprocess.TimeoutExpired:
                print(f"{name} reached its 540-second limit. See {logfile}", flush=True)
                continue
        if completed.returncode == TIMING_GPU_BUSY:
            raise SystemExit(TIMING_GPU_BUSY)
        if completed.returncode:
            print(f"{name} exited with status {completed.returncode}. See {logfile}", flush=True)
        else:
            result = json.loads(output.read_text())
            print(f"{name} {result['tokens_per_second']:.1f} tokens/s on {os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)


if __name__ == "__main__":
    if TIMING_GPU_ENV in os.environ:
        run_cases()
    else:
        environment = dict(os.environ, OMP_NUM_THREADS="1",
                           OPENBLAS_NUM_THREADS="1", TORCHINDUCTOR_COMPILE_THREADS="4")
        run_on_idle_4090([sys.executable, "-u", __file__], (7, 3, 4, 5, 6), environment,
                         queue_seconds=3 * 3600, run_seconds=3 * 3600)

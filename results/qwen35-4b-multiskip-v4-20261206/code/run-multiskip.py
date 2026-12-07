"""Preflight and fit the cold-start four-tier Qwen3.5-4B arm on DiamondHill HIP 4–7."""

import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from qwen_sft_resume import write_manifest
from teacher_rollouts import digest


CODE = Path(__file__).resolve().parent
RUN = CODE.parent
ROOT = RUN.parents[1]
BASE = RUN.parent / "qwen35-4b-v4-scalemax-20261205"
DATA = BASE / "tokenized"
MODEL = ROOT / "models/Qwen3.5-4B"
FLA = ROOT / "qwen35-reader-pilot/deps/fla-0.6.0"
CALIBRATION = RUN / "calibration/clean-subval-selection.json"
GROUP = (4, 5, 6, 7)
MODE = "dyn20_24_28_32"
SEAM_STEPS, TRAIN_STEPS = 300, 2706
QUOTAS = (0.48, 0.30, 0.12)


def read(path):
    return json.loads(path.read_text())


def verify_inputs():
    driver = importlib.import_module("run-diamondhill")
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=CODE, check=True)
    original = read(BASE / "validated-inputs.json")
    plan = read(BASE / "training-plan.json")
    manifest_sha = digest(DATA / "sft-data-manifest.json")
    manifest = read(DATA / "sft-data-manifest.json")
    if (manifest_sha != plan["data_manifest_sha256"] or manifest_sha != original["tokenized_manifest_sha256"]
            or manifest["train_questions"] != 86636 or plan["stage2_steps"] != TRAIN_STEPS):
        raise ValueError("The v4 data or schedule does not match the registered baseline")
    driver.verify_files(DATA, manifest["sha256"])
    driver.verify_files(MODEL, original["stock_model_files"])
    panel = read(CALIBRATION.parent / "panel-manifest.json")["model_selection_subval"]
    if digest(CALIBRATION) != panel["sha256"] or panel["retained"] != 286:
        raise ValueError("The v4 calibration manifest differs from the sealed one")
    if not FLA.is_dir():
        raise FileNotFoundError(FLA)
    baseline_code_sha = digest(BASE / "code/SHA256SUMS")
    if baseline_code_sha != original["code_manifest_sha256"]:
        raise ValueError("The baseline training-code manifest changed")
    receipt = {
        "stock_model_files": original["stock_model_files"],
        "v4_data_manifest_sha256": manifest_sha,
        "baseline_code_manifest_sha256": baseline_code_sha,
        "code_manifest_sha256": digest(CODE / "SHA256SUMS"),
        "calibration_sha256": panel["sha256"], "calibration_questions": panel["retained"],
    }
    path = RUN / "validated-inputs.json"
    if path.is_file() and read(path) != receipt:
        raise ValueError("The four-tier run inputs have changed")
    if not path.exists():
        write_manifest(path, receipt)
    return receipt


def worker_env(initial_sha=None):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    env.update(
        ROCR_VISIBLE_DEVICES="4,5,6,7", PYTHONPATH=os.pathsep.join(map(str, (CODE, FLA, ROOT))),
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1",
        SKIPLLM_INPUT_MANIFEST_SHA256=digest(RUN / "validated-inputs.json"),
        SKIPLLM_CODE_MANIFEST_SHA256=digest(CODE / "SHA256SUMS"),
    )
    if initial_sha:
        env["SKIPLLM_INIT_CHECKPOINT_SHA256"] = initial_sha
    return env


def train(name, *, seam, steps, checkpoint_threshold, benchmark_warmup=None, initial=None, data=DATA):
    driver = importlib.import_module("run-diamondhill")
    out = RUN / name
    out.mkdir(exist_ok=True)
    benchmark = benchmark_warmup is not None
    finished = out / ("benchmark.json" if benchmark else "done.json")
    if finished.is_file():
        result = read(finished)
        expected_steps = steps - benchmark_warmup if benchmark else steps
        if result.get("timed_steps" if benchmark else "total_steps") != expected_steps:
            raise ValueError(f"The existing {name} result has an unexpected step count")
        return result

    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
        str(CODE / "qwen_native_skip_sft.py"), "worker", "--mode", MODE, "--model", str(MODEL),
        "--data", str(data), "--out", str(out), "--epochs", "2", "--max-steps", str(steps),
        "--context", "1024", "--batch-math", "2", "--batch-fineweb", "1", "--math-micro-per-step", "8",
        "--bf16-zero", "--fla-conv-backward", "--precompute-batch-counts", "--precompute-token-indices",
        "--route-deep-rate", ".30", "--math-weight", ".80", "--seed", "3417",
        "--multiskip-checkpoint-threshold", str(checkpoint_threshold), "--multiskip-calibration", str(CALIBRATION),
        "--log-every", "1" if benchmark else "20",
    ]
    if seam:
        cmd.extend(("--seam-only", "--seam-with-math", "--lr", "5e-5", "--lr-min", "5e-6",
                    "--warmup-steps", "30", "--eval-every", "150", "--router-mask-warmup", "50",
                    "--inter-weight", ".45", "--deep-weight", ".40"))
    else:
        cmd.extend(("--lr", "2.5e-5", "--lr-min", "2.5e-6", "--warmup-steps", "120", "--eval-every", "400",
                    "--router-mask-warmup", "1" if benchmark else "100", "--inter-kl-weight", ".20"))
    if benchmark:
        cmd.extend(("--benchmark-warmup", str(benchmark_warmup)))
    elif seam:
        cmd.extend(("--archive-steps", "--resume-every", "150"))
    else:
        cmd.extend(("--archive-steps", "1200", "2000", "--resume-every", "800"))
    initial_sha = digest(initial) if initial else None
    if initial:
        cmd.extend(("--init-checkpoint", str(initial)))

    launch = {
        "argv": cmd, "hip_indices": list(GROUP), "initial_checkpoint_sha256": initial_sha,
        "data_manifest_sha256": digest(data / "sft-data-manifest.json"),
    }
    record = out / "launch.json"
    if record.is_file() and read(record) != launch:
        raise ValueError(f"The existing {name} launch recipe differs")
    if not record.exists():
        write_manifest(record, launch)
    driver.note(f"Starting {name} on HIP {GROUP}")
    with (out / "train.log").open("a", buffering=1) as log:
        subprocess.run(cmd, cwd=ROOT, env=worker_env(initial_sha), stdout=log, stderr=subprocess.STDOUT, check=True)
    result = read(finished)
    driver.note(f"{name} finished")
    return result


def longest_math_batch():
    import torch

    destination = RUN / "long-batch-data"
    manifest = destination / "sft-data-manifest.json"
    if manifest.exists():
        return destination
    destination.mkdir(exist_ok=True)
    groups = torch.load(DATA / "math-train-grouped.pt", weights_only=False, map_location="cpu")
    longest = sorted(
        ([max(group, key=lambda row: int(row["full_ids"].numel()))] for group in groups),
        key=lambda rows: rows[0]["full_ids"].numel(), reverse=True,
    )[:64]
    torch.save(longest, destination / "math-train-grouped.pt")
    data_manifest = read(DATA / "sft-data-manifest.json")
    for name in data_manifest["sha256"]:
        if name != "math-train-grouped.pt" and not (destination / name).exists():
            (destination / name).symlink_to(DATA / name)
    paths = data_manifest["sha256"]
    paths["math-train-grouped.pt"] = digest(destination / "math-train-grouped.pt")
    write_manifest(manifest, {
        **data_manifest, "train_questions": len(longest), "train_traces_total": len(longest),
        "long_batch_gate": True, "max_input_tokens": longest[0][0]["full_ids"].numel() - 1,
        "min_input_tokens": longest[-1][0]["full_ids"].numel() - 1,
    })
    return destination


def preflight():
    path = RUN / "preflight.json"
    if path.is_file():
        result = read(path)
        if result["code_manifest_sha256"] != digest(CODE / "SHA256SUMS"):
            raise ValueError("Preflight was run with a different code snapshot")
        return result
    parity_result = subprocess.run([sys.executable, str(CODE / "verify-multiskip.py"), "--model", str(MODEL),
                                    "--data", str(DATA / "math-subval-300.pt"), "--calibration", str(CALIBRATION)],
                                   cwd=ROOT, env=worker_env(), text=True, stdout=subprocess.PIPE, check=True)
    parity = json.loads(parity_result.stdout.strip().splitlines()[-1])
    write_manifest(RUN / "production-cache-parity.json", parity)
    seam = train("smoke-seam", seam=True, steps=3, benchmark_warmup=1, checkpoint_threshold=640)
    data = longest_math_batch()
    for threshold in (640, 0):
        suffix = "standard" if threshold else "all-layers"
        try:
            gate = train(f"smoke-long-{suffix}", seam=False, steps=2, benchmark_warmup=1,
                         checkpoint_threshold=threshold, data=data)
            full = train(f"smoke-full-{suffix}", seam=False, steps=6, benchmark_warmup=2,
                         checkpoint_threshold=threshold)
        except subprocess.CalledProcessError:
            logs = [RUN / f"smoke-{name}-{suffix}" / "train.log" for name in ("long", "full")]
            if not threshold or not any(p.is_file() and "out of memory" in p.read_text().lower() for p in logs):
                raise
            continue
        if max(gate["max_reserved_gib"], full["max_reserved_gib"]) > 62:
            if not threshold:
                raise RuntimeError("The all-layer recomputation probe leaves insufficient allocator headroom")
            continue
        receipt = {
            "code_manifest_sha256": digest(CODE / "SHA256SUMS"), "hip_indices": list(GROUP),
            "checkpoint_threshold": threshold, "production_cache_parity": parity,
            "seam": seam, "long_batch": gate, "full": full,
            "long_batch_data": read(data / "sft-data-manifest.json"),
            "estimated_training_hours": (SEAM_STEPS * seam["seconds"] / seam["timed_steps"]
                                         + TRAIN_STEPS * full["seconds"] / full["timed_steps"]) / 3600,
        }
        write_manifest(path, receipt)
        return receipt
    raise RuntimeError("The DP4 preflight did not find a viable activation checkpoint configuration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("preflight", "train"))
    args = parser.parse_args()
    driver = importlib.import_module("run-diamondhill")
    with (RUN / "controller.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inputs = verify_inputs()
        with driver.lease_group(GROUP):
            gate = preflight()
            driver.note(f"DP4 preflight passed, estimated training {gate['estimated_training_hours']:.2f} hours")
            if args.task == "preflight":
                return
            write_manifest(RUN / "training-plan.json", {
                **inputs, "mode": MODE, "hip_indices": list(GROUP), "seam_steps": SEAM_STEPS,
                "train_steps": TRAIN_STEPS, "math_questions_per_step": 64, "seed": 3417,
                "head": "2560->1280->3", "quotas": list(QUOTAS), "expected_decode_layers": 23.6,
                "source": "unmodified stock Qwen3.5-4B", "checkpoint_threshold": gate["checkpoint_threshold"],
                "binary_reference": "qwen35-4b-v4-scalemax-20261205/dyn-kl020",
            })
            train("seam", seam=True, steps=SEAM_STEPS, checkpoint_threshold=640)
            initial = RUN / "seam/final.pt"
            result = train(MODE, seam=False, steps=TRAIN_STEPS, checkpoint_threshold=gate["checkpoint_threshold"],
                           initial=initial)
            checkpoint = RUN / MODE / "final.pt"
            checkpoint_sha = digest(checkpoint)
            validation = result["final_subval"]
            write_manifest(RUN / "locked-tau-star.json", {
                "thresholds": validation["subval_thresholds"], "target_exceedances": list(QUOTAS),
                "realized_exceedances": validation["subval_exceedances"],
                "realized_decode_mean_layers": validation["subval_decode_mean_layers"],
                "calibration_questions": 286, "calibration_sha256": inputs["calibration_sha256"],
                "checkpoint_sha256": checkpoint_sha, "uses_answer_accuracy": False,
            })
            write_manifest(RUN / "training-complete.json", {
                "checkpoint_sha256": checkpoint_sha, "done": result, "seam_init_sha256": digest(initial),
            })


if __name__ == "__main__":
    main()

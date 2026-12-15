"""Fit the four-tier 9B arm after a DiamondHill DP4 group becomes available."""

from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from native_reader_gpu_availability import reserve_idle_rocm, rocm_gpu_cards


RUN = Path(__file__).resolve().parent
CODE = RUN / "code"
MODE = "dyn20_24_28_32"
QUOTAS = (0.48, 0.30, 0.12)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def state(phase, **fields):
    now = datetime.now(timezone.utc).isoformat()
    write(RUN / "progress.json", {"updated_utc": now, "phase": phase, **fields})
    print(f"{now} {phase} {fields}", flush=True)


def verify(plan):
    for phase in ("seam", "sft"):
        path = Path(plan[phase]["data"])
        manifest_path = path / "sft-data-manifest.json"
        if sha(manifest_path) != plan[phase]["data_sha256"]:
            raise ValueError(f"Changed data manifest for {phase}")
        manifest = read(manifest_path)
        for name, expected in manifest["sha256"].items():
            if sha(path / name) != expected:
                raise ValueError(f"Changed data file for {phase}: {name}")
    for name, expected in plan["stock_sha256"].items():
        if sha(Path(plan["model"]) / name) != expected:
            raise ValueError(f"Changed stock model file: {name}")


def gpu_env(group):
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=",".join(map(str, group)))
    for key in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        env.pop(key, None)
    return env


def train(plan, group, phase, name, *, data=None, steps=None, budget=3, smoke=False, long_probe=False):
    config = plan[phase]
    out = RUN / name
    out.mkdir(exist_ok=True)
    expected = out / ("benchmark.json" if smoke else "done.json")
    if expected.is_file():
        return read(expected)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
               str(CODE / "qwen_native_skip_sft.py"), "worker", "--mode", MODE,
               "--model", plan["model"], "--data", str(data or config["data"]), "--out", str(out),
               "--context", str(config["context"]), "--epochs", "1", "--max-steps", str(steps or config["steps"]),
               "--bf16-zero", "--zero-allgather", "--retain-grad-buckets", "--fla-conv-backward",
               "--batch-fineweb", "1", "--chunk", "128", "--precompute-token-indices",
               "--seed", "3417", "--log-every", "1" if smoke else "10",
               "--eval-batch", "1", "--eval-every", "1600" if phase == "seam" else "400",
               "--router-mask-warmup", "1" if smoke else "100"]
    if phase == "seam":
        command.extend(("--seam-only", "--replay-micro-per-step", "10", "--lr", "3e-5",
                        "--lr-min", "3e-6", "--warmup-steps", "50", "--inter-weight", ".45",
                        "--deep-weight", ".40", "--short-weight", ".15"))
    else:
        command.extend(("--batch-math", "1", "--math-micro-per-step", "1" if long_probe else "16",
                        "--replay-micro-per-step", "2", "--math-weight", ".8", "--lr", "1.5e-5",
                        "--lr-min", "1.5e-6", "--warmup-steps", "150", "--precompute-batch-counts",
                        "--pipelined-adamw-gib", str(budget), "--layer-checkpoint-threshold", "0",
                        "--fused-9b-sft", "--inter-kl-weight", ".20", "--gemm-table", plan["gemm_table"]))
        if not smoke:
            command.extend(("--init-checkpoint", str(RUN / "seam/final.pt")))
    if smoke:
        command.extend(("--benchmark-warmup", "1" if phase == "seam" or long_probe else "2"))
    else:
        command.extend(("--resume-every", "100", "--archive-steps", "400", "800", "1200", "1600"))
    write(out / "launch.json", {"argv": command, "devices": group})
    state(name, devices=group)
    with (out / "train.log").open("a", buffering=1) as log:
        subprocess.run(command, env=gpu_env(group), stdout=log, stderr=subprocess.STDOUT, check=True)
    return read(expected)


def longest_batches(plan):
    import torch

    source = Path(plan["sft"]["data"])
    destination = RUN / "long-batch-data"
    manifest = destination / "sft-data-manifest.json"
    if manifest.exists():
        return destination
    destination.mkdir(exist_ok=True)
    groups = torch.load(source / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    largest = [max(group, key=lambda row: row["full_ids"].numel()) for group in groups]
    largest.sort(key=lambda row: row["full_ids"].numel(), reverse=True)
    data = destination / "math-train-grouped.pt"
    torch.save([[row] for row in largest[:16]], data)
    config = read(source / manifest.name)
    for name in config["sha256"]:
        if name != data.name and not (destination / name).is_symlink():
            (destination / name).symlink_to(source / name)
    config.update(train_questions=16, train_traces_total=16)
    config["sha256"][data.name] = sha(data)
    write(manifest, config)
    return destination


def run(plan, group):
    preflight = RUN / "preflight.json"
    if not preflight.exists():
        receipt = RUN / "cache-parity.json"
        if receipt.is_file():
            parity = read(receipt)
        else:
            state("bf16_cache_parity", devices=group)
            output = subprocess.check_output([sys.executable, str(CODE / "verify-multiskip.py"),
                                              "--model", plan["model"],
                                              "--data", str(Path(plan["sft"]["data"]) / "math-subval-300.pt")],
                                             env=gpu_env(group[:1]), text=True)
            parity = json.loads(output.strip().splitlines()[-1])
            write(receipt, parity)
        seam = train(plan, group, "seam", "smoke-seam", steps=4, smoke=True)
    train(plan, group, "seam", "seam")
    if not preflight.exists():
        data = longest_batches(plan)
        for budget in (3, 1, 0):
            label = f"smoke-long-gib{budget}"
            try:
                long = train(plan, group, "sft", label, steps=4, data=data, budget=budget,
                             smoke=True, long_probe=True)
                full = train(plan, group, "sft", f"smoke-sft-gib{budget}", steps=6, budget=budget, smoke=True)
            except subprocess.CalledProcessError:
                logs = [RUN / tag / "train.log" for tag in (label, f"smoke-sft-gib{budget}")]
                if budget and any(p.is_file() and "out of memory" in p.read_text().lower() for p in logs):
                    continue
                raise
            write(preflight, {"devices": group, "cache_parity": parity, "seam_smoke": seam,
                              "long_smoke": long, "sft_smoke": full, "optimizer_device_gib": budget,
                              "estimated_compute_hours":
                                  (1600 * seam["seconds"] / seam["timed_steps"]
                                   + 1958 * full["seconds"] / full["timed_steps"]) / 3600})
            break
    budget = read(preflight)["optimizer_device_gib"]
    result = train(plan, group, "sft", "four-gear", budget=budget)
    val = result["final_subval"]
    write(RUN / "complete.json", {"checkpoint_sha256": sha(RUN / "four-gear/final.pt"),
                                 "seam_sha256": sha(RUN / "seam/final.pt"),
                                 "thresholds": val["subval_thresholds"],
                                 "target_exceedances": list(QUOTAS),
                                 "realized_exceedances": val["subval_exceedances"],
                                 "mean_decode_layers": val["subval_decode_mean_layers"],
                                 "sft": result})
    state("complete", devices=group)


def main():
    plan = read(RUN / "plan.json")
    state("verifying_inputs")
    verify(plan)
    state("waiting_for_dp4", groups=plan["device_groups"])
    mapping = rocm_gpu_cards(range(8))
    while True:
        for group in plan["device_groups"]:
            with ExitStack() as leases:
                for index in group:
                    gpu = mapping[index]
                    lease = reserve_idle_rocm(gpu["gpu"], gpu["uuid"])
                    if lease is None:
                        break
                    leases.enter_context(lease[1])
                else:
                    run(plan, group)
                    return
        time.sleep(30)


if __name__ == "__main__":
    with (RUN / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except Exception as error:
            state("failed", detail=str(error))
            raise

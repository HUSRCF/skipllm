"""Measure both pretraining recipes with the same four GPUs and no other GPU processes."""

import argparse
import datetime
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from native_reader_gpu_availability import gpu_uuids, is_idle, snapshot


def wait_idle(uuids, seconds=180):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        cards = snapshot(uuids)
        if all(is_idle(card) for card in cards.values()):
            return cards
        time.sleep(2)
    raise TimeoutError("A calibration GPU remained occupied")


def is_descendant(pid, leader):
    while pid > 1:
        if pid == leader:
            return True
        try:
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        except FileNotFoundError:
            return False
        pid = int(fields[1])
    return False


def benchmark(root, plan, kind, uuids):
    before = wait_idle(uuids)
    folder = root / kind
    folder.mkdir(exist_ok=False)
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
               str(Path(__file__).with_name("native_reader_web_train.py")), "--data", plan["data"],
               "--out", str(folder), "--layers", "36" if kind == "dynamic" else "26",
               "--steps", "24", "--bench-warmup", "4", "--batch-rows", str(plan["batch_rows"]),
               "--micro", str(plan["micro"]), "--seed", str(plan["seed"]), "--memory-gib", str(plan["memory_gib"]),
               "--deep-rate", str(plan["deep_rate"]), "--compile-head", "--benchmark", "--log-every", "1"]
    if kind == "dynamic":
        command.extend(("--dynamic", "--deep-only-steps", "0"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids), OMP_NUM_THREADS="2", NCCL_P2P_DISABLE="1",
               TORCHINDUCTOR_COMPILE_THREADS="2", PYTORCH_ALLOC_CONF="expandable_segments:True")
    samples = 0
    deadline = time.monotonic() + 480
    with (folder / "run.log").open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=log, start_new_session=True)
        try:
            while proc.poll() is None:
                occupied = {pid for card in snapshot(uuids).values() for pid in card["pids"]}
                foreign = sorted(pid for pid in occupied if not is_descendant(pid, proc.pid))
                if foreign:
                    raise RuntimeError(f"A foreign GPU PID appeared during {kind} calibration: {foreign}")
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{kind} calibration timed out")
                samples += 1
                time.sleep(1)
            if proc.returncode:
                raise subprocess.CalledProcessError(proc.returncode, command)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=30)
    result = json.loads((folder / "done.json").read_text())
    if result["timed_steps"] != 20:
        raise ValueError(f"Incomplete measurement for {kind}")
    result.update({"seconds_per_step": result["timed_seconds"] / result["timed_steps"],
                   "samples_without_foreign_pids": samples, "gpus_before": before})
    (folder / "measurement.json").write_text(json.dumps(result, indent=2) + "\n")
    print(kind, json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-dynamic", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    devices = plan["devices"]["dynamic"]
    uuids = gpu_uuids(devices)
    args.out.mkdir(exist_ok=False)
    hold = args.plan.parent / "hold-dynamic"
    hold.touch(exist_ok=False)
    try:
        if args.reuse_dynamic:
            dynamic = json.loads(args.reuse_dynamic.read_text())
            if (dynamic["timed_steps"] != 20 or set(dynamic["gpus_before"]) != set(uuids)
                    or not all(is_idle(card) for card in dynamic["gpus_before"].values())
                    or dynamic["samples_without_foreign_pids"] <= 0):
                raise ValueError("The prior dynamic measurement is incompatible with the calibration GPUs")
        else:
            dynamic = benchmark(args.out, plan, "dynamic", uuids)
        static = benchmark(args.out, plan, "static", uuids)
        ratio = dynamic["seconds_per_step"] / static["seconds_per_step"]
        steps = math.floor(plan["steps"] * ratio)
        report = {"measured_at": datetime.datetime.now().astimezone().isoformat(), "devices": devices,
                  "dynamic": dynamic, "static": static, "clean_step_time_ratio": ratio,
                  "dynamic_source": str(args.reuse_dynamic) if args.reuse_dynamic else None,
                  "steps": steps, "tokens": steps * plan["batch_tokens"], "from_step": plan["fork_step"],
                  "rule": "Floor of dynamic optimizer steps times the clean dynamic/static step-time ratio."}
        (args.out / "budget.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        hold.unlink()


if __name__ == "__main__":
    main()

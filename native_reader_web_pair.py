"""Launch the native pair, fork the static budget, and yield the timing card to Qwen evaluation."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from native_reader_web_train import PackedRows, write_json


QWEN_READY = "Both exact-budget weights verified. Waiting for the 4090 to be idle."


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def pid_alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def qwen_ready(plan):
    launch = Path(plan["qwen_evaluation_launch"])
    info = read(launch)
    if info is None or not pid_alive(info["pid"]):
        return False
    log = Path(info["log"]) if "log" in info else launch.parent / "evaluation-v2.log"
    return log.exists() and QWEN_READY in log.read_text(errors="replace")


def gpu_memory(devices):
    output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                     text=True, timeout=15)
    memory = dict(tuple(map(int, line.split(","))) for line in output.splitlines())
    return {i: memory[i] for i in devices}


def static_budget(root, plan):
    finished = read(root / "static-iso-data" / "done.json")
    if finished is None:
        return None
    fixed = plan["static_iso_time"]
    target = fixed["steps"]
    if finished["step"] != plan["steps"] or fixed["from_step"] != plan["fork_step"] or target <= plan["steps"]:
        raise ValueError("Static checkpoints and the locked iso-time budget disagree")
    available = PackedRows(Path(plan["data"])).train_rows // plan["batch_rows"]
    if available < target:
        return None
    if not (root / "static-iso-data" / "fork.pt").is_file():
        raise FileNotFoundError("Static checkpoint at the pre-anneal fork is missing")
    return fixed


def spawn(root, plan, tag, mode, steps, stable=0, resume=None):
    devices = plan["devices"][mode]
    device_text = ",".join(map(str, devices))
    directory = root / tag
    command = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4",
               str(Path(__file__).with_name("native_reader_web_train.py")), "--data", plan["data"],
               "--out", str(directory), "--steps", str(steps), "--batch-rows", str(plan["batch_rows"]),
               "--micro", str(plan["micro"]), "--seed", str(plan["seed"]), "--warm-steps", str(plan["warm_steps"]),
               "--compile-head", "--memory-gib", str(plan["memory_gib"]), "--deep-rate", str(plan["deep_rate"]),
               "--pause-file", str(root / f"pause-{mode}"), "--layers", "36" if mode == "dynamic" else "26"]
    if mode == "dynamic":
        command.append("--dynamic")
    if tag == "static-iso-data":
        command.extend(("--fork-step", str(plan["fork_step"])))
    if resume is not None:
        command.extend(("--resume-from", str(resume), "--stable-steps", str(stable)))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=device_text, OMP_NUM_THREADS="2", NCCL_P2P_DISABLE="1",
               TORCHINDUCTOR_COMPILE_THREADS="2", PYTORCH_ALLOC_CONF="expandable_segments:True")
    with (root / f"{tag}.log").open("a") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    write_json(root / f"{tag}.launch.json", {"pid": process.pid, "devices": devices, "argv": command,
                                             "started_epoch": time.time()})
    print(f"Started {tag} PID {process.pid} on GPU {device_text}", flush=True)
    return process


def supervise(root, plan):
    running = {}
    while True:
        qwen = qwen_ready(plan)
        holds = {mode: qwen or (root / f"hold-{mode}").exists() for mode in plan["devices"]}
        for mode, hold in holds.items():
            marker = root / f"pause-{mode}"
            if hold:
                marker.touch()
            else:
                marker.unlink(missing_ok=True)
        for tag, process in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            del running[tag]
            checkpoint = read(root / tag / "checkpoint.json")
            if code != 0 or (not (root / tag / "done.json").exists() and not (checkpoint or {}).get("paused")):
                write_json(root / f"{tag}.failed.json", {"exit_code": code, "checkpoint": checkpoint})
            print(f"{tag} exited with status {code}", flush=True)

        fork_path = root / "static-iso-wall-plan.json"
        fork = read(fork_path)
        if fork is None:
            fork = static_budget(root, plan)
            if fork is not None:
                write_json(fork_path, fork)
        jobs = {"dynamic": ("dynamic", plan["steps"], 0, None),
                "static-iso-data": ("static", plan["steps"], 0, None)}
        if fork is not None and "skip" not in fork:
            jobs["static-iso-wall"] = ("static", fork["steps"], fork["stable_steps"],
                                      root / "static-iso-data" / "fork.pt")
        pending = False
        for tag, (mode, steps, stable, resume) in jobs.items():
            if (root / tag / "done.json").exists() or (root / f"{tag}.failed.json").exists():
                continue
            pending = True
            if holds[mode] or tag in running:
                continue
            previous = read(root / f"{tag}.launch.json")
            if previous is not None and pid_alive(previous["pid"]):
                continue
            memory = gpu_memory(plan["devices"][mode])
            if any(used > int(plan["max_other_memory_mib"][str(i)]) for i, used in memory.items()):
                continue
            running[tag] = spawn(root, plan, tag, mode, steps, stable, resume)
        waiting_for_data = fork is None and (root / "static-iso-data" / "done.json").is_file()
        if not pending and not waiting_for_data:
            break
        time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    path = parser.parse_args().plan.resolve()
    with (path.parent / "pair.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(path.parent, read(path))


if __name__ == "__main__":
    main()

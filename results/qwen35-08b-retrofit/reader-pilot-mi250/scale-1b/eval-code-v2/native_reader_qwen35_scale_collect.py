"""Collect a completed DiamondHill training pair and run its queued 4090 evaluation."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath


READ_STATUS = r"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
plan = json.loads((root / 'plan.json').read_text())
status = {}
for name, arm in plan['arms'].items():
    out = root / name
    done = out / 'done.json'
    stat = Path(f'/proc/{arm["pid"]}/stat')
    try:
        proc = stat.read_text().rsplit(')', 1)[-1].split()
        running = proc[0] != 'Z' and proc[19] == arm['proc_start_ticks']
    except FileNotFoundError:
        running = False
    status[name] = dict(running=running, done=json.loads(done.read_text()) if done.is_file() else None)
print(json.dumps(status))
"""


EXPORT = r"""
import hashlib
import json
import sys
from pathlib import Path

import torch

root = Path(sys.argv[1])
steps = int(sys.argv[2])
torch.set_num_threads(1)
store = root / 'model-only'
store.mkdir(exist_ok=True)
digests = {}
for arm in ('dynamic', 'static18'):
    part = root / arm
    complete = json.loads((part / 'done.json').read_text())
    state = torch.load(part / 'resume.pt', map_location='cpu', weights_only=True, mmap=True)
    if complete['step'] != steps or state['step'] != steps:
        raise ValueError(f'Training token budget differs for {arm}')
    if state['design'] != json.loads((part / 'design.json').read_text()):
        raise ValueError(f'Checkpoint configuration differs for {arm}')
    target = store / f'{arm}.pt'
    temporary = target.with_suffix('.tmp')
    torch.save({key: state[key] for key in ('step', 'design', 'model')}, temporary)
    temporary.replace(target)
    with target.open('rb') as file:
        digests[target.name] = hashlib.file_digest(file, 'sha256').hexdigest()
print(json.dumps(digests))
"""


def remote_python(host, interpreter, script, args, timeout):
    command = shlex.join([interpreter, "-", *(str(arg) for arg in args)])
    result = subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10",
                             "-o", "ServerAliveCountMax=2", host, command],
                            input=script, text=True, capture_output=True, timeout=timeout)
    return result


def copy_results(host, remote_root, local, patterns, *, size_limit):
    command = ["rsync", "-rt", "--partial", "--partial-dir=.rsync-partial", "-e",
               "ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=10 -o ServerAliveCountMax=2"]
    if size_limit:
        command.extend(("--max-size", "5m"))
    command.extend(f"--include={pattern}" for pattern in patterns)
    command.extend(("--exclude=*", f"{host}:{remote_root}/", str(local) + "/"))
    subprocess.run(command, check=True, timeout=1800)


def wait_for_pair(host, root):
    end = time.monotonic() + 26 * 3600
    while time.monotonic() < end:
        try:
            result = remote_python(host, "python3", READ_STATUS, (root,), 50)
        except subprocess.TimeoutExpired:
            time.sleep(60)
            continue
        if result.returncode == 0:
            status = json.loads(result.stdout)
            if all(arm["done"] is not None for arm in status.values()):
                return status
            if any(arm["done"] is None and not arm["running"] for arm in status.values()):
                raise RuntimeError(f"A training job exited early: {status}")
        time.sleep(60)
    raise TimeoutError("The training pair has not reached both final checkpoints")


def wait_for_gpu(uuid):
    end = time.monotonic() + 2 * 3600
    while time.monotonic() < end:
        value = subprocess.check_output(["nvidia-smi", "-i", uuid, "--query-gpu=memory.used,utilization.gpu",
                                         "--format=csv,noheader,nounits"], text=True)
        memory, usage = map(int, value.strip().split(","))
        if memory < 128 and usage == 0:
            return
        time.sleep(60)
    raise TimeoutError("The 4090 timing card remained occupied")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("plan", "weights", "model", "data", "qa", "fla", "evaluator"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--probe-data", type=Path)
    parser.add_argument("--gpu", required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    root = PurePosixPath(plan["arms"]["dynamic"]["output"]).parent
    host = plan["host"]
    local = args.plan.parent
    print(f"Waiting for both {plan['steps']}-step checkpoints on {host}", flush=True)
    status = wait_for_pair(host, root)
    copy_results(host, root, local, ("/dynamic/", "/static18/", "/*/design.json", "/*/dev-step-*.json",
                                    "/*/curve.jsonl", "/*/run.log", "/*/done.json"), size_limit=True)
    if any(arm["done"]["tokens"] != plan["tokens_per_arm"] for arm in status.values()):
        raise ValueError("The final reports have an incomplete training token budget")
    export = remote_python(host, "/home/pc/anaconda3/envs/gemma4-cpu/bin/python", EXPORT,
                           (root, plan["steps"]), 240)
    if export.returncode != 0:
        raise RuntimeError(export.stderr)
    digests = json.loads(export.stdout)
    args.weights.mkdir(parents=True, exist_ok=True)
    copy_results(host, root / "model-only", args.weights, ("/dynamic.pt", "/static18.pt"), size_limit=False)
    for name, expected in digests.items():
        with (args.weights / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Transferred model weights differ for {name}")

    print("Both exact-budget weights verified. Waiting for the 4090 to be idle.", flush=True)
    wait_for_gpu(args.gpu)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="1", PYTHONPATH=str(args.fla))
    command = [sys.executable, "-u", str(args.evaluator)]
    for field in ("weights", "model", "data", "qa"):
        command.extend((f"--{field}", str(getattr(args, field))))
    if args.probe_data is not None:
        command.extend(("--probe-data", str(args.probe_data)))
    command.extend(("--out", str(local / "evaluation")))
    subprocess.run(command, env=env, check=True, timeout=5400)


if __name__ == "__main__":
    main()

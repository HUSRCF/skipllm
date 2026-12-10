"""Keep the three external 9B workers supplied from unstarted DiamondHill shards."""

import io
import os
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from experiment import write_json
from qwen_math_cot_v3 import load_plan, sealed_rows
from qwen_webinstruct_collect import DIAMOND_ROOT, SHARDS, ssh
from qwen_webinstruct_scale import MODEL_9B, OUT
from teacher_rollouts import digest, write_jsonl


STANDARD = {
    "X570": (17, "/media/990Pro/skipllmDATA/vllm-test"),
    "local": (18, None),
    "Precision": (19, "/media/990Pro/skipllm-vllm"),
}


def claim(host, previous):
    command = r'''
set -eu
root="$1"
claim_id="$2"
for i in $(seq 16 -1 0); do
  if test -f "$root/external/$i" && test "$(cat "$root/external/$i")" = "$claim_id"; then
    printf '%s\n' "$i"
    exit 0
  fi
done
for i in $(seq 16 -1 0); do
  (
    flock -n 8 || exit 1
    test ! -e "$root/external/$i" || exit 1
    test ! -e "$root/rollout/shard-$i/assignment.json" || exit 1
    printf '%s\n' "$claim_id" > "$root/external/$i"
    printf '%s\n' "$i"
  ) 8>"$root/claims/$i.lock" && exit 0
done
'''
    claim_id = f"{host}:after-{previous}"
    output = ssh("DiamondHill", f"bash -c {shlex.quote(command)} _ {shlex.quote(DIAMOND_ROOT)} {shlex.quote(claim_id)}")
    return int(output) if output.strip() else None


def shard_input(shard, plan, prompts):
    path = OUT / "external-input" / f"shard-{shard}"
    chosen = prompts[shard::SHARDS]
    path.mkdir(parents=True, exist_ok=True)
    if (path / "plan.json").is_file():
        if sealed_rows(path, load_plan(path / "plan.json"), "train-prompts.jsonl") != chosen:
            raise ValueError(f"Wrong source inputs for shard {shard}")
        return path
    write_jsonl(path / "train-prompts.jsonl", chosen)
    write_json(path / "plan.json", {
        **plan, "questions": len(chosen), "global_shard": shard, "global_shards": SHARDS,
        "source_9b_plan_sha256": digest(OUT / "9b-selection" / "plan.json"),
        "sha256": {"train-prompts.jsonl": digest(path / "train-prompts.jsonl")},
    })
    return path


def launch_remote(host, base, original_shard, shard, inputs):
    source = f"{base}/rollout-30k-shard-{original_shard}"
    target = f"{base}/rollout-30k-shard-{shard}"
    command = r'''
set -euo pipefail
base="$1"
source="$2"
target="$3"
if test -s "$target/run.pid"; then
    cat > /dev/null
    exit 0
fi
if test -d "$target"; then
    cat > /dev/null
else
    stage=$(mktemp -d "$base/.rollout-30k-extra.XXXXXX")
    tar -xzf - -C "$stage"
    cp -- "$source/qwen_math_cot_rollout.py" "$stage/qwen_math_cot_rollout.py"
    sed "s@$(basename "$source")@$(basename "$target")@g" "$source/run.sh" > "$stage/run.sh"
    mv -- "$stage" "$target"
fi
nohup bash "$target/run.sh" > "$target/run.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$target/run.pid"
'''
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in ("plan.json", "train-prompts.jsonl"):
            archive.add(inputs / name, arcname=name)
    subprocess.run(
        ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", host,
         f"bash -c {shlex.quote(command)} _ {shlex.quote(base)} {shlex.quote(source)} {shlex.quote(target)}"],
        input=buffer.getvalue(), timeout=35, check=True,
    )
    return {"host": host, "directory": f"{target}/rollout/sample2"}


def launch_local(shard, inputs):
    target = OUT / f"local-shard-{shard}"
    log = OUT / f"local-shard-{shard}.log"
    command = [sys.executable, "-u", "qwen_math_cot_rollout.py", "--data", str(inputs),
               "--partition", "train", "--model", str(MODEL_9B), "--out", str(target),
               "--tp", "2", "--devices", "0", "1", "--shared-gpus", "--enforce-eager",
               "--gpu-memory-utilization", "0.49", "--max-num-seqs", "24", "--max-num-batched-tokens", "2048",
               "--max-model-len", "1024", "--max-tokens", "512", "--modes", "sample2",
               "--generation-batch-size", "256", "--raw-only", "--reuse-raw"]
    with log.open("a") as sink:
        process = subprocess.Popen(command, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True,
                                   env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                        "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
    return {"host": None, "directory": f"local-shard-{shard}/sample2"}, process


def cuda_free():
    output = subprocess.check_output(["nvidia-smi", "-i", "0,1", "--query-gpu=memory.free",
                                      "--format=csv,noheader,nounits"], text=True, timeout=5)
    return min(map(int, output.split()))


def main():
    selection = OUT / "9b-selection"
    plan = load_plan(selection / "plan.json")
    prompts = sealed_rows(selection, plan, "train-prompts.jsonl")
    latest = {host: initial for host, (initial, _) in STANDARD.items()}
    dispatch = OUT / "dispatch"
    dispatch.mkdir(exist_ok=True)
    for note in sorted(dispatch.glob("shard-*.json"), key=lambda p: p.stat().st_mtime):
        data = load_plan(note)
        latest[data["host"] or "local"] = data["global_shard"]
    child = None
    preempted_shard = None
    low = 0
    while not (OUT / "complete.json").is_file():
        if child is not None and child.poll() is not None:
            if preempted_shard is not None and child.returncode != 0:
                note_path = dispatch / f"shard-{preempted_shard}.json"
                note = load_plan(note_path)
                collected = OUT / "collected" / f"shard-{preempted_shard}" / "shard-meta.json"
                if not collected.is_file():
                    write_json(note_path, {**note, "launch": "pending", "last_exit": child.returncode})
                    print(f"Shard {preempted_shard} queued after low-VRAM preemption", flush=True)
            child = None
            preempted_shard = None
            low = 0
        if child is not None and preempted_shard is None:
            try:
                low = low + 1 if cuda_free() < 1536 else 0
            except (OSError, subprocess.SubprocessError, ValueError):
                low = 0
            if low >= 2:
                preempted_shard = latest["local"]
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                low = 0
        for host, shard in list(latest.items()):
            try:
                note_path = dispatch / f"shard-{shard}.json"
                pending = note_path.is_file() and load_plan(note_path).get("launch") == "pending"
                ready = (OUT / "collected" / f"shard-{shard}" / "shard-meta.json").is_file()
                if host == "local" and (child is not None or ((pending or ready) and cuda_free() < 14_600)):
                    continue
                if pending and not ready:
                    next_shard = shard
                else:
                    if not ready:
                        continue
                    next_shard = claim(host, shard)
                    if next_shard is None:
                        continue
                    _, base = STANDARD[host]
                    target = (f"{base}/rollout-30k-shard-{next_shard}/rollout/sample2" if base else
                              f"local-shard-{next_shard}/sample2")
                    write_json(dispatch / f"shard-{next_shard}.json",
                               {"host": host if base else None, "directory": target,
                                "global_shard": next_shard, "launch": "pending"})
                    latest[host] = next_shard
                inputs = shard_input(next_shard, plan, prompts)
                original, base = STANDARD[host]
                if host == "local":
                    note, child = launch_local(next_shard, inputs)
                else:
                    note = launch_remote(host, base, original, next_shard, inputs)
                write_json(dispatch / f"shard-{next_shard}.json",
                           {**note, "global_shard": next_shard, "launch": "started"})
                print(f"{host} took unstarted shard {next_shard}", flush=True)
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Dispatch paused at {host}: {type(error).__name__}", flush=True)
        time.sleep(20)


if __name__ == "__main__":
    main()

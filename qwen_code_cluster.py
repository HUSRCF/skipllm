"""Run hash-checked code rollout shards on the existing CUDA and ROCm installations."""

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from teacher_rollouts import digest, read_jsonl, write_jsonl


ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/Qwen3.5-9B"
REMOTE = {
    "X570": ("/media/990Pro/skipllmDATA/vllm-test", "/home/husrcf/Code/skipllm/Qwen3.5-9B"),
    "Precision": ("/media/990Pro/skipllm-vllm", "/media/990Pro/skipllm-vllm/models/Qwen3.5-9B"),
    "DiamondHill": ("/media/P4501/skipllm-runs", "/media/PM4500/skipllm/models/Qwen3.5-9B"),
}
CODE = ("qwen_math_cot_rollout.py", "teacher_rollouts.py", "native_reader_gpu_availability.py", "qwen_code_rocm_sample.py")


class WorkerExit(RuntimeError):
    pass


@dataclass(frozen=True)
class Worker:
    host: str
    device: int
    weight: float

    @property
    def name(self):
        return f"{self.host}-gpu{self.device}"


def workers():
    from native_reader_gpu_availability import gpu_uuids, is_idle, snapshot

    uuids = gpu_uuids(range(8))
    cards = snapshot(uuids)
    return ([Worker("local", i, 1.0) for i, uuid in enumerate(uuids) if is_idle(cards[uuid])] +
            [Worker("Precision", i, 1.0) for i in (0, 1)] + [Worker("X570", 0, 0.75)] +
            [Worker("DiamondHill", i, 0.58) for i in range(8)])


def assignments(groups, devices):
    batches = {worker: [] for worker in devices}
    for group in groups:
        worker = min(devices, key=lambda device: len(batches[device]) / device.weight)
        batches[worker].extend(group)
    return {worker: batch for worker, batch in batches.items() if batch}


def ssh(host, script, *, payload=None, timeout=35):
    return subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", host, script],
                          input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=True).stdout


def idle_workers():
    available = workers()
    busy = set()

    def remote_idle(host):
        process = json.loads(ssh(host, "amd-smi process --json"))
        idle = {x["gpu"] for x in process if all(r.get("process_info") == "No running processes detected"
                                                for r in x["process_list"])}
        if host != "DiamondHill":
            return idle
        bdf_by_gpu = {r["bdf"].lower() for r in json.loads(ssh(host, "amd-smi list --json")) if r["gpu"] in idle}
        buses = json.loads(ssh(host, "rocm-smi --showbus --json"))
        return {int(card.removeprefix("card")) for card, r in buses.items() if r["PCI Bus"].lower() in bdf_by_gpu}

    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = {host: pool.submit(remote_idle, host) for host in REMOTE}
        for host, future in checks.items():
            try:
                idle = future.result()
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                print(f"{host}: cannot confirm an idle ROCm lease ({type(error).__name__})", flush=True)
                idle = set()
            busy.update(w for w in available if w.host == host and w.device not in idle)
    return [w for w in available if w not in busy]


def job_directory(local, wave, worker):
    if worker.host == "local":
        return str(local)
    return str(Path(REMOTE[worker.host][0]) / "code-rollout-expansion-v1" / wave / worker.name)


def script(worker, directory, mode, cap, config_sha, model_index_sha):
    q = shlex.quote
    diamond = worker.host == "DiamondHill"
    if worker.host == "local":
        base, model, python = str(ROOT), str(MODEL), sys.executable
        extra_env = f'export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH={q(base)}'
    elif diamond:
        base, model = REMOTE[worker.host]
        python = "/home/pc/anaconda3/envs/gemma4-cpu/bin/python"
        host_code = "/media/PM4500/skipllm/results/qwen35-4b-v35-hybrid-20261204/code"
        fla = "/media/PM4500/skipllm/qwen35-reader-pilot/deps/fla-0.6.0"
        extra_env = f"export PYTHONPATH={q(host_code + ':' + fla)}"
    else:
        base, model = REMOTE[worker.host]
        python = f"{base}/conda-vllm-qwen35/bin/python"
        extra_env = (f"export PYTHONPATH={q(base + '/rocm-rollout-startup:' + base + '/rollout-code')}\n"
                     f"if test -d {q(base + '/mpi-runtime/usr/lib/x86_64-linux-gnu')}; then\n"
                     f"  export LD_LIBRARY_PATH={q(base + '/mpi-runtime/usr/lib/x86_64-linux-gnu')}" +
                     '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\nfi\n'
                     'export VLLM_ROCM_USE_AITER=0 SKIPLLM_ROCM_GDN_KKT_TILE=1')
    if diamond:
        command = [python, "-u", "qwen_code_rocm_sample.py", "--data", ".", "--model", model,
                   "--out", f"rollout/{mode}", "--device", str(worker.device), "--mode", mode, "--cap", str(cap),
                   "--batch-questions", "64"]
    else:
        command = [python, "-u", "qwen_math_cot_rollout.py", "--data", ".", "--partition", "train", "--model", model,
                   "--out", "rollout", "--tp", "1", "--devices", str(worker.device), "--modes", mode,
                   "--max-tokens", str(cap), "--max-model-len", "2048", "--max-num-seqs", "32",
                   "--max-num-batched-tokens", "3072", "--gpu-memory-utilization", ".86" if worker.host == "local" else ".82",
                   "--enforce-eager", "--generation-batch-size", "96", "--raw-only", "--reuse-raw", "--teacher-style", "default"]
        if worker.host != "local":
            command.append("--rocm")
    return f"""#!/usr/bin/env bash
set -euo pipefail
cd {q(directory)}
trap 'status=$?; printf "%s\\n" "$status" > run.exit.tmp; mv run.exit.tmp run.exit' EXIT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
{extra_env}
printf '%s  %s\\n' {q(config_sha)} {q(model + '/config.json')} {q(model_index_sha)} {q(model + '/model.safetensors.index.json')} | sha256sum --check --status
{shlex.join(command)}
"""


def start_job(worker, local, directory):
    launch = """set -euo pipefail
dir="$1"
if test -s "$dir/run.pid" && kill -0 "$(cat "$dir/run.pid")" 2>/dev/null && ! test -f "$dir/run.exit"; then
    exit 0
fi
if test -f "$dir/run.exit" && test "$(cat "$dir/run.exit")" = 0; then exit 0; fi
if test -f "$dir/run.exit"; then mv "$dir/run.exit" "$dir/previous.exit"; fi
nohup bash "$dir/run.sh" >> "$dir/run.log" 2>&1 < /dev/null &
printf '%s\\n' "$!" > "$dir/run.pid"
"""
    if worker.host == "local":
        command = ["bash", "-c", launch, "_", directory]
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, check=True)
    else:
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
            for name in [*CODE, "run.sh", "plan.json", "train-prompts.jsonl"]:
                bundle.add(local / name, arcname=name)
        q = shlex.quote
        deploy = """set -euo pipefail
dir="$1"
sha="$2"
mkdir -p "$(dirname "$dir")"
if test -d "$dir"; then
    cat > /dev/null
else
    stage=$(mktemp -d "$(dirname "$dir")/.code-shard.XXXXXX")
    tar -xzf - -C "$stage"
    printf '%s  %s\\n' "$sha" "$stage/plan.json" | sha256sum --check --status
    mv "$stage" "$dir"
fi
printf '%s  %s\\n' "$sha" "$dir/plan.json" | sha256sum --check --status
"""
        ssh(worker.host, f"bash -c {q(deploy)} _ {q(directory)} {digest(local / 'plan.json')} && "
                         f"bash -c {q(launch)} _ {q(directory)}", payload=archive.getvalue(), timeout=60)


def collect_job(worker, local, directory, mode, prompts):
    target = local / "collected.jsonl"
    marker = local / "collected.json"
    if marker.is_file():
        report = json.loads(marker.read_text())
        if digest(target) != report["raw_sha256"]:
            raise ValueError(f"Collected data changed for {worker.name}")
        return read_jsonl(target)
    if worker.host == "local":
        base = local / "rollout" / mode
        if not (base / "shard-meta.json").is_file():
            status = local / "run.exit"
            if status.is_file():
                raise WorkerExit(f"{worker.name} exited {status.read_text().strip()}. See {local / 'run.log'}")
            return None
        files = {name: (base / name).read_bytes() for name in ("raw.jsonl", "shard-meta.json")}
    else:
        q = shlex.quote
        base = q(f"{directory}/rollout/{mode}")
        status = q(f"{directory}/run.exit")
        payload = ssh(worker.host, f"if test -f {base}/shard-meta.json; then cd {base} && tar -czf - raw.jsonl shard-meta.json; "
                                   f"elif test -f {status}; then printf 'exit:'; cat {status}; fi", timeout=60)
        if not payload:
            return None
        if payload.startswith(b"exit:"):
            raise WorkerExit(f"{worker.name} {payload.decode().strip()}. See {directory}/run.log")
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
            files = {name: archive.extractfile(name).read() for name in ("raw.jsonl", "shard-meta.json")}
    import hashlib

    report = json.loads(files["shard-meta.json"])
    if report.get("raw_sha256") != hashlib.sha256(files["raw.jsonl"]).hexdigest():
        raise ValueError(f"Generation digest mismatch for {worker.name}")
    rows = [json.loads(line) for line in files["raw.jsonl"].split(b"\n") if line.strip()]
    if [(r["id"], r["sample"]) for r in rows] != [(p["id"], 0) for p in prompts] or report["traces"] != len(rows):
        raise ValueError(f"Invalid generation coverage for {worker.name}")
    rows = [{**r, "rollout_worker": worker.name} for r in rows]
    write_jsonl(target, rows)
    write_json(marker, {"worker": worker.name, "questions": len(rows), "raw_sha256": digest(target), "source": report})
    print(f"{worker.name}: received and verified {len(rows)} completions", flush=True)
    return rows


def write_json(path, value):
    pending = path.with_suffix(".part")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def run_wave(root, wave, groups, devices, *, mode="greedy", cap=1024, recover=True):
    stage = root / "waves" / wave
    stage.mkdir(parents=True, exist_ok=True)
    config_sha = digest(MODEL / "config.json")
    index_sha = digest(MODEL / "model.safetensors.index.json")
    items = []
    for worker, prompts in assignments(groups, devices).items():
        local = stage / worker.name
        directory = job_directory(local, wave, worker)
        local.mkdir(exist_ok=True)
        plan_path = local / "plan.json"
        data = local / "train-prompts.jsonl"
        if plan_path.is_file():
            plan = json.loads(plan_path.read_text())
            if (read_jsonl(data) != prompts or digest(data) != plan["sha256"][data.name] or
                    plan["mode"] != mode or plan["cap"] != cap):
                raise ValueError(f"Existing shard differs from the scheduled wave at {local}")
        else:
            write_jsonl(data, prompts)
            write_json(plan_path, {"questions": len(prompts), "mode": mode, "cap": cap, "worker": worker.name,
                                   "model_config_sha256": config_sha, "model_index_sha256": index_sha,
                                   "sha256": {data.name: digest(data)}})
        for name in CODE:
            if not (local / name).exists():
                (local / name).write_bytes((ROOT / name).read_bytes())
        (local / "run.sh").write_text(script(worker, directory, mode, cap, config_sha, index_sha))
        items.append((worker, local, directory, prompts))
    write_json(stage / "assignments.json", {worker.name: {"questions": len(prompts), "directory": directory,
                                                         "plan_sha256": digest(local / 'plan.json')}
                                             for worker, local, directory, prompts in items})
    with ThreadPoolExecutor(max_workers=len(items)) as pool:
        starts = [pool.submit(start_job, worker, local, directory) for worker, local, directory, _ in items]
        for future in starts:
            future.result()
        print(f"{wave}: launched {sum(len(item[3]) for item in items)} completions on {len(items)} devices", flush=True)
        pending, completed, failed = list(items), [], set()
        while pending:
            checks = [pool.submit(collect_job, worker, local, directory, mode, prompts)
                      for worker, local, directory, prompts in pending]
            still_waiting = []
            for item, future in zip(pending, checks, strict=True):
                try:
                    rows = future.result()
                except WorkerExit as error:
                    print(error, flush=True)
                    failed.add(item[0])
                    continue
                except (OSError, subprocess.SubprocessError):
                    rows = None
                if rows is None:
                    still_waiting.append(item)
                else:
                    completed.extend(rows)
            pending = still_waiting
            if pending:
                time.sleep(15)
    if failed:
        remaining = [w for w in devices if w not in failed]
        if not recover or not remaining:
            raise WorkerExit(f"{wave} has unresolved shards on {', '.join(sorted(w.name for w in failed))}")
        received = {r["id"] for r in completed}
        pending_groups = [group for group in groups if any(r["id"] not in received for r in group)]
        if any(r["id"] in received for group in pending_groups for r in group):
            raise ValueError("A paired group was only partially collected")
        completed.extend(run_wave(root, f"{wave}-recovery", pending_groups, remaining, mode=mode, cap=cap, recover=False))
    return completed

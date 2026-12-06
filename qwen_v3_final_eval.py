"""Seal the frozen Qwen v3 comparison, then evaluate the eight registered arms."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

from native_reader_gpu_availability import gpu_uuids, is_idle, reserve_idle, snapshot
from teacher_rollouts import digest


REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
REGISTRY = Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2")
MODELS = Path("/data/zhuoxu/models/qwen3.5")
SHARDS = 32


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def wait_for_native32(run):
    marker = run / "controls/native32/follow-up.exit"
    print(f"Waiting for native32 pilot and four-arm timing at {utc_now()}", flush=True)
    while not marker.is_file():
        time.sleep(30)
    if marker.read_text().strip() != "0":
        raise RuntimeError(f"native32 follow-up exited unsuccessfully. See {marker.with_name('follow-up.log')}")


def copy_evaluator(destination):
    """Keep the exact local evaluator used for the sealed test independent of working-tree edits."""
    destination.mkdir(exist_ok=True)
    pending = ["qwen_native_skip_eval"]
    hashes = {}
    while pending:
        name = pending.pop()
        path = REPO / f"{name}.py"
        if not path.is_file() or path.name in hashes:
            continue
        content = path.read_bytes()
        for node in ast.walk(ast.parse(content, filename=str(path))):
            if isinstance(node, ast.ImportFrom) and node.module:
                pending.append(node.module.split(".")[0])
            if isinstance(node, ast.Import):
                pending.extend(item.name.split(".")[0] for item in node.names)
        (destination / path.name).write_bytes(content)
        hashes[path.name] = hashlib.sha256(content).hexdigest()
    return dict(sorted(hashes.items()))


def checkpoint(path, expected=None):
    sha = digest(path)
    if expected is not None and sha != expected:
        raise ValueError(f"Checkpoint SHA256 differs from its lock: {path}")
    return {"checkpoint": str(path), "sha256": sha}


def seal_evaluation(run, out, runtime_sha256, coordinator_sha256):
    pilot = run / "eval-pilot"
    lower = RESULTS / "qwen35-08b-v3-endgame"
    gate_path = pilot / "pilot-gate-4b.json"
    decision_path = pilot / "pilot-gate-4b-decision.json"
    high_lock = run / "locked-tau-star-4b.json"
    low_lock = lower / "locked-tau-star-08b.json"
    decision = read_json(decision_path)
    gate = read_json(gate_path)
    high, low = read_json(high_lock), read_json(low_lock)
    if (
        decision["decision"] != "proceed_with_locked_models_after_native32_pilot_and_timing"
        or decision["original_gate_sha256"] != digest(gate_path)
        or decision["locked_4b_sha256"] != digest(high_lock)
        or decision["original_gate_outcome"] != gate
        or high["locked_tau_star"] != 2.875 or low["locked_tau_star"] != 2.40625
    ):
        raise ValueError("The pilot decision does not match the original gate and threshold locks")

    pilot_report_file = pilot / "pilot-acceptance-report.json"
    timing_file = pilot / "timing-4090-batch1-four-arm.json"
    pilot_report = read_json(pilot_report_file)
    timing = read_json(timing_file)
    names = ("dynamic-online", "static24", "dynamic-full", "native32")
    if set(pilot_report["modes"]) != set(names):
        raise ValueError("The four-arm pilot report is incomplete")
    modes = pilot_report["modes"]
    if any(modes[name]["count"] != 400 for name in names):
        raise ValueError("The four pilot arms must cover all 400 questions")
    if tuple(modes[name]["correct"] for name in ("dynamic-full", "dynamic-online", "static24")) != (
        gate["full_correct"], gate["online_correct"], gate["static24_correct"]
    ):
        raise ValueError("The original 4B pilot results changed")
    timing_ids = [row["id"] for row in timing["per_problem_trials"]["dynamic-online"]]
    lower_timing = read_json(lower / "eval-pilot/timing-4090-batch1.json")
    lower_timing_ids = [row["id"] for row in lower_timing["per_problem_trials"]["dynamic-online"]]
    if (
        timing["threshold"] != high["locked_tau_star"] or timing["probe_file"] != "joint"
        or timing["batch_size"] != 1 or timing["max_new_tokens"] != 384
        or set(timing["arms"]) != set(names) or len(timing_ids) != len(set(timing_ids)) or len(timing_ids) != 48
        or timing_ids != lower_timing_ids
        or any([row["id"] for row in timing["per_problem_trials"][name]] != timing_ids for name in names)
    ):
        raise ValueError("The four-arm timing does not match the locked 48-question protocol")

    registry_plan = REGISTRY / "plan.json"
    registered = read_json(registry_plan)
    if registered["test_sealed"]["count"] != 6101 or registered["gsm8k_qwen_reserved_263_count"] != 263:
        raise ValueError("The sealed panel has an unexpected size")
    dynamic08 = checkpoint(Path(low["checkpoint_path"]), low["checkpoint_sha256"])
    dynamic4 = checkpoint(Path(high["checkpoint_path"]), high["checkpoint_sha256"])
    path_native = run / "checkpoints/native32.pt"
    native_sha = (run / "controls/native32/checkpoint.sha256").read_text().strip()
    scales = {
        "08b": {
            "model": str(MODELS / "Qwen3.5-0.8B"),
            "arms": {
                "dynamic-online": dict(dynamic08, mode="dynamic-online", threshold=2.40625),
                "static18": dict(checkpoint(lower / "sft/static18/best.pt"), mode="static18"),
                "dynamic-full": dict(dynamic08, mode="dynamic-full"),
                "native24": dict(checkpoint(lower / "sft/native24/best.pt"), mode="native24"),
            },
        },
        "4b": {
            "model": str(MODELS / "Qwen3.5-4B"),
            "arms": {
                "dynamic-online": dict(dynamic4, mode="dynamic-online", threshold=2.875),
                "static24": dict(
                    checkpoint(Path(high["static24_checkpoint_path"]), high["static24_checkpoint_sha256"]),
                    mode="static18",
                ),
                "dynamic-full": dict(dynamic4, mode="dynamic-full"),
                "native32": dict(checkpoint(path_native, native_sha), mode="native24"),
            },
        },
    }
    for scale in scales.values():
        model = Path(scale["model"])
        scale["config_and_tokenizer_sha256"] = {
            name: digest(model / name) for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
        }
    training = Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v3")
    mixtures = {
        "08b": read_json(training / "train-tokenized-9b/sft-data-manifest.json"),
        "4b": read_json(training / "qwen35-4b-seam-t1024/stage2/sft-data-manifest.json"),
    }
    math_sha = mixtures["08b"]["sha256"]["math-train-grouped.pt"]
    if any(m["sha256"]["math-train-grouped.pt"] != math_sha or m["train_questions"] != 62964 for m in mixtures.values()):
        raise ValueError("The two primary arms have different registered-v3 mathematics data")

    manifest = {
        "created_utc": utc_now(),
        "partition": "registered-v2/test",
        "questions": 6101,
        "qwen_reserved_263": 263,
        "registry_plan_sha256": digest(registry_plan),
        "test_sha256": {name: registered["sha256"][name] for name in ("test-prompts.jsonl", "test-key.jsonl")},
        "pilot_report_sha256": digest(pilot_report_file),
        "four_arm_timing_sha256": digest(timing_file),
        "pilot_decision_sha256": digest(decision_path),
        "threshold_lock_sha256": {"08b": digest(low_lock), "4b": digest(high_lock)},
        "training": {
            "math_questions": 62964, "math_train_grouped_sha256": math_sha,
            "08b_math_rows_per_rank_per_microbatch": 4, "08b_math_microbatches_per_step": 4,
            "4b_math_rows_per_rank_per_microbatch": 2, "4b_math_microbatches_per_step": 8,
            "replay_bank_rows_by_source": {s: m["replay_sources"] for s, m in mixtures.items()},
        },
        "decode": {
            "strategy": "greedy", "enable_thinking": False, "batch_size": 1, "max_new_tokens": 384,
            "router": "joint", "shards_per_arm": SHARDS,
        },
        "scales": scales,
        "runtime_sha256": runtime_sha256,
        "coordinator_sha256": coordinator_sha256,
    }
    manifest_file = out / "evaluation-plan.json"
    save_json(manifest_file, manifest)
    files = [gate_path, decision_path, high_lock, low_lock, manifest_file]
    relative = [str(path.relative_to(REPO)) for path in files]
    subprocess.run(["git", "add", "-f", "--", *relative], cwd=REPO, check=True)
    subprocess.run(
        ["git", "commit", "--only", "-m", "Seal Qwen3.5 v3 eight-arm registered-v2 final evaluation", "--", *relative],
        cwd=REPO, check=True,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    for path, name in zip(files, relative, strict=True):
        blob = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=REPO)
        if blob != path.read_bytes():
            raise RuntimeError(f"The Git seal does not contain the current {name}")
    save_json(out / "test-release.json", dict(
        release_utc=utc_now(), commit=commit, manifest_sha256=digest(manifest_file), partition=manifest["partition"],
    ))
    print(f"Test release sealed at commit {commit}", flush=True)
    return manifest


def resume_sealed_evaluation(out):
    manifest_file = out / "evaluation-plan.json"
    release = read_json(out / "test-release.json")
    manifest = read_json(manifest_file)
    sealed_blob = subprocess.check_output([
        "git", "show", f"{release['commit']}:{manifest_file.relative_to(REPO)}",
    ], cwd=REPO)
    if sealed_blob != manifest_file.read_bytes() or release["manifest_sha256"] != digest(manifest_file):
        raise RuntimeError("The existing final evaluation no longer matches its Git seal")
    for name, sha in manifest["runtime_sha256"].items():
        if digest(out / "runtime" / name) != sha:
            raise ValueError(f"Frozen evaluator source differs from its seal: {name}")
    verified = set()
    for scale in manifest["scales"].values():
        for arm in scale["arms"].values():
            path = Path(arm["checkpoint"])
            if path not in verified:
                checkpoint(path, arm["sha256"])
                verified.add(path)
    print(f"Resuming incomplete shards of release {release['commit']}", flush=True)
    return manifest


def evaluator_env(runtime, uuid=None):
    env = dict(os.environ, PYTHONPATH=str(runtime), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    if uuid is not None:
        env.update(CUDA_VISIBLE_DEVICES=uuid, _QWEN_NSKIP_EVAL_ISOLATED="1")
    return env


def decode_scale(out, name, scale, decode):
    runtime = out / "runtime"
    shard_count = decode["shards_per_arm"]
    tasks = [(arm, index) for index in range(shard_count) for arm in scale["arms"]]

    def directory(task):
        arm, index = task
        return out / name / arm / f"shard-{index}-of-{shard_count}"

    pending = deque(task for task in tasks if not (directory(task) / "raw.jsonl").is_file())
    active = {}
    leases = {}
    attempts = Counter()
    workers_per_card = 4 if name == "08b" else 2
    uuids = gpu_uuids(range(8))
    progress = out / f"{name}-progress.json"
    last_log = 0.0
    try:
        while pending or active:
            for task, (uuid, worker) in list(active.items()):
                rc = worker.poll()
                if rc is None:
                    continue
                del active[task]
                if rc or not (directory(task) / "raw.jsonl").is_file():
                    if attempts[task] >= 3:
                        raise RuntimeError(f"Repeated shard failure. See {directory(task) / 'decode.log'}")
                    pending.appendleft(task)
                if not any(card == uuid for card, _ in active.values()):
                    leases.pop(uuid).close()
            if pending:
                try:
                    status = snapshot(uuids)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    print(f"GPU listing will be retried: {error}", flush=True)
                    time.sleep(8)
                    continue
                for uuid in uuids:
                    if uuid not in leases:
                        if not is_idle(status[uuid]):
                            continue
                        reservation = reserve_idle((uuid,))
                        if reservation is None:
                            continue
                        leases[uuid] = reservation[1]
                    elif status[uuid]["pids"] and set(status[uuid]["pids"]) - {
                        worker.pid for card, worker in active.values() if card == uuid
                    }:
                        continue
                    used = sum(card == uuid for card, _ in active.values())
                    for _ in range(min(workers_per_card - used, len(pending))):
                        task = pending.popleft()
                        arm, index = task
                        preset = scale["arms"][arm]
                        task_dir = directory(task)
                        task_dir.mkdir(parents=True, exist_ok=True)
                        cmd = [
                            sys.executable, "-u", str(runtime / "qwen_native_skip_eval.py"), "shard-decode",
                            "--partition", "test", "--data", str(REGISTRY), "--model", scale["model"],
                            "--mode", preset["mode"], "--ckpt", preset["checkpoint"],
                            "--max-tokens", str(decode["max_new_tokens"]), "--resume-shard",
                            "--num-shards", str(shard_count), "--shard-index", str(index),
                            "--out", str(out / name / arm), "--devices", str(uuids.index(uuid)),
                        ]
                        if "threshold" in preset:
                            cmd.extend(("--threshold", str(preset["threshold"])))
                        attempts[task] += 1
                        with (task_dir / "decode.log").open("a") as log:
                            worker = subprocess.Popen(cmd, env=evaluator_env(runtime, uuid), stdout=log, stderr=subprocess.STDOUT)
                        active[task] = (uuid, worker)
                    if not any(card == uuid for card, _ in active.values()):
                        leases.pop(uuid).close()
                    if not pending:
                        break
            if time.monotonic() - last_log >= 60 or not (pending or active):
                save_json(progress, dict(
                    updated_utc=utc_now(), complete_shards=len(tasks) - len(pending) - len(active),
                    total_shards=len(tasks), active_shards=len(active), active_gpus=list(leases),
                ))
                last_log = time.monotonic()
            if pending or active:
                time.sleep(8)
    finally:
        for _, worker in active.values():
            worker.terminate()
        for _, worker in active.values():
            worker.wait()
        for lease in leases.values():
            lease.close()

    subprocess.run([
        sys.executable, "-u", str(runtime / "qwen_native_skip_eval.py"), "build-report",
        "--partition", "test", "--data", str(REGISTRY), "--model", scale["model"],
        "--eval-root", str(out / name), "--modes", *scale["arms"], "--num-shards", str(shard_count),
    ], env=evaluator_env(runtime), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Resume unfinished questions from the existing Git seal")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    out = RESULTS / "qwen35-v3-registered-v2-final-test"
    out.mkdir(exist_ok=True)
    with (out / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        released = (out / "test-release.json").exists()
        if released != args.resume:
            raise RuntimeError("Use --resume only for an existing release, to keep the test invocation unique")
        if released and (out / "test-overview.json").is_file():
            print(f"The sealed test is complete: {out / 'test-overview.json'}", flush=True)
            return
        if released:
            manifest = resume_sealed_evaluation(out)
        else:
            coordinator_sha = digest(Path(__file__))
            frozen_runtime = copy_evaluator(out / "runtime")
            wait_for_native32(run)
            if any(digest(out / "runtime" / name) != sha for name, sha in frozen_runtime.items()):
                raise ValueError("The prepared evaluator changed while waiting for the pilot")
            manifest = seal_evaluation(run, out, frozen_runtime, coordinator_sha)
        for path, sha in manifest["test_sha256"].items():
            if digest(REGISTRY / path) != sha:
                raise ValueError(f"Test data differs from its Git seal: {path}")
        for name, scale in manifest["scales"].items():
            decode_scale(out, name, scale, manifest["decode"])
        results = {
            name: read_json(out / name / "test-acceptance-report.json")
            for name in manifest["scales"]
        }
        if any(m["count"] != 6101 for report in results.values() for m in report["modes"].values()):
            raise RuntimeError("A terminal report does not cover all 6,101 questions")
        save_json(out / "test-overview.json", dict(
            release=read_json(out / "test-release.json"), scales=results, completed_utc=utc_now(),
        ))
        print(f"Completed eight-arm evaluation: {out / 'test-overview.json'}", flush=True)


if __name__ == "__main__":
    main()

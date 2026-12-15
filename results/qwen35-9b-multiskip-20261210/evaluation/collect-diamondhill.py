"""Verify DiamondHill shards and hand them to the existing four-gear scorer."""

import fcntl
import hashlib
import io
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
REMOTE = "/media/P4501/skipllm-runs/qwen35-9b-multiskip-20261210/evaluation-diamondhill"
ARM = "four-gear-full"
RUN = ROOT / "arms" / ARM


def ssh(command):
    return subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "DiamondHill", command],
                          stdout=subprocess.PIPE, timeout=45, check=True).stdout


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic(path, payload):
    tmp = path.with_suffix(".import-tmp")
    tmp.write_bytes(payload)
    tmp.replace(path)


def encode(obj):
    return (json.dumps(obj, indent=2) + "\n").encode()


def verify_remote_plan(local, remote):
    omit = {"model", "arms", "four_gear_executor", "routing_lock_sha256"}
    if {k: v for k, v in local.items() if k not in omit} != {k: v for k, v in remote.items() if k not in omit}:
        raise ValueError("Remote panel recipe differs from the local seal")
    if local["four_gear_executor"]["sha256"] != remote["four_gear_executor"]["sha256"]:
        raise ValueError("Remote executor differs from the local seal")
    exclude = {"checkpoint", "checkpoint_revision"}
    for k, v in local["arms"][ARM].items():
        if k not in exclude and remote["arms"][ARM][k] != v:
            raise ValueError(f"Remote checkpoint metadata differs: {k}")


def collect(folder, group, index, spec, ids, remote, remote_sha, local, local_sha):
    target = RUN / folder
    if (target / "raw.jsonl").is_file():
        return
    prefix = shlex.quote(f"{REMOTE}/arms/{ARM}/{folder}")
    archive = ssh(f"tar -czf - -C {prefix} raw.jsonl diamondhill.json decode-recipe.json")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        receipt = json.load(bundle.extractfile("diamondhill.json"))
        recipe = json.load(bundle.extractfile("decode-recipe.json"))
        raw = bundle.extractfile("raw.jsonl").read()
    expected = {
        "arm": ARM, "group": group, "shard": index, "shards": spec["shards"], "cap": spec["cap"],
        "thresholds": None, "plan_sha256": remote_sha, "raw_sha256": digest(raw),
        "checkpoint_sha256": local["arms"][ARM]["checkpoint_sha256"],
        "executor_sha256": local["four_gear_executor"]["sha256"],
        "evaluator_sha256": local["four_gear_evaluator_sha256"],
    }
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Remote receipt differs from the sealed recipe: {folder}")
    expected_recipe = dict(plan_sha256=remote_sha, group=group, arm=ARM, shard=index,
                           **remote["arms"][ARM]["checkpoint_revision"])
    if recipe != expected_recipe:
        raise ValueError(f"Unexpected remote decode recipe: {folder}")
    rows = [json.loads(line) for line in raw.split(b"\n") if line]
    if [r["id"] for r in rows] != ids:
        raise ValueError(f"Question IDs changed in {folder}")
    for row in rows:
        n = row["completion_tokens"]
        if (row["arch_mode"] != "dyn20_24_28_32" or row["short_depth"] != 20 or row["full_depth"] != 32
                or not 0 < n <= spec["cap"] or len(row["token_ids"]) != n
                or len(row["decode_depths"]) != n - 1 or any(d != 32 for d in row["decode_depths"])):
            raise ValueError(f"Invalid full-depth trace: {row['id']}")
    target.mkdir(parents=True, exist_ok=True)
    with (target / "write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (target / "raw.jsonl").is_file():
            atomic(target / "diamondhill.json", encode({**receipt, "remote_decode_recipe": recipe}))
            local_recipe = dict(plan_sha256=local_sha, group=group, arm=ARM, shard=index,
                                **local["arms"][ARM]["checkpoint_revision"])
            atomic(target / "decode-recipe.json", encode(local_recipe))
            atomic(target / "raw.jsonl", raw)
    print(f"Imported {len(rows)} questions from HIP {receipt['hip_device']} into {folder}", flush=True)


def main():
    while not (RUN / "preflight.json").is_file():
        if subprocess.run(["tmux", "has-session", "-t", "=skipllm-9b-four-gear-prepare-full"],
                          stderr=subprocess.DEVNULL).returncode:
            if not (RUN / "preflight.json").is_file():
                raise RuntimeError("Full-depth local preflight exited before publishing its receipt")
        time.sleep(5)
    payload = (RUN / "evaluation-plan.json").read_bytes()
    local, local_sha = json.loads(payload), digest(payload)
    prompts, folders = {}, {}
    for group, spec in local["groups"].items():
        panel = RUN / "panels" / group
        data = (panel / "test-prompts.jsonl").read_bytes()
        if digest(data) != read(panel / "plan.json")["sha256"]["test-prompts.jsonl"]:
            raise ValueError(f"Changed local prompt file: {group}")
        prompts[group] = [json.loads(line)["id"] for line in data.split(b"\n") if line]
        folders[group] = [Path(f"decode/{group}/{ARM}/shard-{i}-of-{spec['shards']}")
                          for i in range(spec["shards"])]
    remote_root = shlex.quote(f"{REMOTE}/arms/{ARM}")
    scores, remote_sha = {}, None
    while len(scores) < len(folders):
        try:
            if remote_sha is None:
                blob = ssh(f"cd {remote_root} && cat evaluation-plan.json")
                remote = json.loads(blob)
                verify_remote_plan(local, remote)
                remote_sha = digest(blob)
            output = ssh(f"cd {remote_root} && if test -d decode; then find decode -name diamondhill.json -type f; fi")
            ready = set(output.decode().splitlines())
            for group, paths in folders.items():
                spec = local["groups"][group]
                for index, folder in enumerate(paths):
                    if str(folder / "diamondhill.json") in ready:
                        collect(folder, group, index, spec, prompts[group][index::spec["shards"]],
                                remote, remote_sha, local, local_sha)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            print(f"DiamondHill transfer will retry: {error}", flush=True)
        for group, paths in folders.items():
            if group in scores or not all((RUN / path / "raw.jsonl").is_file() for path in paths):
                continue
            if group == "math-canonical-extra" and "math-primary" not in scores:
                continue
            subprocess.run([sys.executable, "-u", str(REPO / "qwen_9b_multiskip_eval.py"), "score", "--out", str(ROOT),
                            "--arm", ARM, "--group", group], check=True)
            scores[group] = "complete"
        atomic(RUN / "progress.json", encode({
            "source": "DiamondHill MI250", "remote_plan_sha256": remote_sha,
            "panels": {group: {"total_shards": len(paths),
                               "finished_shards": sum((RUN / path / "raw.jsonl").is_file() for path in paths),
                               "score_status": scores.get(group)} for group, paths in folders.items()},
        }))
        if len(scores) < len(folders):
            time.sleep(30)
    atomic(RUN / "complete.json", encode({"eval_plan_sha256": local_sha, "reports": scores}))


if __name__ == "__main__":
    with (ROOT / "diamondhill-collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()

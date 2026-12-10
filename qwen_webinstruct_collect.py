"""Collect checked vLLM and MI250 shards for the locked 30k WebInstruct rollout."""

import argparse
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

from experiment import write_json
from qwen_math_cot_v3 import load_plan, sealed_rows
from qwen_webinstruct_scale import OUT, SCIENCE
from teacher_rollouts import digest, write_jsonl


DIAMOND_ROOT = "/media/P4501/skipllm-runs/qwen35-webinstruct-30k-20261207"
EXTERNAL = {
    17: ("X570", "/media/990Pro/skipllmDATA/vllm-test/rollout-30k-shard-17/rollout/sample2"),
    18: (None, "local-shard-18/sample2"),
    19: ("Precision", "/media/990Pro/skipllm-vllm/rollout-30k-shard-19/rollout/sample2"),
}
SHARDS = 20


def ssh(host, command, *, timeout=40):
    return subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", host, command],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=True).stdout


def archive_files(host, directory, file_args):
    payload = ssh(host, f"cd {shlex.quote(directory)} && tar -czf - -- {file_args}")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive:
            if not member.isfile() or Path(member.name).name != member.name or member.name in files:
                raise ValueError(f"Unexpected member returned by {host}")
            files[member.name] = archive.extractfile(member).read()
    return files


def parse_rows(data):
    return [json.loads(line) for line in data.decode("utf-8").split("\n") if line]


def from_diamond(shard):
    path = f"{DIAMOND_ROOT}/rollout/shard-{shard}"
    files = archive_files("DiamondHill", path, "complete.json assignment.json batch-*.jsonl batch-*.meta.json")
    done = json.loads(files["complete.json"])
    rows = []
    raw_files = sorted(name for name in files if name.startswith("batch-") and name.endswith(".jsonl"))
    for name in raw_files:
        record = json.loads(files[name.removesuffix(".jsonl") + ".meta.json"])
        if hashlib.sha256(files[name]).hexdigest() != record["raw_sha256"]:
            raise ValueError(f"Corrupt transferred batch in shard {shard}: {name}")
        batch = parse_rows(files[name])
        if len(batch) != record["samples"]:
            raise ValueError(f"Incorrect batch sample count in shard {shard}: {name}")
        rows.extend(batch)
    if done["samples"] != len(rows):
        raise ValueError(f"Incorrect completed sample count in DiamondHill shard {shard}")
    return rows, {**done, "host": "DiamondHill", "backend": "transformers-rocm",
                  "remote_assignment": json.loads(files["assignment.json"])}


def external_location(root, shard):
    config = root / "dispatch" / f"shard-{shard}.json"
    if config.is_file():
        data = load_plan(config)
        return data["host"], data["directory"]
    return EXTERNAL.get(shard)


def from_vllm(root, location):
    host, directory = location
    if host is None:
        path = root / directory
        files = {name: (path / name).read_bytes() for name in ("raw.jsonl", "shard-meta.json")}
    else:
        files = archive_files(host, directory, "raw.jsonl shard-meta.json")
    return parse_rows(files["raw.jsonl"]), {**json.loads(files["shard-meta.json"]), "host": host or "local",
                                          "backend": "vllm", "source": str(directory)}


def harvest(root, prompts, directory):
    try:
        done = set(map(int, ssh("DiamondHill", f"find {shlex.quote(DIAMOND_ROOT + '/rollout')} "
                               "-mindepth 2 -maxdepth 2 -name complete.json -printf '%h\\n' "
                               "| sed 's@.*/shard-@@'").split()))
    except (subprocess.SubprocessError, OSError):
        done = set()
    for shard in range(SHARDS):
        path = directory / f"shard-{shard}"
        if (path / "shard-meta.json").is_file():
            continue
        location = external_location(root, shard)
        if not location and shard not in done:
            continue
        try:
            rows, info = from_vllm(root, location) if location else from_diamond(shard)
        except (subprocess.SubprocessError, OSError):
            continue
        expected = [(row["id"], slot) for row in prompts[shard::SHARDS] for slot in (0, 1)]
        if [(row["id"], row["sample"]) for row in rows] != expected:
            raise ValueError(f"Shard {shard} does not match its locked question IDs")
        for row in rows:
            row.setdefault("origin", "webinstruct_9b_expansion")
        path.mkdir(exist_ok=True)
        raw = path / "raw.jsonl"
        write_jsonl(raw.with_suffix(".part"), rows)
        raw.with_suffix(".part").replace(raw)
        write_json(path / "shard-meta.json", {
            **info, "global_shard": shard, "model": info.get("model", "Qwen3.5-9B"),
            "raw_sha256": digest(raw), "actual_questions": len(expected) // 2,
        })
        print(f"Collected shard {shard}: {len(rows)} draws from {info['host']}", flush=True)


def assemble(root, order):
    local = root / "9b-verification"
    api = root / "flash-next" / "verification"
    old = SCIENCE / "expansion-v1" / "qualified-pilot"
    rescue = SCIENCE / "expansion-v1" / "9b-fn-rescue" / "verification"
    sources = {"new_9b": (local, "report.json"), "direct_fn": (api, "report.json"),
               "reused_9b": (old, "qualification.json"), "reused_fn_rescue": (rescue, "report.json")}
    rows, counts = [], {}
    previously_used = set()
    for label, (directory, manifest) in sources.items():
        report = load_plan(directory / manifest)
        source_rows = sealed_rows(directory, report, "answer-verified.jsonl")
        if label.startswith("reused"):
            source_rows = [row for row in source_rows if order.get(row["id"]) == "pilot"]
        else:
            expected = "fn" if label == "direct_fn" else "9b"
            if any(order.get(row["id"]) != expected for row in source_rows):
                raise ValueError(f"Out-of-cohort row in {label}")
        source_ids = {row["id"] for row in source_rows}
        if previously_used & source_ids:
            raise ValueError(f"Cross-teacher duplicate in {label}")
        previously_used |= source_ids
        rows.extend({**row, "rollout_cohort": label} for row in source_rows)
        counts[label] = {"questions": len(source_ids), "traces": len(source_rows),
                         "report_sha256": digest(directory / manifest)}
    weights = Counter()
    for row in rows:
        weights[row["id"]] += row["question_weight"]
    if any(abs(value - 1.0) > 1e-6 for value in weights.values()):
        raise ValueError("Assembled training traces are not balanced by question")
    destination = root / "train-sft-top2.jsonl"
    write_jsonl(destination, rows)
    result = {
        "sampled_questions": len(order), "verified_questions": len(weights), "verified_traces": len(rows),
        "verified_questions_by_domain": dict(Counter({row["id"]: row["category"] for row in rows}.values())),
        "by_source": counts, "rollout_plan_sha256": digest(root / "plan.json"),
        "training_traces_sha256": digest(destination),
    }
    write_json(root / "complete.json", result)
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    root = args.out
    registry = load_plan(root / "plan.json")
    for name, sha in registry["sha256"].items():
        if digest(root / name) != sha:
            raise ValueError(f"Locked rollout input changed: {name}")
    local = root / "9b-selection"
    fn = root / "fn-selection"
    prompts = sealed_rows(local, load_plan(local / "plan.json"), "train-prompts.jsonl")
    api_prompts = sealed_rows(fn, load_plan(fn / "plan.json"), "train-prompts.jsonl")
    reuse = sealed_rows(root, registry, "reused-pilot-ids.jsonl")
    order = ({row["id"]: "9b" for row in prompts} | {row["id"]: "fn" for row in api_prompts}
             | {row["id"]: "pilot" for row in reuse})
    if len(order) != registry["questions"]:
        raise ValueError("Rollout ID assignments changed")
    directory = root / "collected"
    directory.mkdir(exist_ok=True)
    while True:
        harvest(root, prompts, directory)
        shards = sorted(directory.glob("shard-*/shard-meta.json"))
        print(f"Collected {len(shards)}/{SHARDS} 9B shards", flush=True)
        if args.once:
            return
        if len(shards) == SHARDS:
            break
        time.sleep(30)
    reports = root / "9b-verification"
    if not (reports / "report.json").is_file():
        subprocess.run([sys.executable, "-u", "qwen_webinstruct_verify.py", "--selection", str(local),
                        "--shards", *(str(path.parent / "raw.jsonl") for path in shards),
                        "--out", str(reports), "--workers", "24"], check=True)
    while not (root / "flash-next/verification/report.json").is_file():
        time.sleep(20)
    assemble(root, order)


if __name__ == "__main__":
    main()

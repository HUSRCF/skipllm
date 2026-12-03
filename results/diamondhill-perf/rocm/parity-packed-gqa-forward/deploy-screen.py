"""Send one verified benchmark bundle and start a detached DiamondHill screen."""

import argparse
import ast
import hashlib
import io
from pathlib import Path
import re
import shlex
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parent
PROBES = ROOT.parents[1]
PROJECT = PROBES.parents[1]
REMOTE = """
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.umask(0o027)
base = Path("/media/PM4500/skipllm/diamondhill-perf/runs/parity-packed-gqa-forward")
job = base / sys.argv[1]
plan = sys.argv[2]
base.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix=".upload-", dir=base) as parent:
    stage = Path(parent) / "bundle"
    stage.mkdir()
    subprocess.run(["tar", "-xzf", "-", "-C", str(stage)], stdin=sys.stdin.buffer, check=True)
    subprocess.run(["sha256sum", "--quiet", "--check", "SHA256SUMS"], cwd=stage, check=True)
    for script in ("train.sh", "screen.sh"):
        subprocess.run(["bash", "-n", script], cwd=stage, check=True)
    if job.exists():
        if ((job / "SHA256SUMS").read_bytes() != (stage / "SHA256SUMS").read_bytes()
                or (job / "plan").read_text() != plan):
            raise SystemExit("The label already refers to a different bundle")
        print("existing", job)
    else:
        (stage / "plan").write_text(plan)
        stage.rename(job)
    if not (job / "finished").exists() and not (job / "worker.pid").exists():
        with (job / "worker.log").open("ab") as log:
            subprocess.run(["setsid", "--fork", "/bin/bash", str(job / "screen.sh"), str(job), plan],
                           stdin=subprocess.DEVNULL, stdout=log, stderr=log, check=True)
        print("launched", job)
if (job / "worker.pid").is_file():
    print("pid", (job / "worker.pid").read_text().strip())
"""

STATUS = """
import json
from pathlib import Path
import sys

base = Path("/media/PM4500/skipllm/diamondhill-perf/runs/parity-packed-gqa-forward")
job = base / sys.argv[1]
if not job.exists():
    raise SystemExit("Unknown run")
pid = (job / "worker.pid").read_text().strip() if (job / "worker.pid").is_file() else ""
process = Path("/proc") / pid / "cmdline"
try:
    live = bool(pid and str(job).encode() in process.read_bytes())
except (FileNotFoundError, ProcessLookupError):
    live = False
finished = job / "finished"
summary = dict(label=job.name, pid=pid, live=live, exit=int(finished.read_text()) if finished.exists() else None, cards={})
for hip in (0, 2, 4, 6):
    report = job / f"hip{hip}.json"
    exit_path = job / f"hip{hip}.exit"
    runs = sorted(base.glob(f"{job.name}-hip{hip}-*"))
    card = dict(exit=int(exit_path.read_text()) if exit_path.exists() else None)
    if report.is_file():
        data = json.loads(report.read_text())
        card["pairs"] = [{key: row[key] for key in ("tps", "speedup_pct", "exact")} for row in data["pairs"]]
    elif runs:
        last = runs[-1]
        card["arm"] = last.name.split(f"-hip{hip}-", 1)[1]
        curve = last / "curve.jsonl"
        if curve.is_file():
            lines = curve.read_text().splitlines()
            if lines:
                card["step"] = json.loads(lines[-1])["step"]
        log = last / "step.log"
        if exit_path.exists() and log.is_file():
            card["error"] = next((line for line in log.read_text().splitlines()
                                  if "Error:" in line or "error:" in line), "")[:450]
    summary["cards"][hip] = card
for name in ("delta-replay", "delta-schedule"):
    replay = job / name
    if replay.is_dir():
        done = replay / "finished"
        summary[name] = dict(exit=int(done.read_text()) if done.exists() else None,
                             available=sorted(path.name for path in replay.glob("*.json")))
summary["operator_results"] = sorted(path.name for pattern in ("orientation-*.json", "ffn-*.json", "vocab-*.json",
                                                               "attention-*.json")
                                     for path in job.glob(pattern))
print(json.dumps(summary))
"""

COLLECT = """
from pathlib import Path
import sys
import tarfile

base = Path("/media/PM4500/skipllm/diamondhill-perf/runs/parity-packed-gqa-forward")
job = base / sys.argv[1]
if not (job / "finished").is_file():
    raise SystemExit("The worker has not finished")
files = [path for path in job.iterdir() if path.is_file() and
         (path.name == "finished" or path.suffix in {".json", ".log", ".exit"})]
for name in ("delta-replay", "delta-schedule"):
    files.extend(path for path in (job / name).glob("*") if path.is_file() and
                 (path.name == "finished" or path.suffix in {".json", ".log"}))
for directory in job.glob("attention-pmc-*"):
    files.extend(path for path in directory.rglob("*.csv") if path.is_file())
for arm in sorted(base.glob(f"{job.name}-hip*-*")):
    for name in ("design.json", "done.json", "audit.json", "curve.jsonl", "dev.jsonl",
                 "timing-device.json", "step.log"):
        path = arm / name
        if path.is_file():
            files.append(path)
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
    for path in files:
        if path.stat().st_size <= 5_000_000:
            archive.add(path, arcname=str(path.relative_to(base)), recursive=False)
"""


def bundle():
    with tarfile.open(ROOT / "candidate-overlay.tar.gz") as source:
        entrypoints = {Path(f.name).stem for f in source.getmembers() if f.name.startswith("code/")}
    modules = {file.stem: file for folder in (PROJECT, PROBES) for file in folder.glob("*.py")}
    pending = entrypoints | {"ddp_probe", "native_reader_web_train", "native_reader_shared_gqa",
                             "ffn_gradient_orientation_probe", "ffn_forward_pipeline_probe",
                             "ffn_weight_address_probe", "vocab_partial_retention_probe",
                             "vocab_dual_projection_probe", "vocab_wide_projection_tune",
                             "attention_kv_wide_key_probe", "attention_kv_issue_probe",
                             "attention_kv_operand_pack_probe"}
    included = set()
    payloads = {}
    while pending:
        name = pending.pop()
        if name in included:
            continue
        included.add(name)
        path = modules[name]
        content = path.read_bytes()
        payloads[f"code/{path.name}"] = content
        for node in ast.walk(ast.parse(content)):
            if isinstance(node, ast.ImportFrom) and node.module in modules:
                pending.add(node.module)
            elif isinstance(node, ast.Import):
                pending.update(alias.name for alias in node.names if alias.name in modules)
    for name in ("train.sh", "abba.py", "screen.sh"):
        payloads[name] = (ROOT / name).read_bytes()
    payloads["code/vocab_lt_scan.cc"] = (PROBES / "vocab_lt_scan.cc").read_bytes()
    for name in ("vocab_pair_ce.hip", "vocab_lds_ce.hip", "fused_exact_vocab_ce.hip", "packed_vocab_ce.hip"):
        payloads[f"code/{name}"] = (PROBES / name).read_bytes()
    payloads["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(payloads.items())
    ).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, content in sorted(payloads.items()):
            item = tarfile.TarInfo(name)
            item.size = len(content)
            item.mode = 0o644
            archive.addfile(item, io.BytesIO(content))
    return stream.getvalue()


def ssh_command(program, label, *arguments):
    command = "python3 -c " + shlex.quote(program) + " " + shlex.join((label, *arguments))
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=7", "-o", "ServerAliveInterval=8",
            "-o", "ServerAliveCountMax=3", "DiamondHill", command]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--plan", choices=("screen", "delta-schedule", "ffn-orientation",
                                          "ffn-orientation-direct", "ffn-forward-pipeline",
                                          "ffn-weight-address", "ffn-pipeline-graph",
                                          "vocab-paired-lanes", "vocab-lds", "vocab-lds-tight",
                                          "vocab-lds-balanced", "vocab-dual-projection",
                                          "vocab-wide-tune", "attention-wide-key",
                                          "attention-wide-key-transpose", "attention-wide-key-pmc",
                                          "attention-kv-issue", "attention-kv-output-layout",
                                          "attention-kv-operand-pack", "attention-kv-word-pack"), default="screen")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--collect", type=Path, metavar="ARCHIVE")
    args = parser.parse_args()
    if not re.fullmatch(r"screen-[a-z0-9-]+", args.label):
        parser.error("Use a distinct label beginning with screen-")
    if args.status:
        subprocess.run(ssh_command(STATUS, args.label), check=True)
    elif args.collect:
        data = subprocess.check_output(ssh_command(COLLECT, args.label))
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            if not archive.getmember(f"{args.label}/finished").isfile():
                raise ValueError("Incomplete results archive")
        args.collect.parent.mkdir(parents=True, exist_ok=True)
        args.collect.write_bytes(data)
        print(f"Collected {len(data):,} bytes into {args.collect}")
    else:
        data = bundle()
        print(f"Transferring {len(data):,} bytes in one SSH request", flush=True)
        subprocess.run(ssh_command(REMOTE, args.label, args.plan), input=data, check=True)


if __name__ == "__main__":
    main()

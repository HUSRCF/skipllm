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

def find_error(path):
    if not path.is_file():
        return ""
    with path.open("rb") as log:
        log.seek(max(path.stat().st_size - 32768, 0))
        lines = log.read().decode(errors="replace").splitlines()
    return next((line for line in reversed(lines) if "Error:" in line or "error:" in line), "")[:450]

def read_status(label):
    job = base / label
    if not job.exists():
        raise SystemExit(f"Unknown run: {label}")
    pid = (job / "worker.pid").read_text().strip() if (job / "worker.pid").is_file() else ""
    process = Path("/proc") / pid / "cmdline"
    try:
        live = bool(pid and str(job).encode() in process.read_bytes())
    except (FileNotFoundError, ProcessLookupError):
        live = False
    finished = job / "finished"
    status = dict(label=job.name, pid=pid, live=live, exit=int(finished.read_text()) if finished.exists() else None,
                  cards={})
    if (job / "after").is_file():
        dependency = (job / "after").read_text().strip()
        if not (base / dependency / "finished").is_file():
            status["waiting_for"] = dependency
    dp4 = [job / log.stem for log in sorted(job.glob("qwen-middle-dp4-*.log"))]
    if dp4:
        status["qwen_dp4_arms"] = [dict(name=arm.name, done=(arm / "benchmark.json").is_file()) for arm in dp4]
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
                complete = curve.read_text().rpartition("\\n")[0]
                if complete:
                    card["step"] = json.loads(complete.rsplit("\\n", 1)[-1])["step"]
        if card["exit"]:
            parent_error = find_error(job / f"hip{hip}.log")
            arm_error = find_error(runs[-1] / "step.log") if runs else ""
            card["error"] = arm_error or parent_error
        status["cards"][hip] = card
    for name in ("delta-replay", "delta-schedule"):
        replay = job / name
        if replay.is_dir():
            done = replay / "finished"
            status[name] = dict(exit=int(done.read_text()) if done.exists() else None,
                                available=sorted(path.name for path in replay.glob("*.json")))
    status["operator_results"] = sorted(path.name for pattern in
        ("orientation-*.json", "ffn-*.json", "vocab-*.json", "attention-*.json", "qwen-*.json", "residual-boundary-*.json",
         "writer-qkv-*.json", "rmsnorm-*.json", "down-residual-*.json")
        for path in job.glob(pattern))
    return status

for label in sys.argv[1:]:
    print(json.dumps(read_status(label)))
"""

COLLECT = """
from pathlib import Path
import sys
import tarfile

base = Path("/media/PM4500/skipllm/diamondhill-perf/runs/parity-packed-gqa-forward")
jobs = [base / label for label in sys.argv[1:]]
unfinished = [job.name for job in jobs if not (job / "finished").is_file()]
if unfinished:
    raise SystemExit("Workers have not finished: " + ", ".join(unfinished))

def result_files(job):
    yield from (path for path in job.iterdir() if path.is_file() and
                (path.name == "finished" or path.suffix in {".json", ".log", ".exit"}
                 or path.match("qwen-delta-gates-*.csv") or path.match("qwen-backbone-gemms-*.csv")
                 or path.match("tuning-*.csv")))
    for name in ("delta-replay", "delta-schedule"):
        yield from (path for path in (job / name).glob("*") if path.is_file() and
                    (path.name == "finished" or path.suffix in {".json", ".log"}))
    for directory in job.glob("attention-pmc-*"):
        yield from (path for path in directory.rglob("*.csv") if path.is_file())
    for arm in job.glob("qwen-middle-dp4-*"):
        if arm.is_dir():
            yield from (p for p in arm.iterdir() if p.suffix in {".json", ".jsonl"} and p.is_file())
    for arm in sorted(base.glob(f"{job.name}-hip*-*")):
        for name in ("design.json", "done.json", "audit.json", "curve.jsonl", "dev.jsonl",
                     "timing-device.json", "step.log"):
            path = arm / name
            if path.is_file():
                yield path

with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as archive:
    for job in jobs:
        for path in result_files(job):
            if path.stat().st_size <= 5_000_000:
                archive.add(path, arcname=str(path.relative_to(base)), recursive=False)
"""


def bundle(plan="screen", after=None):
    with tarfile.open(ROOT / "candidate-overlay.tar.gz") as source:
        entrypoints = {Path(f.name).stem for f in source.getmembers() if f.name.startswith("code/")}
    entrypoints.update(re.findall(r"\bmodule=([A-Za-z_]\w*)", (ROOT / "train.sh").read_text()))
    modules = {file.stem: file for folder in (PROJECT, PROBES) for file in folder.glob("*.py")}
    pending = entrypoints | {"ddp_probe", "native_reader_web_train", "native_reader_shared_gqa",
                             "ffn_gradient_orientation_probe", "ffn_forward_pipeline_probe", "ffn_accumulate_train_probe",
                             "ffn_deferred_timeline", "ffn_deferred_cu_probe",
                             "ffn_weight_address_probe", "ffn_interleaved_swiglu_probe", "swiglu_reciprocal_probe",
                             "ffn_weight_concurrent_probe", "residual_next_norm_probe",
                             "vocab_partial_retention_probe",
                             "vocab_dual_projection_probe", "vocab_wide_projection_tune",
                             "reader_bank_layout_probe", "attention_shared_stats_probe", "qwen_fla_retained_state_verify",
                             "attention_kv_wide_key_probe", "attention_kv_issue_probe", "attention_kv_concurrent_probe",
                             "attention_kv_operand_pack_probe", "writer_qkv_weight_probe"}
    if plan == "qwen-sparse-kl-precomputed":
        pending.add("qwen_sparse_kl_train_probe")
    if plan in ("qwen-lookup-swiglu", "qwen-lookup-swiglu-backward", "qwen-swiglu-stress"):
        pending.add("qwen_swiglu_lookup_probe")
    if plan.startswith("qwen-"):
        pending.add("qwen_writer_graph_probe")
    if plan in ("mixed-gradient-operators", "mixed-gradient-overlap"):
        pending.add("vocab_accumulation_probe")
    qwen_gemm_plans = {
        "qwen-delta-gate-gemms": ("math256", "fineweb"),
        "qwen-delta-gate-gemms-math": ("math192", "math320"),
        "qwen-backbone-gemms": ("math192", "math256", "math320", "fineweb"),
    }
    if plan in qwen_gemm_plans:
        pending.update(("gemm_probe", "vocab_lt_scan"))
    if plan.startswith("qwen-fla-pullback"):
        pending.update(("qwen_fla_retained_state_verify", "native_reader_qwen35_pilot"))
    if plan == "qwen-fla-gva-grad" or plan.startswith("qwen-grouped-delta-"):
        pending.add("qwen_fla_gva_grad_probe")
    if plan == "qwen-fla-paired-local":
        pending.add("qwen_fla_paired_local_probe")
    if plan.startswith("qwen-deferred-sft-projections") or plan == "qwen-deferred-math-dp4":
        pending.add("qwen_sft_deferred_projection_probe")
    if plan.startswith("qwen-sft-embedding"):
        pending.add("qwen_sft_embedding_probe")
    if plan == "attention-kv-separate":
        pending.add("attention_kv_separate_probe")
    if plan.startswith("rmsnorm-residual-dx"):
        pending.add("rmsnorm_residual_dx_probe")
    if plan == "down-residual-epilogue":
        pending.add("down_residual_probe")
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
    if plan.startswith("qwen-fla-pullback") or plan in ("qwen-fla-query-key-replay", "qwen-fla-wy-replay"):
        payloads["code/qwen_fla_operators.py"] = (PROBES / "rocm/qwen35-4b-self-distill/operators.py").read_bytes()
    if plan in qwen_gemm_plans:
        qwen = PROBES / "rocm/qwen35-4b-self-distill"
        payloads["qwen-sft-gemm-scan.py"] = (qwen / "sft-gemm-scan.py").read_bytes()
        for kind in qwen_gemm_plans[plan]:
            payloads[f"qwen-gemm-{kind}.json"] = (qwen / f"sft-profile/gemm-shapes/{kind}.json").read_bytes()
    if plan in ("qwen-delta-gate-replay", "qwen-delta-gate-replay-math", "qwen-math-gate-dp4"):
        directory = PROBES / "rocm/qwen35-4b-self-distill/sft-profile/delta-gate-gemm"
        kinds = {
            "qwen-delta-gate-replay": ("math256", "fineweb"),
            "qwen-delta-gate-replay-math": ("math192", "math320"),
            "qwen-math-gate-dp4": ("math192", "math256", "math320"),
        }[plan]
        for kind in kinds:
            payloads[f"tuning-{kind}-additions.csv"] = (directory / f"{kind}.csv").read_bytes()
    if plan == "qwen-backbone-replay":
        directory = PROBES / "rocm/qwen35-4b-self-distill/sft-profile"
        payloads["tuning-base.csv"] = (directory / "gemm-dp4/tuning.csv").read_bytes()
        payloads["tuning-backbone.csv"] = (directory / "backbone-gemms/tuning.csv").read_bytes()
    if plan in ("qwen-middle-checkpoints", "qwen-prebuilt-indices", "qwen-known-active-width",
                "qwen-sparse-kl-precomputed", "qwen-delta-gate-replay", "qwen-delta-gate-replay-math",
                "qwen-backbone-replay",
                "qwen-route-width-prefetch", "qwen-route-width-prefetch-wide", "qwen-lookup-swiglu",
                "qwen-concurrent-readers", "qwen-lookup-swiglu-backward", "qwen-graphed-writer",
                "qwen-graphed-writer-updates", "qwen-graphed-writer-guarded", "qwen-graphed-writer-guarded-timing",
                "qwen-graphed-blocks-updates", "qwen-graphed-blocks-timing", "qwen-graphed-blocks-timing-t256",
                "qwen-fla-query-key-replay", "qwen-fla-wy-replay", "qwen-sft-embedding-replay",
                "qwen-tripled-tail-math", "qwen-tripled-tail-fineweb", "qwen-tripled-tail-split-math",
                "qwen-tripled-tail-split-fineweb", "qwen-tripled-tail-entry-math",
                "qwen-tripled-tail-split-entry-fineweb", "qwen-compact-ffn-math",
                ) or plan.startswith(("qwen-grouped-delta-", "qwen-deferred-sft-projections")):
        payloads["qwen-sft-profile.py"] = (
            PROBES / "rocm/qwen35-4b-self-distill/sft-single-gcd-profile.py"
        ).read_bytes()
    if plan in ("qwen-middle-checkpoints-dp4", "qwen-middle-checkpoints-stress",
                "qwen-prebuilt-indices", "qwen-prebuilt-indices-dp4", "qwen-known-active-width",
                "qwen-fast-sft-stress", "qwen-sparse-kl-precomputed", "qwen-math-padding-stress",
                "qwen-delta-gate-replay", "qwen-delta-gate-replay-math", "qwen-math-gate-dp4",
                "qwen-backbone-replay",
                "qwen-route-width-prefetch", "qwen-route-width-prefetch-wide", "qwen-route-width-dp4", "qwen-route-width-stress",
                "qwen-lookup-swiglu", "qwen-lookup-swiglu-backward", "qwen-concurrent-readers", "qwen-swiglu-stress",
                "qwen-graphed-writer", "qwen-graphed-writer-updates", "qwen-graphed-writer-guarded", "qwen-writer-graph-dp4",
                "qwen-writer-blocks-dp4", "qwen-graphed-writer-guarded-timing", "qwen-graphed-blocks-updates",
                "qwen-graphed-blocks-timing", "qwen-graphed-blocks-timing-t256", "qwen-fla-query-key-replay",
                "qwen-fla-wy-replay", "qwen-sft-embedding-replay", "qwen-sft-embedding-dp4", "qwen-tail-dp4", "qwen-tail-packed-long",
                "qwen-deferred-math-dp4",
                "qwen-tripled-tail-math", "qwen-tripled-tail-fineweb", "qwen-tripled-tail-split-math",
                "qwen-tripled-tail-split-fineweb", "qwen-tripled-tail-entry-math",
                "qwen-tripled-tail-split-entry-fineweb", "qwen-compact-ffn-math",
                ) or plan.startswith(("qwen-grouped-delta-", "qwen-deferred-sft-projections")):
        for name in ("qwen_native_skip.py", "qwen_native_skip_sft.py"):
            payloads[f"qwen-policy/{name}"] = (PROJECT / name).read_bytes()
        payloads["qwen-policy/sft_retained_fla.py"] = (
            PROBES / "rocm/qwen35-4b-self-distill/sft_retained_fla.py"
        ).read_bytes()
    if plan in ("qwen-middle-checkpoints-stress", "qwen-fast-sft-stress", "qwen-math-padding-stress",
                "qwen-route-width-stress", "qwen-swiglu-stress"):
        payloads["qwen-policy/sft_middle_checkpoint_stress.py"] = (
            PROBES / "rocm/qwen35-4b-self-distill/sft_middle_checkpoint_stress.py"
        ).read_bytes()
    if after is not None:
        payloads["after"] = (after + "\n").encode()
    payloads["code/attention-shared-stats.patch"] = (ROOT / "attention-shared-stats.patch").read_bytes()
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
    parser.add_argument("labels", nargs="+", metavar="LABEL")
    parser.add_argument("--after", metavar="LABEL", help="Wait for this job to exit before starting")
    parser.add_argument("--plan", choices=("screen", "delta-schedule", "ffn-orientation",
                                          "ffn-orientation-direct", "ffn-forward-pipeline", "writer-qkv-weight",
                                          "ffn-weight-address", "ffn-pipeline-graph", "ffn-interleaved-swiglu",
                                          "ffn-interleaved-identity", "ffn-swiglu-reciprocal", "ffn-swiglu-reciprocal-all",
                                          "ffn-weight-concurrent", "ffn-weight-output-split", "ffn-weight-down-split", "ffn-weight-overlap-training", "reader-residual-boundary",
                                          "ffn-reuse-partial", "vocab-storage-training", "vocab-storage-combined", "vocab-ce-unroll4",
                                          "vocab-ce-unroll4-long", "vocab-ce4-staged-long", "vocab-ce4-matched-long",
                                          "vocab-deferred-weight", "vocab-deferred-weight-long",
                                          "vocab-deferred-weight-matched", "vocab-early-deep",
                                          "mixed-gradient-operators",
                                          "mixed-gradient-training", "mixed-gradient-overlap",
                                          "forward-buffer-reuse", "guarded-backward-reuse",
                                          "ffn-deferred-train",
                                          "ffn-deferred-down-train", "ffn-deferred-long", "ffn-deferred-exact-stack",
                                          "ffn-deferred-trace", "ffn-deferred-cu-mask", "ffn-deferred-cu-control",
                                          "ffn-deferred-attention", "ffn-deferred-attention-trace",
                                          "ffn-deferred-priority", "ffn-deferred-depth4",
                                          "reader-kv-deferred", "reader-kv-fused", "reader-kv-fused-serial",
                                          "reader-kv-fused-long", "reader-kv-wide-swiglu", "reader-kv-reciprocal",
                                          "reader-kv-ffn-common-stream", "reader-kv-ffn-common-stream-long",
                                          "reader-kv-early", "reader-kv-writer-wait", "reader-kv-writer-wait-trace",
                                          "reader-kv-side-window",
                                          "reader-kv-trace",
                                          "reader-kv-fused-trace", "reader-bank-layout",
                                          "attention-shared-stats", "qwen-retained-state", "qwen-middle-checkpoints",
                                          "qwen-middle-checkpoints-dp4", "qwen-middle-checkpoints-stress",
                                          "qwen-prebuilt-indices", "qwen-prebuilt-indices-dp4", "qwen-known-active-width",
                                          "qwen-fast-sft-stress", "qwen-sparse-kl-precomputed", "qwen-math-padding-stress",
                                          "qwen-delta-gate-gemms", "qwen-delta-gate-gemms-math", "qwen-backbone-gemms", "qwen-delta-gate-replay",
                                          "qwen-delta-gate-replay-math", "qwen-backbone-replay",
                                          "qwen-math-gate-dp4", "qwen-route-width-prefetch",
                                          "qwen-route-width-prefetch-wide", "qwen-route-width-dp4", "qwen-route-width-stress",
                                          "qwen-lookup-swiglu",
                                          "qwen-concurrent-readers", "qwen-lookup-swiglu-backward", "qwen-swiglu-stress",
                                          "qwen-fla-pullback", "qwen-fla-pullback-sft", "qwen-fla-query-key-replay",
                                          "qwen-fla-gva-grad", "qwen-fla-paired-local",
                                          "qwen-tripled-tail-math", "qwen-tripled-tail-fineweb",
                                          "qwen-tripled-tail-split-math", "qwen-tripled-tail-split-fineweb",
                                          "qwen-tripled-tail-entry-math", "qwen-tripled-tail-split-entry-fineweb",
                                          "qwen-compact-ffn-math", "qwen-grouped-delta-replay", "qwen-grouped-delta-matched-local",
                                          "qwen-grouped-delta-paired-local", "qwen-deferred-sft-projections", "qwen-deferred-sft-projections-all",
                                          "qwen-deferred-sft-projections-vocab", "qwen-deferred-sft-projections-all-and-vocab",
                                          "qwen-deferred-sft-projections-guarded", "qwen-deferred-sft-projections-copy-down",
                                          "qwen-fla-wy-replay", "qwen-sft-embedding", "qwen-sft-embedding-replay",
                                          "qwen-sft-embedding-dp4", "qwen-tail-dp4", "qwen-tail-packed-long", "qwen-deferred-math-dp4",
                                          "qwen-graphed-writer", "qwen-graphed-writer-updates", "qwen-graphed-writer-guarded",
                                          "qwen-graphed-writer-guarded-timing", "qwen-writer-graph-dp4",
                                          "qwen-graphed-blocks-updates", "qwen-graphed-blocks-timing", "qwen-graphed-blocks-timing-t256",
                                          "qwen-writer-blocks-dp4",
                                          "vocab-paired-lanes", "vocab-lds", "vocab-lds-tight",
                                          "vocab-lds-balanced", "vocab-dual-projection", "vocab-weight-overlap",
                                          "vocab-wide-tune", "attention-wide-key",
                                          "attention-wide-key-transpose", "attention-wide-key-pmc",
                                          "attention-kv-issue", "attention-kv-output-layout", "attention-kv-concurrent",
                                          "attention-kv-separate", "attention-kv-operand-pack", "attention-kv-word-pack",
                                          "rmsnorm-residual-dx", "rmsnorm-residual-dx-concurrent",
                                          "down-residual-epilogue"),
                        default="screen")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true")
    mode.add_argument("--collect", type=Path, metavar="ARCHIVE")
    args = parser.parse_args()
    if any(not re.fullmatch(r"screen-[a-z0-9-]+", label) for label in args.labels):
        parser.error("Use a distinct label beginning with screen-")
    label, *other_labels = args.labels
    if other_labels and not (args.status or args.collect):
        parser.error("Supply exactly one label when launching")
    if len(set(args.labels)) != len(args.labels):
        parser.error("Use each label only once")
    if args.after is not None and (
        args.status or args.collect or args.after == label or not re.fullmatch(r"screen-[a-z0-9-]+", args.after)
    ):
        parser.error("Supply a different valid label as a dependency when launching")
    if args.status:
        subprocess.run(ssh_command(STATUS, label, *other_labels), check=True)
    elif args.collect:
        data = subprocess.check_output(ssh_command(COLLECT, label, *other_labels))
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for run in args.labels:
                if not archive.getmember(f"{run}/finished").isfile():
                    raise ValueError(f"Incomplete results archive for {run}")
        args.collect.parent.mkdir(parents=True, exist_ok=True)
        args.collect.write_bytes(data)
        print(f"Collected {len(data):,} bytes into {args.collect}")
    else:
        data = bundle(args.plan, args.after)
        print(f"Transferring {len(data):,} bytes in one SSH request", flush=True)
        subprocess.run(ssh_command(REMOTE, label, args.plan), input=data, check=True)


if __name__ == "__main__":
    main()

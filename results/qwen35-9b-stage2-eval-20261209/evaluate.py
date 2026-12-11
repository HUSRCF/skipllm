"""Evaluate a 9B SFT arm on the already sealed 9B baseline panels."""

import argparse
from collections import Counter
import fcntl
from functools import partial
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BASELINE = REPO / "results/qwen35-9b-baseline-eval-20261208"
sys.path.insert(0, str(REPO))

from native_reader_qwen35_pilot import write_json
from qwen_9b_eval_dispatch import dispatch
from teacher_rollouts import digest, read_jsonl


def read(path):
    return json.loads(path.read_text())


def baseline_module(name):
    spec = importlib.util.spec_from_file_location(f"baseline_{name}", BASELINE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def experiment():
    config = read(ROOT / "experiment-plan.json")
    for path, expected in config["input_sha256"].items():
        if digest(REPO / path) != expected:
            raise ValueError(f"Changed evaluation input: {path}")
    return config


def link_input(path, source):
    if path.is_symlink() and path.resolve() == source.resolve():
        return
    if path.exists() or path.is_symlink():
        raise ValueError(f"Unexpected evaluation input already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(source)


def locked_threshold(config, directory, inventory, design):
    routing = config["routing"]
    calibration = REPO / routing["calibration"]
    metrics_name = f"subval-step-{config['sft_steps']}.json"
    metrics_path = directory / metrics_name
    if digest(calibration) != routing["subval_sha256"] or digest(metrics_path) != inventory[metrics_name]:
        raise ValueError("The routing calibration inputs changed")
    target_rate = (routing["target_mean_decode_layers"] - 20) / 12
    if not math.isclose(design["route_deep_rate"], target_rate):
        raise ValueError("The training and evaluation routing budgets differ")
    metrics = read(metrics_path)
    lock = {"checkpoint_sha256": inventory["final.pt"],
            "subval_sha256": routing["subval_sha256"],
            "subval_report_sha256": inventory[metrics_name],
            "threshold": float(metrics["subval_tau"]),
            "target_deep_rate": design["route_deep_rate"],
            "subval_realized_decode_deep_rate": metrics["subval_realized_decode_deep_rate"]}
    if not math.isfinite(lock["threshold"]):
        raise ValueError("Invalid joint routing threshold")
    path = ROOT / routing["threshold_file"]
    if path.exists() and read(path) != lock:
        raise ValueError("The existing routing lock refers to a different checkpoint or calibration")
    if not path.exists():
        write_json(path, lock)
    return lock["threshold"]


def prepare_arm(config, arm, run):
    spec = config["arms"][arm]
    directory = ROOT / "checkpoints" / spec["checkpoint"]
    weight = directory / "final.pt"
    completion = read(directory / "done.json")
    design = read(directory / "design.json")
    if completion["total_steps"] != config["sft_steps"] or design["mode"] != spec["architecture"]:
        raise ValueError(f"Wrong SFT checkpoint for {arm}")
    inventory = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        checksum, filename = line.split(maxsplit=1)
        inventory[filename] = checksum
    for name in ("done.json", "design.json"):
        if digest(directory / name) != inventory[name]:
            raise ValueError(f"Changed checkpoint receipt: {name}")
    weights = {"mode": spec["mode"], "checkpoint": str(weight), "checkpoint_sha256": inventory["final.pt"]}
    if spec["mode"] == "dynamic-online":
        weights["threshold"] = locked_threshold(config, directory, inventory, design)

    plan = read(BASELINE / "evaluation-plan.json")
    plan["arms"] = {arm: weights}
    path = run / "evaluation-plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Evaluation recipe changed for {arm}")
    write_json(path, plan)
    link_input(run / "panels", BASELINE / "panels")
    link_input(run / "math-views.json", BASELINE / "math-views.json")
    reference_check = run / "evalplus-reference-check.json"
    if not reference_check.exists():
        write_json(reference_check, read(BASELINE / reference_check.name))
    return plan


def decode_depth(directory, shards):
    steps = 0
    layer_sum = 0
    histogram = Counter()
    for index in range(shards):
        path = directory / f"shard-{index}-of-{shards}" / "raw.jsonl"
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if "decode_depths" in row:
                    depths = row["decode_depths"]
                    if len(depths) != row["completion_tokens"] - 1 or not set(depths) <= {20, 24, 28, 32}:
                        raise ValueError(f"Invalid four-gear depth trace in {path}")
                    steps += len(depths)
                    layer_sum += sum(depths)
                    histogram.update(depths)
                    continue
                routes = row["decode_routes"]
                short, full = row["short_depth"], row["full_depth"]
                steps += len(routes)
                layer_sum += len(routes) * short + sum(routes) * (full - short)
    result = {"decode_steps": steps, "mean_decoding_layers": layer_sum / steps if steps else None}
    if histogram:
        result["depth_counts"] = {d: histogram[d] for d in (20, 24, 28, 32)}
    return result


def score_panel(config, arm, group, *, run=None):
    if run is None:
        run = ROOT / "arms" / arm
    plan_path = run / "evaluation-plan.json"
    plan = read(plan_path)
    plan_sha = digest(plan_path)
    report_path = run / "decode" / group / "summary.json"
    if report_path.is_file():
        published = read(report_path)
        if published["plan_sha256"] != plan_sha or published["arm"] != arm:
            raise ValueError(f"Existing score differs from this evaluation: {report_path}")
        print(f"{arm} {group}: retained the completed score", flush=True)
        return
    scorer = baseline_module("score")
    scorer.RUN = run

    def timeout(_signal, _frame):
        raise TimeoutError

    signal.signal(signal.SIGALRM, timeout)
    scorer.install_latex_parser()
    reports = scorer.grade(group, plan)
    reference = config["arms"][arm]["paired_baseline"]
    for name in dict.fromkeys(("native32-stock", reference)):
        reference_root = BASELINE / "decode"
        audit = reference_root / group / name / "audit.jsonl"
        if digest(audit) != config["baseline_audit_sha256"][group][name]:
            raise ValueError(f"Changed baseline audit: {group}/{name}")
        reports[name] = scorer.index(read_jsonl(audit))
        if reports[name].keys() != reports[arm].keys():
            raise ValueError(f"Paired question IDs differ: {group}/{name}")
        if group == "math-canonical-extra":
            primary = reference_root / "math-primary" / name / "audit.jsonl"
            if digest(primary) != config["baseline_audit_sha256"]["math-primary"][name]:
                raise ValueError(f"Changed primary math audit: {name}")
            link_input(run / "decode/math-primary" / name, primary.parent)

    original_cohort = scorer.cohort

    def paired_cohort(ids, audits):
        ids = list(dict.fromkeys(ids))
        result = original_cohort(ids, audits)
        if ids and reference != "native32-stock":
            candidate = {qid: audits[arm][qid]["status"] == "correct" for qid in ids}
            baseline = {qid: audits[reference][qid]["status"] == "correct" for qid in ids}
            result["paired_minus_stage1"] = scorer.paired_accuracy_comparison(
                candidate, baseline, ids, full_precision=True
            )
        return result

    scorer.cohort = paired_cohort
    if group.startswith("math-"):
        panels = scorer.math_reports(group, plan, reports)
    else:
        sample = reports[arm]
        panels = {
            name: paired_cohort([qid for qid, row in sample.items() if row["panel"] == name], reports)
            for name in dict.fromkeys(row["panel"] for row in sample.values())
        }
    directory = run / "decode" / group
    write_json(report_path, {
        "plan_sha256": plan_sha,
        "arm": arm,
        "paired_baseline": reference,
        "max_new_tokens": plan["groups"][group]["cap"],
        "decode_depth": decode_depth(directory / arm, plan["groups"][group]["shards"]),
        "panels": panels,
    })
    print(f"{arm} {group}: scored {plan['groups'][group]['questions']} questions", flush=True)


def start_scorer(run, arm, group):
    with (run / "score.log").open("a") as log:
        return subprocess.Popen([sys.executable, "-u", str(__file__), arm, "--score", group],
                                stdout=log, stderr=subprocess.STDOUT)


def launch_online(engine, plan, task, uuid):
    group, arm, index = task
    spec, weights = plan["groups"][group], plan["arms"][arm]
    folder = engine.shard_directory(plan, task)
    folder.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "_QWEN_NSKIP_EVAL_ISOLATED": "1",
           "PYTHONPATH": f"{engine.FLA}:{REPO}:{os.environ.get('PYTHONPATH', '')}"}
    cmd = [sys.executable, "-u", str(REPO / "qwen_native_skip_eval.py"), "shard-decode",
           "--partition", "test", "--data", str(engine.RUN / "panels" / group),
           "--model", plan["model"], "--mode", weights["mode"], "--ckpt", weights["checkpoint"],
           "--threshold", str(weights["threshold"]), "--resume-shard", "--max-tokens", str(spec["cap"]),
           "--shard-index", str(index), "--num-shards", str(spec["shards"]), "--devices", "0",
           "--out", str(folder.parent)]
    log = (folder / "decode.log").open("a")
    try:
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log
    except BaseException:
        log.close()
        raise


def main():
    config = experiment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=config["arms"])
    parser.add_argument("--devices", nargs="+", type=int, default=[4, 5, 6, 7])
    parser.add_argument("--score", choices=("evalplus", "science", "math-primary", "math-canonical-extra"))
    args = parser.parse_args()
    if args.score:
        score_panel(config, args.arm, args.score)
        return
    run = ROOT / "arms" / args.arm
    run.mkdir(exist_ok=True, parents=True)
    with (run / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare_arm(config, args.arm, run)
        engine = baseline_module("evaluate")
        engine.RUN = run
        engine.score = partial(start_scorer, run, args.arm)
        if config["arms"][args.arm]["mode"] == "dynamic-online":
            engine.launch = partial(launch_online, engine)
        engine.preflight(plan)
        if read(run / "preflight.json")["stock"] != read(BASELINE / "preflight.json")["stock"]:
            raise ValueError("The stock model weights differ from the baseline run")
        print(f"{args.arm} preflight complete", flush=True)
        dispatch(engine, plan, args.devices)


if __name__ == "__main__":
    main()

"""Single-card, matched-prompt timing and answer receipts for the five 9B budgets."""

from collections import Counter
import json
import os
from pathlib import Path
import random
import signal
import sys
import time

import supplement as evaluation

from native_reader_gpu_availability import (
    TIMING_GPU_BUSY, TimingGPUOccupied, check_timing_gpu, run_on_idle_4090,
)
from qwen_9b_multiskip_eval import summarize_timing


ROOT = evaluation.OUT
RUN9 = evaluation.TRAIN9
OUT = ROOT/"timing"


def recipe():
    parent = ROOT/"eval-9b"
    spec_path = parent/"inputs.json"
    spec = evaluation.read(spec_path)
    lock = evaluation.read(parent/"thresholds.json")
    if lock["spec_sha256"] != evaluation.digest(spec_path):
        raise ValueError("Calibration differs from the supplement plan")
    source = RUN9/"evaluation/timing-recipe.json"
    schedule = evaluation.read(source)["schedule"]
    modes = {name: item["thresholds"] for name, item in lock["budgets"].items()}
    modes["locked"] = spec["baseline_thresholds"]
    modes["32.0"] = None
    return {"spec": spec, "schedule": schedule, "modes": modes, "source_sha256": evaluation.digest(source),
            "calibration_sha256": evaluation.digest(parent/"thresholds.json")}


def worker():
    from qwen_math_cot_eval import STOP_SET, select_stratified_timing_prompts
    from qwen_math_cot_v2 import install_latex_parser, sanitize_inline_breaks
    from teacher_rollouts import read_jsonl

    p = OUT/"recipe.json"
    plan = evaluation.read(p)
    model, tok, device = evaluation.model_bundle(plan["spec"])
    s = plan["schedule"]
    prompt_file = Path(s["source"])
    if evaluation.digest(prompt_file) != s["source_sha256"]:
        raise ValueError("The pilot timing prompt file changed")
    panel = select_stratified_timing_prompts(read_jsonl(prompt_file), s["num_prompts"], seed=s["seed"])
    if [row["id"] for row in panel] != s["question_ids"]:
        raise ValueError("Incorrect timing roster")
    cap = s["max_new_tokens"]
    rng = random.Random(s["seed"])
    modes = plan["modes"]
    records = {name: [] for name in modes}
    encoded = [(row, evaluation.prompt_ids(tok, row)) for row in panel]
    check_timing_gpu()
    for thresholds in modes.values():
        for _, ids in encoded[:2]:
            evaluation.greedy_four_gear(model, ids, min(32, cap), device, thresholds=thresholds)
    for index, (row, ids) in enumerate(encoded, 1):
        order = list(modes)
        rng.shuffle(order)
        for name in order:
            check_timing_gpu()
            measured = evaluation.greedy_four_gear(model, ids, cap, device, thresholds=modes[name])
            tokens = measured.pop("token_ids")
            stopped = tokens[-1] in STOP_SET
            records[name].append({"id": row["id"], "token_ids": tokens, "generated_tokens": len(tokens),
                "finish_reason": "stop" if stopped else "length", "truncated": not stopped,
                "text": sanitize_inline_breaks(tok.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False)),
                "depths": measured.pop("decode_depths"), **measured})
        if index % 8 == 0:
            print(f"Timed {index}/{len(encoded)} questions across all five budgets", flush=True)
    check_timing_gpu()
    install_latex_parser()
    def timeout(_sig, _frame):
        raise TimeoutError
    signal.signal(signal.SIGALRM, timeout)
    keys = {r["id"]: {"panel": "pilot", **r} for r in read_jsonl(prompt_file.with_name("pilot-key.jsonl"))}
    prm = {row["id"]: row for row in panel}
    scorer = evaluation.load_module("timing_score", evaluation.BASE/"score.py")
    for rows in records.values():
        for row in rows:
            ident = row["id"]
            row.update(scorer.answer_outcome(row, keys[ident], prm[ident], {}))
    paired = {}
    for name in modes:
        if name == "32.0":
            continue
        joint = [(a,b) for a,b in zip(records[name], records["32.0"], strict=True)
                 if a["status"] == b["status"] == "correct"]
        if joint:
            total_a = sum(a["total_ms"] for a,_ in joint)
            total_b = sum(b["total_ms"] for _,b in joint)
            paired[name] = {"both_correct": len(joint), "mean_ms": total_a/len(joint),
                            "full_mean_ms": total_b/len(joint), "speedup": total_b/total_a}
    evaluation.seal(OUT/"timings.json", {
        "recipe_sha256": evaluation.digest(p), "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"],
        "arms": {k: {**summarize_timing(v), "verdicts": dict(Counter(r["status"] for r in v))}
                 for k,v in records.items()},
        "both_correct_vs_full": paired, "per_problem_trials": records,
    })


def launch():
    # Leave the 4B group intact while it is writing its public panel.
    while not (ROOT/"eval-4b/complete.json").is_file():
        if subprocess_status("skipllm-v2-public-4b") and not (ROOT/"eval-4b/complete.json").is_file():
            raise RuntimeError("The public 4B controller exited before completion")
        time.sleep(30)
    OUT.mkdir(exist_ok=True)
    p = OUT/"recipe.json"
    evaluation.seal(p, recipe())
    if (OUT/"timings.json").is_file():
        if evaluation.read(OUT/"timings.json")["recipe_sha256"] != evaluation.digest(p):
            raise ValueError("Previously measured trials belong to another recipe")
        return
    snapshot = RUN9/"code"
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": "1",
           "PYTHONPATH": f"{snapshot}:{evaluation.FLA}:{evaluation.REPO}"}
    run_on_idle_4090([sys.executable, "-u", __file__, "worker"], list(range(8)), env,
                     queue_seconds=28800, run_seconds=7200)


def subprocess_status(name):
    import subprocess

    return subprocess.run(["tmux", "has-session", "-t", f"={name}"], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode


if __name__ == "__main__":
    try:
        worker() if sys.argv[1:] == ["worker"] else launch()
    except TimingGPUOccupied as exc:
        print(exc, file=sys.stderr, flush=True)
        raise SystemExit(TIMING_GPU_BUSY)

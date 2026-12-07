"""Decode the two internal v4 panels and measure four-depth routing against binary routing."""

import argparse
from collections import Counter, defaultdict
import fcntl
import importlib
import json
import os
from pathlib import Path
import random
import signal
import statistics
import subprocess
import sys
import time


RUN = Path(__file__).resolve().parents[1]
ROOT = RUN.parents[1]
CODE = RUN / "code"
BASE = RUN.parent / "qwen35-4b-v4-scalemax-20261205"
REGISTRY = BASE / "panels-v4-final"
OUTPUT = RUN / "evaluation-internal"
LOCAL_MODEL = Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B")
HIP_MODEL = ROOT / "models/Qwen3.5-4B"
LOCAL_FLA = ROOT / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
HIP_FLA = ROOT / "qwen35-reader-pilot/deps/fla-0.6.0"
PANELS = {"pilot": 400, "subval-gsm8k": 134}
TIMED_ARMS = ("four-main", "same-weight-binary", "v4-terminal-binary")
FIXED24_TIMED_ARMS = ("four-main", "forced-24", "v4-terminal-binary")
ARMS = (*TIMED_ARMS, "forced-20", "forced-24", "forced-28", "forced-32")
CAP = 384
SEED = 719
sys.path[:0] = [str(CODE), str(BASE), str(ROOT)]

from native_reader_gpu_availability import (
    TIMING_GPU_BUSY, TIMING_GPU_ENV, TimingGPUOccupied, check_timing_gpu, run_on_idle_4090,
)
from qwen_math_cot_rollout import STOP_TOKEN_IDS
from qwen_sft_resume import write_manifest
from teacher_rollouts import digest, numeric_stats, write_jsonl


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source]


def questions():
    items = []
    for panel, count in PANELS.items():
        directory = REGISTRY / panel
        filename = directory / "pilot-prompts.jsonl"
        if digest(filename) != read(directory / "plan.json")["sha256"][filename.name]:
            raise ValueError(f"Prompt digest mismatch: {filename}")
        prompts = rows(filename)
        if len(prompts) != count or len({row["id"] for row in prompts}) != count:
            raise ValueError(f"Unexpected question coverage: {panel}")
        items.extend({**row, "panel": panel} for row in prompts)
    return items


def checkpoint_paths(*, rocm):
    if rocm:
        return RUN / "dyn20_24_28_32/final.pt", BASE / "dyn-kl020/final.pt"
    return RUN / "checkpoints/dyn20_24_28_32.pt", BASE / "checkpoints/dyn-kl020.pt"


def recipe(*, rocm, verify=False):
    lock = read(RUN / "locked-tau-star.json")
    terminal = read(RUN / "training-complete.json")
    diagnostic = read(RUN / "diagnostics/step-2706/summary.json")
    baseline = read(BASE / "locked-tau-star-v4-dual-track.json")
    sha = terminal["checkpoint_sha256"]
    if (lock["checkpoint_sha256"] != sha or diagnostic["checkpoint_sha256"] != sha
            or diagnostic["calibration_sha256"] != lock["calibration_sha256"]
            or baseline["winning_arm"] != "dyn-kl020"
            or diagnostic["arms"]["four-main"]["thresholds"] != lock["thresholds"]
            or diagnostic["arms"]["v4-terminal-binary"]["thresholds"] != [baseline["locked_tau_star"]]):
        raise ValueError("The routing locks and terminal checkpoints disagree")
    digests = (sha, baseline["candidate_checkpoints_sha256"]["dyn-kl020"])
    if verify:
        for path, expected in zip(checkpoint_paths(rocm=rocm), digests, strict=True):
            if digest(path) != expected:
                raise ValueError(f"Checkpoint digest mismatch: {path}")
    return {
        "checkpoint_sha256": dict(zip(("four-depth", "v4-binary"), digests, strict=True)),
        "panel_sha256": {name: read(REGISTRY / name / "plan.json")["sha256"] for name in PANELS},
        "calibration_sha256": lock["calibration_sha256"],
        "four_thresholds": lock["thresholds"],
        "same_weight_binary_threshold": diagnostic["arms"]["same-weight-binary"]["thresholds"][0],
        "v4_binary_threshold": baseline["locked_tau_star"],
        "max_new_tokens": CAP,
        "dtype": "bfloat16",
    }


def set_recipe(path, config):
    if path.is_file():
        if read(path) != config:
            raise ValueError(f"Saved evaluation recipe differs: {path}")
    else:
        write_manifest(path, config)


def load_models(*, rocm):
    import torch
    from transformers import AutoTokenizer

    from native_reader_qwen35_pilot import configure_delta_kernel, load_text_teacher
    from qwen_native_multiskip import NativeMultiSkipLM
    from qwen_native_skip import NativeSkipLM

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Evaluation workers require one reserved GPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    model_path = HIP_MODEL if rocm else LOCAL_MODEL
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    models = []
    for name, path in zip(("multi", "binary"), checkpoint_paths(rocm=rocm), strict=True):
        backbone = load_text_teacher(model_path)
        kernel = configure_delta_kernel(backbone, "native")
        if kernel != "fla.ops.gated_delta_rule.chunk":
            raise RuntimeError(f"Expected native FLA GDN: {kernel}")
        model = NativeMultiSkipLM(backbone) if name == "multi" else NativeSkipLM(backbone, mode="dyn20_32")
        state = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        del state, backbone
        models.append(model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16))
    return device, tokenizer, *models


def render(tokenizer, row):
    ids = tokenizer.apply_chat_template(
        row["messages"], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False,
    )
    if not ids or len(ids) + CAP > 1024:
        raise ValueError(f"Prompt outside the evaluation context: {row['id']}")
    return ids


def decode(runtime, row, ids, arm, offsets, *, cap=CAP, timed=False, record_output=False):
    import torch

    device, tokenizer, multi, binary = runtime
    model = binary if arm == "v4-terminal-binary" else multi
    if arm == "four-main":
        route = {"thresholds": offsets["four_thresholds"]}
    elif arm == "same-weight-binary":
        route = {"thresholds": (offsets["same_weight_binary_threshold"], -float("inf"), -float("inf"))}
    elif arm == "v4-terminal-binary":
        route = {"threshold": offsets["v4_binary_threshold"]}
    else:
        route = {"force_depth": int(arm.removeprefix("forced-"))}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        prompt = torch.tensor([ids], dtype=torch.long, device=device)
        cache = model.make_cache()
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        token = model.prefill_and_first_token(prompt, cache)[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize(device)
        prefill = time.perf_counter()
        emitted = [int(token.item())]
        depths = []
        for offset in range(cap - 1):
            if emitted[-1] in STOP_TOKEN_IDS:
                break
            logits, depth, _ = model.decode_step(token, cache, len(ids) + offset, **route)
            token = logits[:, -1].argmax(-1, keepdim=True)
            emitted.append(int(token.item()))
            depths.append((32 if depth else 20) if model is binary else depth)
        torch.cuda.synchronize(device)
        end = time.perf_counter()
    stopped = emitted[-1] in STOP_TOKEN_IDS
    result = {
        "panel": row["panel"], "id": row["id"], "arm": arm,
        "completion_tokens": len(emitted), "finish_reason": "stop" if stopped else "length",
        "decode_depths": depths,
    }
    if timed:
        result.update(prefill_ms=(prefill - start) * 1000, decode_ms=(end - prefill) * 1000,
                      total_ms=(end - start) * 1000, prompt_tokens=len(ids))
    if not timed or record_output:
        result.update(token_ids=emitted, text=tokenizer.decode(
            emitted[:-1] if stopped else emitted, skip_special_tokens=False,
        ))
    return result


def worker_env(fla):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", TIMING_GPU_ENV)}
    return {**env, "PYTHONPATH": os.pathsep.join(map(str, (CODE, fla, ROOT))),
            "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}


def generation_shard(index, count):
    directory = OUTPUT / "diamondhill"
    offsets = read(directory / "recipe.json")
    panel = questions()
    random.Random(SEED).shuffle(panel)
    work = [(row, arm) for row in panel[index::count] for arm in ARMS]
    raw = directory / f"shard-{index:02}.jsonl"
    done = directory / f"shard-{index:02}.done.json"
    previous = []
    if raw.is_file():
        data = raw.read_bytes()
        boundary = data.rfind(b"\n") + 1
        if boundary < len(data):
            with raw.open("r+b") as stream:
                stream.truncate(boundary)
        previous = rows(raw)
        expected = [(row["id"], row["panel"], arm) for row, arm in work[:len(previous)]]
        if [(r["id"], r["panel"], r["arm"]) for r in previous] != expected:
            raise ValueError(f"Unexpected partial coverage: {raw}")
    if len(previous) < len(work):
        runtime = load_models(rocm=True)
        with raw.open("a", encoding="utf-8", buffering=1) as stream:
            for row, arm in work[len(previous):]:
                record = decode(runtime, row, render(runtime[1], row), arm, offsets)
                stream.write(json.dumps(record, ensure_ascii=True) + "\n")
    write_manifest(done, {"rows": len(work), "sha256": digest(raw)})


def launch_generation(devices):
    directory = OUTPUT / "diamondhill"
    directory.mkdir(parents=True, exist_ok=True)
    driver = importlib.import_module("run-diamondhill")
    with (directory / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        set_recipe(directory / "recipe.json", {
            **recipe(rocm=True, verify=True), "panels": PANELS, "arms": list(ARMS),
            "hip_devices": list(devices), "shards": len(devices), "seed": SEED,
        })
        print(f"Queued {sum(PANELS.values())} questions × {len(ARMS)} arms on HIP {devices}", flush=True)
        with driver.lease_group(devices):
            processes = []
            try:
                for index, device in enumerate(devices):
                    argv = [sys.executable, "-u", __file__, "shard", str(index), str(len(devices))]
                    with (directory / f"shard-{index:02}.log").open("a") as log:
                        processes.append(subprocess.Popen(
                            argv, env={**worker_env(HIP_FLA), "ROCR_VISIBLE_DEVICES": str(device)},
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                        ))
                codes = [process.wait() for process in processes]
                if any(codes):
                    raise RuntimeError(f"DiamondHill shard exits: {codes}")
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    process.wait()
        write_manifest(directory / "generation-complete.json",
                       {"questions": sum(PANELS.values()), "arms": list(ARMS), "shards": len(devices)})


def timing_worker(*, fixed24=False):
    from qwen_math_cot_eval import select_stratified_timing_prompts

    directory = OUTPUT / ("timing-forced24" if fixed24 else "timing")
    arms = FIXED24_TIMED_ARMS if fixed24 else TIMED_ARMS
    offsets = read(directory / "recipe.json")
    if fixed24:
        source_panel = OUTPUT / "timing" / "panel.json"
        panel = read(source_panel)
        ids = panel["ids"]
        if digest(source_panel) != offsets["source_panel_sha256"] or len(ids) != 160 or len(set(ids)) != 160:
            raise ValueError("Original timing panel does not match the forced-24 timing recipe")
        by_id = {row["id"]: row for row in questions()}
        selected = [by_id[ident] for ident in ids]
    else:
        selected = select_stratified_timing_prompts(questions(), 160, seed=SEED)
        panel = {"seed": SEED, "ids": [row["id"] for row in selected]}
    set_recipe(directory / "panel.json", panel)
    check_timing_gpu()
    runtime = load_models(rocm=False)
    _, tokenizer, _, _ = runtime
    for row in selected[:2]:
        for arm in arms:
            decode(runtime, row, render(tokenizer, row), arm, offsets, cap=32, timed=True)
    rng = random.Random(SEED)
    raw = directory / "in-progress.jsonl"
    records = []
    with raw.open("w", encoding="utf-8", buffering=1) as stream:
        for index, row in enumerate(selected, 1):
            ids = render(tokenizer, row)
            order = list(arms)
            rng.shuffle(order)
            paired = []
            for arm in order:
                check_timing_gpu()
                paired.append(decode(runtime, row, ids, arm, offsets, timed=True, record_output=fixed24))
            check_timing_gpu()
            records.extend(paired)
            for record in paired:
                stream.write(json.dumps(record, ensure_ascii=True) + "\n")
            if index == 1 or index % 10 == 0:
                print(f"Completed {index}/{len(selected)} timing prompts", flush=True)
    by_arm = {}
    for arm in arms:
        selected_rows = [r for r in records if r["arm"] == arm]
        latencies = [r["total_ms"] for r in selected_rows]
        depths = [d for r in selected_rows for d in r["decode_depths"]]
        by_arm[arm] = {
            "n": len(latencies), "ms_per_problem_mean": statistics.mean(latencies),
            "ms_per_problem_median": statistics.median(latencies),
            "ms_per_problem_p90": numeric_stats(latencies)["p90"],
            "ms_per_decode_token": sum(r["decode_ms"] for r in selected_rows) / len(depths),
            "completion_tokens_mean": statistics.mean(r["completion_tokens"] for r in selected_rows),
            "truncated": sum(r["finish_reason"] == "length" for r in selected_rows),
            "decode_mean_layers": statistics.mean(depths), "depth_counts": dict(Counter(depths)),
        }
    raw.replace(directory / "raw.jsonl")
    write_manifest(directory / "timing-4090-batch1.json", {
        "gpu_uuid": os.environ[TIMING_GPU_ENV], "num_prompts": len(selected), "max_new_tokens": CAP,
        "arms": by_arm,
    })


def launch_timing(*, fixed24=False):
    directory = OUTPUT / ("timing-forced24" if fixed24 else "timing")
    arms = FIXED24_TIMED_ARMS if fixed24 else TIMED_ARMS
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = {**recipe(rocm=False, verify=True), "arms": list(arms), "seed": SEED, "num_prompts": 160}
        if fixed24:
            config["source_panel_sha256"] = digest(OUTPUT / "timing" / "panel.json")
        set_recipe(directory / "recipe.json", config)
        if (directory / "timing-4090-batch1.json").exists():
            return
        command = "timing-fixed24-worker" if fixed24 else "timing-worker"
        run_on_idle_4090([sys.executable, "-u", __file__, command], (4, 5, 6, 7, 2),
                         worker_env(LOCAL_FLA), queue_seconds=3600, run_seconds=10800)


def role_depths(tokenizer, records):
    from qwen_math_cot_eval import classify_generated_tokens
    from qwen_native_skip_eval import first_rhs_and_final_copy_spans

    counts = defaultdict(Counter)
    for record in records:
        ids = record["token_ids"]
        pieces = [tokenizer.decode([token], skip_special_tokens=False) for token in ids]
        roles = classify_generated_tokens(tokenizer, ids, pieces=pieces)
        spans = first_rhs_and_final_copy_spans("".join(pieces))
        start = len(pieces[0])
        for token, role, depth in zip(pieces[1:], roles[1:], record["decode_depths"], strict=True):
            end = start + len(token)
            counts[role][depth] += 1
            for label, intervals in zip(("first_rhs_number", "copied_final_number"), spans, strict=True):
                if any(any(c.isdigit() for c in token[max(0, left - start):right - start])
                       for left, right in intervals if left < end and right > start):
                    counts[label][depth] += 1
            start = end
    return {role: {depth: hist[depth] for depth in (20, 24, 28, 32)}
            for role, hist in sorted(counts.items())}


def score_generation():
    from transformers import AutoTokenizer

    from qwen_math_cot_eval import paired_accuracy_comparison
    from qwen_math_cot_v2 import CONTROLS, FINAL, install_latex_parser, sanitize_inline_breaks
    from v4_evaluation import matches

    directory = OUTPUT / "diamondhill"
    finished = read(directory / "generation-complete.json")
    source = read(directory / "recipe.json")
    expected_recipe = recipe(rocm=False)
    if any(source.get(key) != value for key, value in expected_recipe.items()):
        raise ValueError("The copied evaluation used a different recipe")
    if finished["questions"] != sum(PANELS.values()) or finished["arms"] != list(ARMS):
        raise ValueError("Incomplete generation receipt")
    completions = defaultdict(list)
    for index in range(finished["shards"]):
        raw = directory / f"shard-{index:02}.jsonl"
        done = read(raw.with_suffix(".done.json"))
        decoded = rows(raw)
        if digest(raw) != done["sha256"] or len(decoded) != done["rows"]:
            raise ValueError(f"Invalid shard receipt: {raw}")
        for record in decoded:
            completions[record["panel"], record["arm"]].append(record)
    if completions.keys() != {(panel, arm) for panel in PANELS for arm in ARMS}:
        raise ValueError("Invalid generation panel or arm")
    prompts = {row["id"]: row for row in questions()}
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL, local_files_only=True)
    install_latex_parser()
    report = {}
    pooled = defaultdict(dict)

    def grader_timeout(_signum, _frame):
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, grader_timeout)
    try:
        for panel, n in PANELS.items():
            directory = REGISTRY / panel
            key_path = directory / "pilot-key.jsonl"
            if digest(key_path) != source["panel_sha256"][panel][key_path.name]:
                raise ValueError(f"Answer digest mismatch: {key_path}")
            keys = {row["id"]: row for row in rows(key_path)}
            if keys.keys() != {i for i, row in prompts.items() if row["panel"] == panel}:
                raise ValueError(f"Invalid answer coverage: {panel}")
            arms, audits = {}, []
            for arm in ARMS:
                records = completions[panel, arm]
                if len(records) != n or {r["id"] for r in records} != keys.keys():
                    raise ValueError(f"Invalid question coverage: {panel}/{arm}")
                statuses, depths = Counter(), Counter()
                for r in records:
                    ident = r["id"]
                    if (not 0 < len(r["token_ids"]) == r["completion_tokens"] <= CAP
                            or len(r["decode_depths"]) != r["completion_tokens"] - 1):
                        raise ValueError(f"Invalid decode lengths: {panel}/{arm}/{ident}")
                    completion = sanitize_inline_breaks(r["text"])
                    body, _, last = completion.strip().rpartition("\n")
                    final = FINAL.fullmatch(last.strip())
                    if r["finish_reason"] == "length":
                        status = "truncated"
                    elif r["finish_reason"] != "stop" or not body.strip() or not final or "####" in body:
                        status = "invalid_final_line"
                    elif CONTROLS.search(completion):
                        status = "chat_control_in_completion"
                    else:
                        signal.alarm(2)
                        try:
                            verdict = matches(final[1], keys[ident], prompts[ident]["messages"][0]["content"])
                            status = {True: "correct", False: "wrong_answer", None: "review_final_answer"}[verdict]
                        except TimeoutError:
                            status = "grader_timeout"
                        finally:
                            signal.alarm(0)
                    statuses[status] += 1
                    depths.update(r["decode_depths"])
                    pooled[arm][ident] = status == "correct"
                    audits.append({"arm": arm, "id": ident, "status": status,
                                   "final_answer": final[1] if final else None})
                arms[arm] = {
                    "correct": statuses["correct"], "accuracy": statuses["correct"] / n, "statuses": dict(statuses),
                    "completion_tokens_mean": statistics.mean(r["completion_tokens"] for r in records),
                    "decode_mean_layers": sum(d * c for d, c in depths.items()) / depths.total(),
                    "decode_depth_counts": dict(depths),
                    "role_depth_counts": role_depths(tokenizer, records) if arm in TIMED_ARMS else None,
                }
            write_jsonl(OUTPUT / f"{panel}-audit.jsonl", audits)
            report[panel] = {"questions": n, "arms": arms, "paired_four_main": {
                arm: paired_accuracy_comparison(pooled["four-main"], pooled[arm], list(keys), full_precision=True)
                for arm in ARMS if arm != "four-main"
            }}
    finally:
        signal.signal(signal.SIGALRM, previous)
    write_manifest(OUTPUT / "generation-summary.json", {
        "scope": "internal diagnostic", "max_new_tokens": CAP, "panels": report,
        "pooled_paired_four_main": {
            arm: paired_accuracy_comparison(pooled["four-main"], pooled[arm], list(prompts), full_precision=True)
            for arm in ARMS if arm != "four-main"
        },
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "generate", "shard", "timing", "timing-worker", "timing-fixed24", "timing-fixed24-worker", "score",
    ))
    parser.add_argument("values", type=int, nargs="*")
    args = parser.parse_args()
    if args.command == "generate":
        launch_generation(tuple(args.values) or tuple(range(8)))
    elif args.command == "shard":
        generation_shard(*args.values)
    elif args.command in ("timing", "timing-fixed24"):
        launch_timing(fixed24=args.command == "timing-fixed24")
    elif args.command == "score":
        score_generation()
    else:
        try:
            timing_worker(fixed24=args.command == "timing-fixed24-worker")
        except TimingGPUOccupied as error:
            print(error, file=sys.stderr, flush=True)
            raise SystemExit(TIMING_GPU_BUSY)

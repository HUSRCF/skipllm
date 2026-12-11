"""Evaluate the locked Qwen3.5-9B four-gear arm on the original 9B panels."""

import argparse
from collections import Counter, defaultdict
import fcntl
from functools import partial
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from native_reader_gpu_availability import TIMING_GPU_BUSY, TIMING_GPU_ENV, TimingGPUOccupied, run_on_idle_4090
from teacher_rollouts import digest, numeric_stats, read_jsonl, write_jsonl


REPO = Path(__file__).resolve().parent
TRAINING = REPO / "results/qwen35-9b-multiskip-20261210"
STAGE2 = REPO / "results/qwen35-9b-stage2-eval-20261209"
ARCH = "dyn20_24_28_32"
DEPTHS = (20, 24, 28, 32)
ARMS = ("four-gear-online", "four-gear-full")


def read(path):
    return json.loads(path.read_text())


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seal(path, data):
    from native_reader_qwen35_pilot import write_json

    if path.exists():
        if read(path) != data:
            raise ValueError(f"Evaluation recipe changed: {path}")
        return
    write_json(path, data)


def threshold_tuple(values):
    if not isinstance(values, (tuple, list)) or len(values) != 3 or not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in values
    ):
        raise ValueError("Expected three finite thresholds for the 20/24/28/32-layer router")
    return tuple(map(float, values))


def locked_weights(training, out, previous):
    finished = read(training / "complete.json")
    train_plan = read(training / "plan.json")
    checkpoint_dir = training / "four-gear"
    checkpoint = checkpoint_dir / "final.pt"
    done = read(checkpoint_dir / "done.json")
    design = read(checkpoint_dir / "design.json")
    step = previous["sft_steps"]
    data_sha = previous["sft_data_manifest_sha256"]
    if (finished["sft"] != done or done["total_steps"] != step or train_plan["sft"]["steps"] != step
            or design["mode"] != ARCH or design["data_manifest_sha256"] != data_sha
            or train_plan["sft"]["data_sha256"] != data_sha or design["seam_only"]
            or not design["independent_lm_head"] or design["context"] != 4096
            or design["route_exceedances"] != train_plan["route_exceedances"]):
        raise ValueError("Expected the completed 9B four-gear SFT checkpoint and matched data flow")

    metrics_path = checkpoint_dir / f"subval-step-{step}.json"
    metrics = read(metrics_path)
    if metrics != done["final_subval"] or metrics["subval_thresholds"] != finished["thresholds"]:
        raise ValueError("The threshold receipt differs from the final sub-val metrics")
    routing = previous["routing"]
    if digest(REPO / routing["calibration"]) != routing["subval_sha256"]:
        raise ValueError("The held-out calibration data changed")

    executor = training / "code/qwen_native_multiskip.py"
    inventory = {name: checksum for checksum, name in
                 (line.split(maxsplit=1) for line in (executor.parent / "SHA256SUMS").read_text().splitlines())}
    executor_sha = digest(executor)
    if (executor_sha != inventory[executor.name]
            or digest(REPO / "qwen_native_skip.py") != inventory["qwen_native_skip.py"]):
        raise ValueError("Four-gear execution code differs from the training snapshot")
    lock = {
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": finished["checkpoint_sha256"],
        "checkpoint_step": step, "thresholds": list(threshold_tuple(finished["thresholds"])),
        "subval_sha256": routing["subval_sha256"], "subval_report_sha256": digest(metrics_path),
        "target_exceedances": train_plan["route_exceedances"],
        "subval_exceedances": metrics["subval_exceedances"],
        "subval_mean_decode_layers": metrics["subval_decode_mean_layers"],
        "executor": str(executor.resolve()), "executor_sha256": executor_sha,
    }
    lock_path = out / "locked-tau-star-9b-four-gear.json"
    if not lock_path.exists() and digest(checkpoint) != lock["checkpoint_sha256"]:
        raise ValueError("Four-gear checkpoint failed SHA256 verification")
    seal(lock_path, lock)
    return lock


def prepare_arm(driver, out, arm, lock):
    from qwen_native_skip_eval import checkpoint_revision

    engine = driver.baseline_module("evaluate")
    run = out / "arms" / arm
    run.mkdir(parents=True, exist_ok=True)
    plan = read(driver.BASELINE / "evaluation-plan.json")
    plan["arms"] = {arm: {
        "mode": arm, "checkpoint": lock["checkpoint"], "checkpoint_sha256": lock["checkpoint_sha256"],
        "checkpoint_step": lock["checkpoint_step"],
        "checkpoint_revision": checkpoint_revision(Path(lock["checkpoint"])),
        "thresholds": lock["thresholds"] if arm == ARMS[0] else None,
    }}
    plan["four_gear_executor"] = {"path": lock["executor"], "sha256": lock["executor_sha256"]}
    plan["four_gear_evaluator_sha256"] = digest(Path(__file__))
    plan["routing_lock_sha256"] = digest(out / "locked-tau-star-9b-four-gear.json")
    seal(run / "evaluation-plan.json", plan)
    for name in ("panels", "math-views.json"):
        driver.link_input(run / name, driver.BASELINE / name)
    seal(run / "evalplus-reference-check.json", read(driver.BASELINE / "evalplus-reference-check.json"))
    engine.RUN = run
    engine.preflight(plan)
    if read(run / "preflight.json")["stock"] != read(driver.BASELINE / "preflight.json")["stock"]:
        raise ValueError("Four-gear evaluation must use the sealed stock model")
    return engine, plan


def load_four_gear(model_path, weights, executor, device):
    import torch
    from native_reader_qwen35_pilot import configure_delta_kernel
    from qwen_native_skip import load_native_skip_parts

    path = Path(executor["path"])
    if digest(path) != executor["sha256"]:
        raise ValueError("The four-gear executor changed after sealing")
    implementation = load_module("native_multiskip_snapshot", path)
    ckpt = torch.load(weights["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    if (ckpt["design"]["mode"] != ARCH or "lm_head.weight" not in ckpt["model"]
            or ckpt["step"] != weights["checkpoint_step"]):
        raise ValueError("Expected the sealed four-gear checkpoint with the independent 9B output head")
    text, head = load_native_skip_parts(model_path, text_only=True)
    if text.config.hidden_size != 4096 or head is None:
        raise ValueError("Expected the Qwen3.5-9B text backbone")
    kernel = configure_delta_kernel(text, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected the FLA chunk kernel, got {kernel}")
    model = implementation.NativeMultiSkipLM(text, lm_head=head, route_writer_grad=False)
    model.load_state_dict(ckpt["model"], strict=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)


def prompt_ids(tokenizer, row):
    return tokenizer.apply_chat_template(row["messages"], tokenize=True, return_dict=False,
                                         add_generation_prompt=True, enable_thinking=False)


def greedy_four_gear(model, ids, cap, device, *, thresholds=None, force_depth=None):
    import torch
    from qwen_math_cot_eval import STOP_SET

    if not ids or cap < 1 or (force_depth is not None and force_depth not in DEPTHS):
        raise ValueError("Expected a nonempty prompt, positive cap, and a supported depth")
    taus = threshold_tuple(thresholds) if thresholds is not None else None
    if taus is not None and force_depth is not None:
        raise ValueError("Fixed-depth decoding cannot also take thresholds")

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        cache = model.make_cache()
        prompt = torch.tensor([ids], dtype=torch.long, device=device)
        synchronize()
        start = time.perf_counter()
        token = model.prefill_and_first_token(prompt, cache)[:, -1].argmax(-1, keepdim=True)
        synchronize()
        first = time.perf_counter()
        emitted = [int(token.item())]
        depths = []
        for offset in range(cap - 1):
            if emitted[-1] in STOP_SET:
                break
            logits, depth, _ = model.decode_step(token, cache, len(ids) + offset,
                                                 thresholds=taus, force_depth=force_depth)
            token = logits[:, -1].argmax(-1, keepdim=True)
            emitted.append(int(token.item()))
            depths.append(depth)
        synchronize()
        end = time.perf_counter()
    return {"token_ids": emitted, "decode_depths": depths, "prefill_ms": (first - start) * 1000,
            "decode_ms": (end - first) * 1000, "total_ms": (end - start) * 1000}


def decode_shard(run, arm, group, index):
    import torch
    from transformers import AutoTokenizer
    from qwen_math_cot_eval import STOP_SET
    from qwen_math_cot_v2 import sanitize_inline_breaks
    from qwen_native_skip_eval import checkpoint_revision

    plan_path = run / "evaluation-plan.json"
    plan = read(plan_path)
    spec, weights = plan["groups"][group], plan["arms"][arm]
    taus = threshold_tuple(weights["thresholds"]) if arm == ARMS[0] else None
    source = run / "panels" / group / "test-prompts.jsonl"
    registry = source.parent / "plan.json"
    if digest(registry) != spec["registry_sha256"] or digest(source) != read(registry)["sha256"][source.name]:
        raise ValueError(f"Changed prompts for {group}")
    if not 0 <= index < spec["shards"] or digest(Path(__file__)) != plan["four_gear_evaluator_sha256"]:
        raise ValueError("Invalid shard index or evaluator revision")
    prompts = read_jsonl(source)[index::spec["shards"]]
    folder = run / "decode" / group / arm / f"shard-{index}-of-{spec['shards']}"
    folder.mkdir(parents=True, exist_ok=True)
    raw, partial_file = folder / "raw.jsonl", folder / "in-progress.jsonl"
    recipe = folder / "decode-recipe.json"
    revision = checkpoint_revision(Path(weights["checkpoint"]))
    if revision != weights["checkpoint_revision"]:
        raise ValueError("The four-gear checkpoint changed after preflight")
    identity = {"plan_sha256": digest(plan_path), "group": group, "arm": arm, "shard": index, **revision}

    with (folder / "write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not recipe.exists() and (raw.exists() or partial_file.exists()):
            raise ValueError(f"Existing rows have no decode recipe: {folder}")
        seal(recipe, identity)
        rows = []
        if raw.exists():
            rows = read_jsonl(raw)
            if [r["id"] for r in rows] != [r["id"] for r in prompts]:
                raise ValueError(f"Completed shard has different IDs: {folder}")
            return
        if partial_file.exists():
            data = partial_file.read_bytes()
            end = data.rfind(b"\n") + 1
            rows = [json.loads(line) for line in data[:end].split(b"\n") if line]
            if end < len(data):
                with partial_file.open("r+b") as stream:
                    stream.truncate(end)
        if [r["id"] for r in rows] != [r["id"] for r in prompts[:len(rows)]]:
            raise ValueError(f"Partial shard has different IDs: {folder}")

        if len(rows) < len(prompts):
            device = torch.device("cuda:0")
            torch.cuda.set_device(device)
            tokenizer = AutoTokenizer.from_pretrained(plan["model"], local_files_only=True)
            model = load_four_gear(plan["model"], weights, plan["four_gear_executor"], device)
            with partial_file.open("a", encoding="utf-8", buffering=1) as stream:
                for prompt in prompts[len(rows):]:
                    ids = prompt_ids(tokenizer, prompt)
                    result = greedy_four_gear(model, ids, spec["cap"], device, thresholds=taus)
                    tokens = result["token_ids"]
                    stopped = tokens[-1] in STOP_SET
                    rec = {
                        "id": prompt["id"], "sample": 0, "finish_reason": "stop" if stopped else "length",
                        "text": sanitize_inline_breaks(tokenizer.decode(tokens[:-1] if stopped else tokens,
                                                                        skip_special_tokens=False)),
                        "token_ids": tokens, "completion_tokens": len(tokens),
                        "arch_mode": ARCH, "short_depth": 20, "full_depth": 32,
                        "decode_depths": result["decode_depths"],
                    }
                    stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rows.append(rec)
        write_jsonl(raw, rows)
        partial_file.unlink(missing_ok=True)
        print(f"{arm} {group} shard {index}: {len(rows)} completions", flush=True)


def launch(engine, out, plan, task, uuid):
    group, arm, index = task
    folder = engine.shard_directory(plan, task)
    folder.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", __file__, "shard", "--out", str(out),
           "--arm", arm, "--group", group, "--shard", str(index)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": uuid, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "PYTHONPATH": f"{engine.FLA}:{REPO}:{os.environ.get('PYTHONPATH', '')}"}
    log = (folder / "decode.log").open("a")
    try:
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log
    except BaseException:
        log.close()
        raise


def start_score(out, arm, group):
    cmd = [sys.executable, "-u", __file__, "score", "--out", str(out), "--arm", arm, "--group", group]
    with (out / "arms" / arm / "score.log").open("a") as log:
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)


def prepare_timing(out, plan):
    from qwen_native_skip_eval import checkpoint_revision

    spec = read(STAGE2 / "timing-plan.json")
    arms = dict(plan["arms"])
    for name in (ARMS[1], "dynamic-online", "static24", "native32"):
        root = out if name == ARMS[1] else STAGE2
        reference = read(root / "arms" / name / "evaluation-plan.json")
        if reference["model"] != plan["model"]:
            raise ValueError(f"The timing arm uses a different model family: {name}")
        source = Path(reference["arms"][name]["checkpoint"])
        if digest(source) != reference["arms"][name]["checkpoint_sha256"]:
            raise ValueError(f"Timing checkpoint hash mismatch: {name}")
        arms[name] = reference["arms"][name]
    binary = read(STAGE2 / "locked-tau-star-9b.json")
    if (arms["dynamic-online"]["threshold"] != binary["threshold"]
            or arms["dynamic-online"]["checkpoint_sha256"] != binary["checkpoint_sha256"]):
        raise ValueError("Binary timing control differs from its routing lock")
    for name, weights in arms.items():
        arms[name] = {**weights, "checkpoint_revision": checkpoint_revision(Path(weights["checkpoint"]))}
    timing = {"schedule": spec, "model": plan["model"], "arms": arms, "executor": plan["four_gear_executor"],
              "evaluator_sha256": digest(Path(__file__))}
    seal(out / "timing-recipe.json", timing)


def summarize_timing(rows):
    depths = Counter()
    for row in rows:
        depths.update(row["depths"])
    n_decode = sum(depths.values())
    times = [row["total_ms"] for row in rows]
    total_ms = sum(times)
    completion = numeric_stats([row["generated_tokens"] for row in rows])
    return {"problems": len(rows), "mean_ms_per_problem": total_ms / len(rows),
            "p50_ms_per_problem": statistics.median(times),
            "p90_ms_per_problem": statistics.quantiles(times, n=10, method="inclusive")[-1] if len(times) > 1 else times[0],
            "mean_prefill_ms": sum(r["prefill_ms"] for r in rows) / len(rows),
            "overall_ms_per_token": total_ms / completion["sum"],
            "decode_ms_per_token": sum(r["decode_ms"] for r in rows) / n_decode if n_decode else None,
            "mean_decode_layers": sum(d * n for d, n in depths.items()) / n_decode if n_decode else None,
            "decode_depth_counts": dict(sorted(depths.items())),
            "generated_tokens": completion,
            "truncation_rate": sum(row["truncated"] for row in rows) / len(rows)}


def timing_worker(out):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from qwen_math_cot_eval import STOP_SET, select_stratified_timing_prompts
    from qwen_native_skip_eval import checkpoint_revision, check_timing_gpu, greedy_decode_native, load_native_skip_ckpt
    from native_reader_qwen35_pilot import write_json

    uuid = os.environ.get(TIMING_GPU_ENV)
    if not uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("Timing must use the GPU UUID leased by the timing launcher")
    recipe_path = out / "timing-recipe.json"
    recipe = read(recipe_path)
    spec = recipe["schedule"]
    source = Path(spec["source"])
    if digest(source) != spec["source_sha256"] or digest(Path(__file__)) != recipe["evaluator_sha256"]:
        raise ValueError("The timing source or evaluator changed")
    panel = select_stratified_timing_prompts(read_jsonl(source), spec["num_prompts"], seed=spec["seed"])
    if [row["id"] for row in panel] != spec["question_ids"] or spec["batch_size"] != 1:
        raise ValueError("The timing roster differs from the sealed 4090 panel")
    tokenizer = AutoTokenizer.from_pretrained(recipe["model"], local_files_only=True)
    prompts = [(row["id"], prompt_ids(tokenizer, row)) for row in panel]
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    if "4090" not in torch.cuda.get_device_name(device):
        raise ValueError("The sealed timing panel requires one RTX 4090")
    check_timing_gpu()
    cpu = torch.device("cpu")
    groups = defaultdict(list)
    for arm, weights in recipe["arms"].items():
        if checkpoint_revision(Path(weights["checkpoint"])) != weights["checkpoint_revision"]:
            raise ValueError(f"Checkpoint revision changed while timing was queued: {arm}")
        groups[weights["checkpoint"]].append(arm)
    models = {}
    for checkpoint, arms in groups.items():
        if arms[0] in ARMS:
            models[checkpoint] = load_four_gear(recipe["model"], recipe["arms"][arms[0]], recipe["executor"], cpu)
        else:
            models[checkpoint], _, _ = load_native_skip_ckpt(Path(recipe["model"]), Path(checkpoint), cpu)

    def decode(model, arm, ids, cap):
        weights = recipe["arms"][arm]
        if arm in ARMS:
            return greedy_four_gear(model, ids, cap, device, thresholds=weights["thresholds"])
        result = greedy_decode_native(model, weights["mode"], ids, cap, device, threshold=weights.get("threshold"))
        result["decode_depths"] = [model.full_depth if deep else model.short_depth
                                   for deep in result["decode_routes"]]
        return result

    records = {arm: [] for arm in recipe["arms"]}
    peak = 0.0
    rng = np.random.default_rng(spec["seed"])
    cap, size = spec["max_new_tokens"], spec["timing_block_size"]
    checkpoints = list(groups)
    for start in range(0, len(prompts), size):
        block = prompts[start:start + size]
        for checkpoint in rng.permutation(checkpoints):
            model, arms = models[checkpoint], groups[checkpoint]
            check_timing_gpu()
            torch.cuda.reset_peak_memory_stats(device)
            model.to(device)
            try:
                for arm in arms:
                    for _, ids in prompts[:2]:
                        decode(model, arm, ids, min(32, cap))
                for ident, ids in block:
                    check_timing_gpu()
                    for arm in rng.permutation(arms):
                        trial = decode(model, arm, ids, cap)
                        tokens = trial["token_ids"]
                        records[arm].append({
                            "id": ident, "prefill_ms": trial["prefill_ms"], "decode_ms": trial["decode_ms"],
                            "total_ms": trial["total_ms"], "generated_tokens": len(tokens),
                            "truncated": tokens[-1] not in STOP_SET, "depths": trial["decode_depths"],
                        })
                peak = max(peak, torch.cuda.max_memory_reserved(device) / 2**30)
            finally:
                model.to(cpu)
                torch.cuda.empty_cache()
        print(f"Timed {start + len(block)}/{len(prompts)} problems", flush=True)

    check_timing_gpu()
    write_json(out / "timing-4090-batch1.json", {
        "recipe_sha256": digest(recipe_path), "gpu": torch.cuda.get_device_name(device),
        "batch_size": 1, "num_problems": len(prompts), "max_new_tokens": cap,
        "timing_schedule": "randomized_model_blocks", "timing_block_size": size,
        "max_reserved_gib": peak, "arms": {arm: summarize_timing(rows) for arm, rows in records.items()},
        "per_problem_trials": records,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "decode", "timing", "shard", "score", "timing-worker"))
    parser.add_argument("--training", type=Path, default=TRAINING)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--group")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--devices", nargs="+", type=int, default=list(range(8)))
    a = parser.parse_args()
    training = a.training.resolve()
    out = a.out.resolve() if a.out else training / "evaluation"
    if a.command in ("shard", "score") and (a.arm is None or a.group is None):
        parser.error(f"{a.command} requires --arm and --group")
    if a.command == "shard":
        if a.shard is None:
            parser.error("shard requires --shard")
        decode_shard(out / "arms" / a.arm, a.arm, a.group, a.shard)
        return
    if a.command == "timing-worker":
        timing_worker(out)
        return

    driver = load_module("native_9b_stage2_eval", STAGE2 / "evaluate.py")
    previous = driver.experiment()
    if a.command == "score":
        previous["arms"][a.arm] = {"paired_baseline": "stage1-dynamic-full"}
        driver.score_panel(previous, a.arm, a.group, run=out / "arms" / a.arm)
        return

    out.mkdir(parents=True, exist_ok=True)
    with (out / "prepare.lock").open("a") as preflight:
        fcntl.flock(preflight, fcntl.LOCK_EX)
        lock = locked_weights(training, out, previous)
        arms = ARMS if a.arm is None or a.command == "timing" else (a.arm,)
        prepared = {arm: prepare_arm(driver, out, arm, lock) for arm in arms}
        if a.command == "timing":
            prepare_timing(out, prepared[ARMS[0]][1])
    if a.command == "decode":
        for arm, (engine, plan) in prepared.items():
            with (engine.RUN / "controller.lock").open("a") as controller:
                fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
                engine.launch = partial(launch, engine, out)
                engine.score = partial(start_score, out, arm)
                driver.dispatch(engine, plan, a.devices)
    elif a.command == "timing":
        with (out / "timing.lock").open("a") as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = out / "timing-4090-batch1.json"
            if result.exists():
                if read(result)["recipe_sha256"] != digest(out / "timing-recipe.json"):
                    raise ValueError("Existing timing belongs to a different recipe")
                return
            env = {**os.environ, "OMP_NUM_THREADS": "1", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            run_on_idle_4090([sys.executable, "-u", __file__, "timing-worker", "--out", str(out)], a.devices,
                             env, queue_seconds=14400, run_seconds=10800)


if __name__ == "__main__":
    try:
        main()
    except TimingGPUOccupied as error:
        print(error, flush=True)
        raise SystemExit(TIMING_GPU_BUSY) from error

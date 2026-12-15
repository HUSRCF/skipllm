"""Replicated public math evaluation for the locked 4B/9B four-gear checkpoints."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
RESULTS = OUT.parent
BASE = RESULTS / "qwen35-9b-baseline-eval-20261208"
TRAIN9 = RESULTS / "qwen35-9b-multiskip-20261210"
TRAIN4 = RESULTS / "qwen35-4b-multiskip-v4-20261206"
REG = BASE / "panels/math-primary"
FLA = RESULTS / "qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
NEW_BUDGETS = (22.5, 25.2, 27.0)
CAP = 512
sys.path.append(str(REPO))

from native_reader_gpu_availability import gpu_uuids, reserve_idle
from qwen_9b_multiskip_eval import greedy_four_gear, load_four_gear, load_module, prompt_ids, read, seal
from teacher_rollouts import digest, read_jsonl


def parameters(scale):
    if scale == "4b":
        p = TRAIN4
        lock = read(p / "locked-tau-star.json")
        finished = read(p / "training-complete.json")
        checkpoint = p / "checkpoints/dyn20_24_28_32.pt"
        model = Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-4B")
        stock = read(p / "training-plan.json")["stock_model_files"]
        calibration = p / "calibration/clean-subval-selection.json"
        if digest(calibration) != lock["calibration_sha256"] or lock["calibration_questions"] != 286:
            raise ValueError("The 4B thresholds must use the frozen 286-question calibration roster")
        for name in ("tokenizer.json", "config.json", "chat_template.jinja"):
            if digest(model / name) != stock[name]:
                raise ValueError(f"Changed 4B model input: {name}")
    else:
        p = TRAIN9
        lock = read(p / "evaluation/locked-tau-star-9b-four-gear.json")
        finished = read(p / "complete.json")
        checkpoint = p / "four-gear/final.pt"
        model = Path(read(BASE / "evaluation-plan.json")["model"])
        calibration = OUT / "calibration/math-subval-300.pt"
        d = read(RESULTS / "qwen35-9b-sft-ready-code-final-20261208/diamondhill-sft-data-manifest.json")
        if digest(calibration) != d["sha256"][calibration.name]:
            raise ValueError("The 9B calibration tensor pack changed")
        for name, field in (("tokenizer.json", "tokenizer_sha256"), ("config.json", "model_config_sha256"),
                            ("chat_template.jinja", "chat_template_sha256")):
            if digest(model / name) != read(BASE / "evaluation-plan.json")[field]:
                raise ValueError(f"Changed 9B model input: {name}")
    sha = finished["checkpoint_sha256"]
    if lock["checkpoint_sha256"] != sha or digest(checkpoint) != sha:
        raise ValueError("The terminal checkpoint no longer matches its threshold lock")
    executor = p / "code/qwen_native_multiskip.py"
    inventory = dict((name, checksum) for checksum, name in
                     (line.split(maxsplit=1) for line in (executor.parent / "SHA256SUMS").read_text().splitlines()))
    for name in (executor.name, "qwen_native_skip.py"):
        if digest(executor.parent / name) != inventory[name]:
            raise ValueError(f"Changed model implementation: {name}")
    registry = read(REG / "plan.json")
    if digest(REG / "plan.json") != read(BASE / "evaluation-plan.json")["groups"]["math-primary"]["registry_sha256"]:
        raise ValueError("Public math registry changed")
    for name, sha256 in registry["sha256"].items():
        if digest(REG / name) != sha256:
            raise ValueError(f"Changed panel input: {name}")
    return {
        "scale": scale, "model": str(model), "checkpoint": str(checkpoint), "checkpoint_sha256": sha,
        "checkpoint_step": 1958 if scale == "9b" else 2706,
        "executor": {"path": str(executor), "sha256": inventory[executor.name]},
        "calibration": str(calibration), "calibration_sha256": digest(calibration),
        "baseline_thresholds": lock["thresholds"], "panel_sha256": digest(REG / "plan.json"),
        "evaluator_sha256": digest(Path(__file__)), "cap": CAP, "dtype": "bfloat16",
    }


def model_bundle(spec):
    import torch
    from transformers import AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker requires one leased RTX 4090")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    if spec["scale"] == "9b":
        model = load_four_gear(spec["model"], spec, spec["executor"], device)
    else:
        from native_reader_qwen35_pilot import configure_delta_kernel, load_text_teacher

        backbone = load_text_teacher(Path(spec["model"]))
        if configure_delta_kernel(backbone, "native") != "fla.ops.gated_delta_rule.chunk":
            raise RuntimeError("Expected the native FLA kernel")
        path = Path(spec["executor"]["path"])
        if digest(path) != spec["executor"]["sha256"]:
            raise ValueError("4B executor changed")
        module = load_module("four_gear_4b_snapshot", path)
        model = module.NativeMultiSkipLM(backbone)
        state = torch.load(spec["checkpoint"], mmap=True, map_location="cpu", weights_only=True)
        if state["step"] != spec["checkpoint_step"]:
            raise ValueError("Unexpected 4B step")
        model.load_state_dict(state["model"], strict=True)
        model = model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    return model, AutoTokenizer.from_pretrained(spec["model"], local_files_only=True), device


def calibrate(spec_path):
    import numpy as np
    import torch
    from qwen_native_skip_sft import collate_math_with_prompt_mask

    spec = read(spec_path)
    if digest(Path(spec["calibration"])) != spec["calibration_sha256"]:
        raise ValueError("Calibration data changed")
    model, _, device = model_bundle(spec)
    module = load_module("four_gear_9b_calibration", Path(spec["executor"]["path"]))
    data = torch.load(spec["calibration"], map_location="cpu", weights_only=False)
    if len(data) != 300:
        raise ValueError("Expected the sealed 300-question calibration")
    scores = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for row in data:
            x, labels, prompt = collate_math_with_prompt_mask([row], 4096, device)
            values = model.forward_writer(x)[-1]
            scores.append(values[labels.ne(-100) & ~prompt].float().cpu().numpy())
    table = np.concatenate(scores, axis=0)
    plan = {}
    for depth in NEW_BUDGETS:
        scale = (depth - 20) / (4 * sum(module.QUOTAS))
        quotas = tuple(min(1.0, scale * q) for q in module.QUOTAS)
        thresholds, counts = module.calibrate_thresholds(table, quotas=quotas)
        plan[str(depth)] = {"thresholds": thresholds, "target_exceedances": list(quotas),
                            "realized_mean_layers": 20 + 4 * sum(counts) / len(table)}
    seal(spec_path.parent/"thresholds.json", {"questions": len(data), "decode_tokens": len(table),
                                             "budgets": plan, "spec_sha256": digest(spec_path)})
    print(plan, flush=True)


def shard(spec_path, index, count):
    from qwen_math_cot_eval import STOP_SET
    from qwen_math_cot_v2 import sanitize_inline_breaks

    spec = read(spec_path)
    base = spec_path.parent
    prompts = read_jsonl(REG / "test-prompts.jsonl")[index::count]
    path = base / f"shard-{index:02}.jsonl"
    receipt = path.with_suffix(".done.json")
    if receipt.is_file():
        if read(receipt)["sha256"] != digest(path):
            raise ValueError(f"Changed decoded shard: {path}")
        return
    if path.is_file():
        payload = path.read_bytes()
        end = payload.rfind(b"\n") + 1
        if end != len(payload):
            with path.open("r+b") as stream:
                stream.truncate(end)
        previous = read_jsonl(path)
    else:
        previous = []
    if [r["id"] for r in previous] != [r["id"] for r in prompts[:len(previous)]]:
        raise ValueError(f"Wrong prior coverage: {path}")
    model, tokenizer, device = model_bundle(spec)
    with path.open("a", buffering=1) as stream:
        for row in prompts[len(previous):]:
            ids = prompt_ids(tokenizer, row)
            run = greedy_four_gear(model, ids, CAP, device, thresholds=spec["thresholds"])
            ids = run.pop("token_ids")
            done = ids[-1] in STOP_SET
            stream.write(json.dumps({"id": row["id"], "completion_tokens": len(ids),
                "finish_reason": "stop" if done else "length", "token_ids": ids, **run,
                "text": sanitize_inline_breaks(tokenizer.decode(ids[:-1] if done else ids, skip_special_tokens=False)),
            }, ensure_ascii=True) + "\n")
    seal(receipt, {"spec_sha256": digest(spec_path), "rows": len(prompts), "sha256": digest(path),
                   "gpu_uuid": os.environ["CUDA_VISIBLE_DEVICES"]})


def grade(spec_path, shards):
    from qwen_math_cot_eval import paired_accuracy_comparison
    from qwen_math_cot_v2 import install_latex_parser

    spec = read(spec_path)
    folder = spec_path.parent
    registry = read(REG / "plan.json")
    assert digest(REG / "plan.json") == spec["panel_sha256"]
    for name, sha256 in registry["sha256"].items():
        if digest(REG / name) != sha256:
            raise ValueError(f"Changed scoring input: {name}")
    rows = []
    for index in range(shards):
        path = folder / f"shard-{index:02}.jsonl"
        receipt = read(path.with_suffix(".done.json"))
        if digest(path) != receipt["sha256"] or digest(spec_path) != receipt["spec_sha256"]:
            raise ValueError(f"Changed decoded shard: {path}")
        rows.extend(read_jsonl(path))
    raw = {r["id"]: r for r in rows}
    prompts = {r["id"]: r for r in read_jsonl(REG / "test-prompts.jsonl")}
    keys = {r["id"]: r for r in read_jsonl(REG / "test-key.jsonl")}
    if len(rows) != 4337 or raw.keys() != prompts.keys() or raw.keys() != keys.keys():
        raise ValueError("Public evaluation must cover exactly the 4,337 frozen items")
    install_latex_parser()
    evaluator = load_module("public_answer_scorer", BASE / "score.py")
    if spec["scale"] == "4b":
        official = load_module("four_gear_internal_scorer", TRAIN4 / "diagnostics/evaluate-terminal.py")
        signal.signal(signal.SIGALRM, official.grader_timeout)
        def verdict(row, key, prompt):
            match = (evaluator.olympiadbench_match if key["panel"] == "olympiadbench"
                     else lambda answer, gold, text: evaluator.verify_unified_eval_answer(answer, gold["answer"], text))
            return official.grade_completion(row, prompt, key, match)[0]
    else:
        def timeout(_sig, _frame):
            raise TimeoutError
        signal.signal(signal.SIGALRM, timeout)
        plan = read(BASE / "evaluation-plan.json")
        def verdict(row, key, prompt):
            return evaluator.answer_outcome(row, key, prompt, plan)["status"]
    audits = {i: verdict(raw[i], keys[i], prompts[i]) for i in prompts}
    def metrics(ids):
        statuses = Counter(audits[i] for i in ids)
        depths = Counter(d for i in ids for d in raw[i]["decode_depths"])
        return {"n": len(ids), "correct": statuses["correct"], "accuracy": statuses["correct"]/len(ids),
                "mean_decode_layers": sum(d*n for d,n in depths.items())/max(1, sum(depths.values())),
                "decoded_depth_counts": dict(depths), "statuses": dict(statuses)}
    slices = {"all": metrics(list(prompts))}
    mapping = read(BASE / "math-views.json")["math500"]
    slices["math500_nonoverlap"] = metrics([i for i in mapping.values() if i in keys])
    for panel in ("amc2023","olympiadbench","minerva_math"):
        slices[panel] = metrics([i for i,k in keys.items() if k["panel"] == panel])
    comparisons = {}
    if spec["scale"] == "9b":
        arm = "four-gear-online"
        reference = TRAIN9/"evaluation"/"arms"/arm/"decode/math-primary"/arm/"audit.jsonl"
        baseline = {r["id"]: r["status"] == "correct" for r in read_jsonl(reference)}
        comparisons["minus_locked_9b_four_gear"] = paired_accuracy_comparison(
            {i: s=="correct" for i,s in audits.items()}, baseline, list(prompts), full_precision=True)
    from teacher_rollouts import write_jsonl
    write_jsonl(folder / "audit.jsonl", [{"id": i, "panel": keys[i]["panel"], "status": s} for i,s in audits.items()])
    seal(folder / "summary.json", {"spec_sha256": digest(spec_path), "slices": slices, "comparisons": comparisons})
    print(folder, slices["all"], flush=True)


def launch(scale, devices):
    root = OUT / f"eval-{scale}"
    root.mkdir(parents=True, exist_ok=True)
    with (root / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = parameters(scale)
        snapshot = Path(spec["executor"]["path"]).parent
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": "1",
               "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "PYTHONPATH": f"{snapshot}:{FLA}:{REPO}"}
        plan = root / "inputs.json"
        seal(plan, spec)
        if scale == "9b" and not (root/"thresholds.json").is_file():
            while (lease := reserve_idle(gpu_uuids(devices))) is None:
                time.sleep(5)
            with lease[1]:
                subprocess.run([sys.executable, "-u", __file__, "calibrate", "--plan", str(plan)],
                               env={**env, "CUDA_VISIBLE_DEVICES": lease[0]}, check=True)
        arms = {"locked": spec["baseline_thresholds"]} if scale=="4b" else {
            name: item["thresholds"] for name,item in read(root/"thresholds.json")["budgets"].items()}
        count = 24
        # One lease per active shard. A shared task queue lets 9B take cards as 4B frees them.
        pending = []
        for name, thresholds in arms.items():
            folder = root / name
            folder.mkdir(exist_ok=True)
            item = folder / "plan.json"
            seal(item, {**spec, "thresholds": thresholds, "setting": name, "shards": count})
            pending.extend((item, i) for i in range(count) if not (folder/f"shard-{i:02}.done.json").is_file())
        active, retry = {}, Counter()
        uuids = gpu_uuids(devices)
        try:
            while pending or active:
                for uuid, (job, process, lease, log) in list(active.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    lease.close()
                    log.close()
                    del active[uuid]
                    if code:
                        retry[job] += 1
                        if retry[job] > 1:
                            raise RuntimeError(f"Repeated shard failure: {job} exit {code}")
                        pending.insert(0, job)
                for uuid in uuids:
                    if not pending:
                        break
                    if uuid in active or (reserved := reserve_idle((uuid,))) is None:
                        continue
                    job = pending.pop(0)
                    item, index = job
                    log = (item.parent/f"shard-{index:02}.log").open("a")
                    process = subprocess.Popen([sys.executable, "-u", __file__, "shard", "--plan", str(item),
                        "--index", str(index), "--count", str(count)], stdout=log, stderr=subprocess.STDOUT,
                        env={**env, "CUDA_VISIBLE_DEVICES": uuid})
                    active[uuid] = (job, process, reserved[1], log)
                if pending or active:
                    time.sleep(5)
        finally:
            for _, process, lease, log in active.values():
                if process.poll() is None:
                    process.terminate()
                    process.wait()
                log.close()
                lease.close()
        for name in arms:
            grade(root/name/"plan.json", count)
        seal(root/"complete.json", {"scored_settings": list(arms), "questions": 4337})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("launch", "shard", "calibrate"))
    parser.add_argument("--scale", choices=("4b","9b"))
    parser.add_argument("--devices", nargs="+", type=int)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    if args.command == "launch":
        launch(args.scale, args.devices)
    elif args.command == "shard":
        shard(args.plan, args.index, args.count)
    else:
        calibrate(args.plan)

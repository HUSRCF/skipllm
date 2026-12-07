"""Measure nested-quota and binary routing on the sealed development traces."""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


RUN = Path(__file__).resolve().parents[1]
CODE = RUN / "code"
ROOT = RUN.parents[1]
BASE = RUN.parent / "qwen35-4b-v4-scalemax-20261205"
MODEL = ROOT / "models/Qwen3.5-4B"
DATA = BASE / "tokenized/math-subval-300.pt"
CALIBRATION = RUN / "calibration/clean-subval-selection.json"
MODES = ("four-main", "four-alternate", "same-weight-binary", "v4-terminal-binary")
QUOTAS = {"four-main": (0.48, 0.30, 0.12), "four-alternate": (0.45, 0.30, 0.15)}
sys.path.insert(0, str(CODE))

from qwen_sft_resume import write_manifest
from teacher_rollouts import digest


def read(path):
    return json.loads(path.read_text())


def worker(mode, weights, output, *, final=False):
    import numpy as np
    import torch

    from native_reader_qwen35_pilot import configure_delta_kernel, configure_fla_convolution, load_text_teacher
    from native_reader_qwen35_pilot import stock_forward_fla_backward
    from qwen_math_cot_sft import ce_only_terms
    from qwen_native_multiskip import NativeMultiSkipLM, calibrate_thresholds, threshold_masks
    from qwen_native_skip import NativeSkipLM
    from qwen_native_skip_sft import collate_math_with_prompt_mask

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Quota diagnostic requires exactly one reserved GCD")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    plan = read(CALIBRATION)
    keep = set(plan["keep_ids"])
    if digest(DATA) != plan["source_tokenized_sha256"]:
        raise ValueError("Tokenized calibration input changed")
    rows = torch.load(DATA, map_location="cpu", weights_only=True)
    examples = [row for row in rows if row["id"] in keep]
    if len(examples) != len(keep) or len(keep) != 286:
        raise ValueError("Unexpected clean development set")

    old_binary = mode == "v4-terminal-binary"
    backbone = load_text_teacher(MODEL)
    kernel = configure_delta_kernel(backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise ValueError(f"Unexpected kernel {kernel}")
    model = NativeSkipLM(backbone, mode="dyn20_32") if old_binary else NativeMultiSkipLM(backbone)
    state = torch.load(weights, mmap=True, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"] if old_binary or final else state, strict=True)
    del state, backbone
    model.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    if not old_binary:
        configure_fla_convolution(model, implementation=stock_forward_fla_backward)

    def batches():
        for start in range(0, len(examples), 4):
            group = examples[start:start + 4]
            yield group, collate_math_with_prompt_mask(group, 1024, device)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        if old_binary:
            taus = [2.75]
        elif final and mode == "four-main":
            taus = read(RUN / "locked-tau-star.json")["thresholds"]
        else:
            collect = []
            for _, (x, y, prompt) in batches():
                _, _, _, scores = model.forward_writer(x)
                collect.append(scores[y.ne(-100) & ~prompt].float().cpu().numpy())
            table = np.concatenate(collect)
            if mode == "same-weight-binary":
                taus = [calibrate_thresholds(table, (0.30, 0.0, 0.0))[0][0]]
            else:
                taus = calibrate_thresholds(table, QUOTAS[mode])[0]

        tokens = decode_positions = 0
        loss_sum = 0.0
        block_counts = np.zeros(3, dtype=np.int64)
        per_question = []
        for group, (x, y, prompt) in batches():
            h, rotary, pos, scores = model.forward_writer(x)
            valid, decode = y.ne(-100), y.ne(-100) & ~prompt
            if mode in QUOTAS:
                active = threshold_masks(prompt, decode, scores, taus)
                hidden = model.tail_features(model.nested_middle(h, rotary, pos, active), rotary, pos)
            else:
                score = scores if old_binary else scores[..., 0]
                shared = prompt | (decode & (score.float() > taus[0]))
                active = (shared,) * 3
                if old_binary:
                    hidden = model.forward_interleaved_from_writer(h, rotary, pos, shared)
                else:
                    middle = model.nested_middle(h, rotary, pos, active)
                    hidden = model.tail_features(middle, rotary, pos)
            block_counts += np.array([int((mask & decode).sum()) for mask in active])
            decode_positions += int(decode.sum())
            gold, selected = y[valid], hidden[valid]
            ce = torch.cat([ce_only_terms(h_part, model.embed_weight, labels)
                            for h_part, labels in zip(selected.split(256), gold.split(256), strict=True)])
            counts = valid.sum(1).tolist()
            per_question.extend({"id": row["id"], "tokens": count, "nll": float(values.sum())}
                                for row, count, values in zip(group, counts, ce.split(counts), strict=True))
            tokens += gold.numel()
            loss_sum += float(ce.sum())

    rates = (block_counts / decode_positions).tolist()
    write_manifest(output, {
        "mode": mode, "device": torch.cuda.get_device_name(device), "gdn_kernel": kernel,
        "checkpoint_step": 2706 if old_binary or final else 800, "calibration_questions": len(examples),
        "thresholds": taus, "tokens": tokens, "decode_positions": decode_positions,
        "block_exceedances": rates, "decode_mean_layers": 20 + 4 * sum(rates),
        "depth_fractions": [1 - rates[0], rates[0] - rates[1], rates[1] - rates[2], rates[2]],
        "inter_ce": loss_sum / tokens, "per_question": per_question,
    })


def launch(*, final=False):
    driver = importlib.import_module("run-diamondhill")
    phase = RUN / "dyn20_24_28_32"
    step = 2706 if final else 800
    if final:
        lock = read(RUN / "locked-tau-star.json")
        checkpoint_sha = read(RUN / "training-complete.json")["checkpoint_sha256"]
        if lock["checkpoint_sha256"] != checkpoint_sha or lock["calibration_sha256"] != digest(CALIBRATION):
            raise ValueError("The terminal calibration lock does not match the input snapshot")
        model = phase / "final.pt"
    else:
        recovery = read(phase / "resume/latest.json")
        if recovery["progress"]["step"] != 800:
            raise ValueError("This diagnostic is tied to the published step 800 model")
        model = phase / "resume" / recovery["generation"] / "model.pt"
        checkpoint_sha = recovery["sha256"]["model.pt"]
    legacy = BASE / "dyn-kl020/final.pt"
    original = read(BASE / "training-complete.json")
    output = RUN / "diagnostics" / f"step-{step}"
    output.mkdir(parents=True, exist_ok=True)
    summary = output / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)

    with tempfile.TemporaryDirectory(dir=output, prefix="lease-") as directory:
        checkpoint = Path(directory) / f"step-{step}.pt"
        checkpoint.hardlink_to(model)
        if digest(checkpoint) != checkpoint_sha:
            raise ValueError(f"The published step {step} model failed SHA256")
        if digest(legacy) != original["checkpoints_sha256"]["dyn-kl020"]:
            raise ValueError("The binary v4 weight failed SHA256")
        env = {key: value for key, value in os.environ.items()
               if key not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}
        env.update(PYTHONPATH=os.pathsep.join(map(str, (CODE, driver.FLA, ROOT))),
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
        with driver.lease_group((0, 1, 2, 3)):
            processes = []
            try:
                for index, name in enumerate(MODES):
                    path = legacy if name == "v4-terminal-binary" else checkpoint
                    argv = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", name,
                            "--weights", str(path), "--out", str(output / f"{name}.json")]
                    if final:
                        argv.append("--final")
                    with (output / f"{name}.log").open("w") as log:
                        processes.append(subprocess.Popen(
                            argv, env={**env, "ROCR_VISIBLE_DEVICES": str(index)}, cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT,
                        ))
                statuses = [p.wait() for p in processes]
                if any(statuses):
                    raise RuntimeError(f"Quota diagnostic worker statuses: {dict(zip(MODES, statuses, strict=True))}")
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    process.wait()

    results = {name: read(output / f"{name}.json") for name in MODES}
    if len({(arm["tokens"], arm["decode_positions"]) for arm in results.values()}) != 1:
        raise ValueError("The paired development coverage differed")
    expected = read(phase / f"subval-step-{step}.json")["subval_inter_ce"]
    if abs(results["four-main"]["inter_ce"] - expected) > 1e-5:
        raise ValueError("Main quota CE did not match the stage 2 validation receipt")
    write_manifest(summary, {
        "scope": f"read-only step {step} development diagnostic", "hip_indices": list(range(4)),
        "checkpoint_sha256": checkpoint_sha, "calibration_sha256": digest(CALIBRATION),
        "arms": {name: {k: v for k, v in result.items() if k != "per_question"}
                 for name, result in results.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=MODES)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.weights, args.out, final=args.final)
    else:
        launch(final=args.final)

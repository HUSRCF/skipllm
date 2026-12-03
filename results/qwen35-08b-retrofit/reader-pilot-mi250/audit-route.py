"""Compare frozen pilot checkpoints on rows outside the pilot's 16-row dev panel."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import Qwen3_5ForConditionalGeneration

from native_reader_qwen35_pilot import Batches, Student, average_ranks, configure_delta_kernel, write_json


def wait_for_checkpoint(run, deadline):
    done_path = run / "done.json"
    while not done_path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"The checkpoint was still open in {run}")
        time.sleep(10)
    return json.loads(done_path.read_text())


@torch.inference_mode()
def evaluate(source, run, design, rows, manifest, indices, chunk):
    model = Student(source, design["arm"])
    state = torch.load(run / "resume.pt", map_location="cpu", weights_only=True, mmap=True)
    if state["step"] != manifest["step"] or state["design"] != design:
        raise ValueError(f"The final report and checkpoint differ in {run}")
    model.load_state_dict(state["model"])
    del state
    model.to(device="cuda", dtype=torch.float32).eval()
    result = {"deep": [], "short": [], "score": []}
    dual = design["arm"] == "dynamic"
    for number, index in enumerate(indices, start=1):
        row = torch.as_tensor(rows[index:index + 1].astype(np.int64), device="cuda")
        labels = row[:, 1:].flatten()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            deep, short, score = model(row[:, :-1], dual=dual)
            paths = (("deep", deep), ("short", short)) if dual else (("deep", deep),)
            for name, hidden in paths:
                parts = []
                for offset in range(0, labels.numel(), chunk):
                    span = slice(offset, offset + chunk)
                    logits = F.linear(hidden.flatten(0, 1)[span], model.reader.embed.weight).float()
                    parts.append(logits.logsumexp(-1) - logits.gather(1, labels[span, None]).squeeze(1))
                result[name].append(torch.cat(parts).cpu().numpy())
        if dual:
            result["score"].append(score.flatten().float().cpu().numpy())
        if number % 128 == 0:
            print(f"{design['arm']}: {number}/{len(indices)} rows", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {key: np.stack(value) for key, value in result.items() if value}


def policies(scores_calibration, scores, signed_gain, short_ce, rates):
    options = []
    for target in rates:
        threshold = float(np.quantile(scores_calibration, 1 - target, method="higher"))
        deep = scores > threshold
        count = int(deep.sum())
        actual = count / deep.size
        oracle_gain = np.sort(signed_gain)[-count:].sum() / deep.size if count else 0.0
        options.append(dict(target_deep_rate=target, calibrated_threshold=threshold, deep_rate=actual,
                            mean_layers=15 + 9 * actual,
                            probe_ce=float(short_ce - np.where(deep, signed_gain, 0).mean()),
                            random_ce=float(short_ce - actual * signed_gain.mean()),
                            oracle_ce=float(short_ce - oracle_gain)))
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    deadline = time.monotonic() + 900

    manifest_bytes = (args.data / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    data_sha = hashlib.sha256(manifest_bytes).hexdigest()
    config_sha = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
    dev = Batches(args.data, manifest["row_length"], manifest["splits"]["dev"])
    pilot_panel = np.linspace(0, len(dev.rows) - 1, 16, dtype=np.int64)
    extra = np.setdiff1d(np.arange(len(dev.rows)), pilot_panel)
    rows = np.concatenate([pilot_panel, np.random.default_rng(2318).permutation(extra)])
    calibration = slice(16, 144)
    audit = slice(144, None)

    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).model.language_model.eval().requires_grad_(False)
    kernel = configure_delta_kernel(source, "native")
    arms = {}
    final = {}
    for arm in ("static18", "dynamic"):
        run = args.run / arm
        design = json.loads((run / "design.json").read_text())
        if (design["data_manifest_sha256"], design["config_sha256"], design["gdn_kernel"]) != (
                data_sha, config_sha, kernel):
            raise ValueError(f"Evaluation inputs or GDN kernel changed in {run}")
        print(f"{arm}: waiting for final checkpoint", flush=True)
        final[arm] = wait_for_checkpoint(run, deadline)
        if "static18" in final and final[arm]["tokens"] != final["static18"]["tokens"]:
            raise ValueError("The checkpoints need a common training token count")
        arms[arm] = evaluate(source, run, design, dev.rows, final[arm], rows, design["chunk"])

    panel = {}
    for arm, collected in arms.items():
        panel[arm] = {f"{name}_ce": float(values[:16].mean()) for name, values in collected.items()
                      if name in ("deep", "short")}
        for metric, observed in panel[arm].items():
            if abs(observed - final[arm]["dev"][metric]) > .002:
                raise ValueError(f"Evaluation CE differs on the original panel for {arm}/{metric}")

    dynamic = arms["dynamic"]
    deep, short, scores = (dynamic[name][audit].ravel() for name in ("deep", "short", "score"))
    signed_gain = short - deep
    static = arms["static18"]["deep"][audit]
    short_ce = float(short.mean())
    thresholds = policies(dynamic["score"][calibration].ravel(), scores, signed_gain, short_ce,
                          (.25, .30, 1 / 3, .38, .50))
    for report in thresholds:
        report["probe_minus_static18_ce"] = float(report["probe_ce"] - static.mean())
    rx, ry = average_ranks(scores), average_ranks(np.maximum(signed_gain, 0))
    count = len(scores) // 4
    predicted = np.argsort(scores, kind="stable")[-count:]
    actual = np.argsort(signed_gain, kind="stable")[-count:]
    write_json(args.out, dict(
        step=final["static18"]["step"], training_tokens=final["static18"]["tokens"],
        calibration_tokens=int(dynamic["score"][calibration].size), audit_tokens=int(len(scores)),
        original_panel_ce=panel, teacher_ce_original_panel=final["dynamic"]["dev"]["teacher_ce"],
        audit=dict(static18_ce=float(static.mean()), deep_ce=float(deep.mean()), short_ce=short_ce,
                   route_spearman=float(np.corrcoef(rx, ry)[0, 1]),
                   top25_recall=float(np.intersect1d(predicted, actual).size / count)),
        methods=thresholds, data_manifest_sha256=data_sha, kernel=kernel,
        scope="Teacher-forced token CE with calibrated thresholds and an evaluation-only oracle",
    ))


if __name__ == "__main__":
    main()

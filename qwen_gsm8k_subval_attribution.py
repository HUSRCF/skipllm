"""Clean, leak-free Step A (iso-latency quota backfill) + Step B (200-step GSM8K-Polish) attribution on sub-val & pilot ONLY."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from native_reader_gpu_availability import TIMING_GPU_ENV, gpu_uuids, is_idle, reserve_idle, snapshot
from qwen_math_cot_eval import paired_accuracy_comparison

REPO = Path("/data/zhuoxu/hipfire/skipllm")
REG_V2 = Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2")
GSM8K_SUBVAL_REG = REPO / "results/qwen35-v3-gsm8k-subval/registry"
FINAL_TEST_DIR = REPO / "results/qwen35-v3-registered-v2-final-test"
PROBE_ROOT = REPO / "results/qwen35-gsm8k-subval-probe"
POLISH_DATA = PROBE_ROOT / "gsm8k-polish-data"
CALIB_128_REG = POLISH_DATA / "gsm8k-train-calib-128"
MODELS = Path("/data/zhuoxu/models/qwen3.5")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_final_test_release() -> None:
    overview = FINAL_TEST_DIR / "test-overview.json"
    lock_path = FINAL_TEST_DIR / "runner.lock"
    while True:
        if overview.is_file():
            with lock_path.open("a") as lf:
                try:
                    fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(lf, fcntl.LOCK_UN)
                    print(f"[{utc_now()}] Confirmed registered-v2/test completed and released runner.lock.", flush=True)
                    return
                except BlockingIOError:
                    pass
        time.sleep(15)


def acquire_clean_idle_4090s(timeout_sec: int = 7200) -> tuple[list[int], list[str], list]:
    """Acquire 4 strictly clean (<128 MiB, 0 PIDs) RTX 4090s if available, else 2 strictly clean RTX 4090s."""
    uuids = gpu_uuids(range(8))
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        status = snapshot(uuids)
        picked_idx, picked_uuids, leases = [], [], []
        try:
            for idx, uuid in enumerate(uuids):
                if not is_idle(status[uuid]):
                    continue
                res = reserve_idle((uuid,))
                if res is not None:
                    picked_idx.append(idx)
                    picked_uuids.append(uuid)
                    leases.append(res[1])
                    if len(leases) == 4:
                        print(f"[{utc_now()}] Reserved 4 clean idle 4090s: indices={picked_idx}", flush=True)
                        return picked_idx, picked_uuids, leases
            if len(leases) >= 2:
                # Keep exactly 2 clean cards (power-of-two world=2 for exact 64q/4fw global batch parity!)
                for extra in leases[2:]:
                    extra.close()
                picked_idx = picked_idx[:2]
                picked_uuids = picked_uuids[:2]
                leases = leases[:2]
                print(f"[{utc_now()}] Reserved 2 clean idle 4090s (world=2): indices={picked_idx}", flush=True)
                return picked_idx, picked_uuids, leases
            for l in leases:
                l.close()
        except BaseException:
            for l in leases:
                l.close()
            raise
        time.sleep(10)
    raise TimeoutError("Timed out waiting for >=2 strictly clean idle RTX 4090 GPUs.")


def base_env(cuda_visible: str, extra: dict | None = None) -> dict[str, str]:
    fla = str(REPO / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0")
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp = f"{fla}:{prev_pp}" if prev_pp else fla
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="2",
        PYTHONPATH=pp,
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        CUDA_VISIBLE_DEVICES=cuda_visible,
        _QWEN_NSKIP_EVAL_ISOLATED="1",
    )
    if extra:
        env.update(extra)
    return env


def decode_on_leased_gpus(
    *,
    data_dir: Path,
    model_dir: Path,
    mode: str,
    ckpt: Path,
    out_dir: Path,
    gpu_uuids_sel: list[str],
    workers_per_gpu: int,
    threshold: float | None = None,
) -> dict:
    """Run sharded decode across leased GPU UUIDs using shard-decode + merge-mode (NEVER touches test)."""
    report_file = out_dir / "mode-report.json"
    if report_file.is_file():
        return read_json(report_file)

    assert data_dir.resolve() in (
        GSM8K_SUBVAL_REG.resolve(),
        REG_V2.resolve(),
        CALIB_128_REG.resolve(),
    ), f"Forbidden data_dir: {data_dir}"
    num_shards = len(gpu_uuids_sel) * workers_per_gpu
    out_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for s_idx in range(num_shards):
        uuid = gpu_uuids_sel[s_idx // workers_per_gpu]
        s_dir = out_dir / f"shard-{s_idx}-of-{num_shards}"
        s_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            str(REPO / "qwen_native_skip_eval.py"),
            "shard-decode",
            "--partition",
            "pilot",
            "--data",
            str(data_dir),
            "--model",
            str(model_dir),
            "--mode",
            mode,
            "--ckpt",
            str(ckpt),
            "--max-tokens",
            "384",
            "--resume-shard",
            "--num-shards",
            str(num_shards),
            "--shard-index",
            str(s_idx),
            "--out",
            str(out_dir),
            "--devices",
            "0",
        ]
        if threshold is not None:
            cmd.extend(["--threshold", str(threshold)])
        logf = (s_dir / "decode.log").open("w", encoding="utf-8")
        p = subprocess.Popen(cmd, cwd=REPO, env=base_env(uuid), stdout=logf, stderr=subprocess.STDOUT)
        procs.append((s_idx, p, logf))

    failed = []
    for s_idx, p, logf in procs:
        rc = p.wait()
        logf.close()
        if rc != 0:
            failed.append((s_idx, rc))
    if failed:
        raise RuntimeError(f"Shard decode failed in {out_dir}: {failed}")

    subprocess.run(
        [
            sys.executable,
            "-u",
            str(REPO / "qwen_native_skip_eval.py"),
            "merge-mode",
            "--partition",
            "pilot",
            "--data",
            str(data_dir),
            "--model",
            str(model_dir),
            "--mode-dir",
            str(out_dir),
            "--num-shards",
            str(num_shards),
        ],
        cwd=REPO,
        env=base_env(""),
        check=True,
    )
    return read_json(report_file)


def calibrate_isolat_tau_on_calib128(
    *,
    dyn_ckpt: Path,
    model_4b: Path,
    calib_work_dir: Path,
    gpu_uuids_sel: list[str],
    tau_grid: dict[str, float],
    target_layers: float = 23.85,
) -> tuple[float, dict]:
    """Calibrate iso-latency threshold (~23.85L) STRICTLY on disjoint gsm8k-train-calib-128 using ONLY decode_mean_layers.
    Zero contact with sub-val GSM8K (134), pilot (400), or test (6101), and zero accuracy-label access!
    """
    calib_work_dir.mkdir(parents=True, exist_ok=True)
    lock_json = calib_work_dir / "locked-isolat-tau.json"
    if lock_json.is_file():
        saved = read_json(lock_json)
        return float(saved["locked_tau"]), saved

    cand_names = ["d31_5", "d32_08_isolat", "d33_33_isolayer"]
    points: dict[str, dict] = {}
    for cname in cand_names:
        ctau = float(tau_grid[cname])
        rep = decode_on_leased_gpus(
            data_dir=CALIB_128_REG,
            model_dir=model_4b,
            mode="dynamic-online",
            ckpt=dyn_ckpt,
            out_dir=calib_work_dir / f"calib128-{cname}",
            gpu_uuids_sel=gpu_uuids_sel,
            workers_per_gpu=2,
            threshold=ctau,
        )
        # Inspect ONLY unlabeled routing geometry (never accuracy!)
        points[cname] = {
            "tau": ctau,
            "decode_deep_rate": rep["routing"]["decode_deep_rate"],
            "decode_mean_layers": rep["routing"]["decode_mean_layers"],
        }

    under_24 = [(k, v) for k, v in points.items() if v["decode_mean_layers"] < 23.98]
    best_name, best_info = min(
        under_24 if under_24 else list(points.items()),
        key=lambda kv: abs(kv[1]["decode_mean_layers"] - target_layers),
    )

    if abs(best_info["decode_mean_layers"] - target_layers) > 0.10:
        pts = sorted((v["tau"], v["decode_mean_layers"]) for v in points.values())
        pts.sort(key=lambda x: x[1])
        tau_interp = best_info["tau"]
        for (t0, l0), (t1, l1) in zip(pts[:-1], pts[1:]):
            if l0 <= target_layers <= l1 and abs(l1 - l0) > 1e-4:
                frac = (target_layers - l0) / (l1 - l0)
                tau_interp = round(t0 + frac * (t1 - t0), 6)
                break
        if tau_interp != best_info["tau"]:
            rep_ref = decode_on_leased_gpus(
                data_dir=CALIB_128_REG,
                model_dir=model_4b,
                mode="dynamic-online",
                ckpt=dyn_ckpt,
                out_dir=calib_work_dir / "calib128-refined",
                gpu_uuids_sel=gpu_uuids_sel,
                workers_per_gpu=2,
                threshold=tau_interp,
            )
            points["refined"] = {
                "tau": tau_interp,
                "decode_deep_rate": rep_ref["routing"]["decode_deep_rate"],
                "decode_mean_layers": rep_ref["routing"]["decode_mean_layers"],
            }
            if rep_ref["routing"]["decode_mean_layers"] < 23.98 and abs(
                rep_ref["routing"]["decode_mean_layers"] - target_layers
            ) < abs(best_info["decode_mean_layers"] - target_layers):
                best_name = "refined"
                best_info = points["refined"]

    payload = {
        "calibration_split": "gsm8k-train-calib-128 (unseen by v3 & Step B, 100% disjoint from sub-val/pilot/test)",
        "selection_metric": f"min |decode_mean_layers - {target_layers}| (label-blind)",
        "selected_candidate": best_name,
        "locked_tau": best_info["tau"],
        "calib128_points": points,
    }
    write_json(lock_json, payload)
    return float(best_info["tau"]), payload


def correct_map_from_dir(mode_dir: Path) -> dict[str, bool]:
    rows = read_jsonl(mode_dir / "audit.jsonl")
    return {r["id"]: (r["status"] in ("answer_verified", "duplicate_correct_trace")) for r in rows}


def run_step_a(gpu_indices_sel: list[int], gpu_uuids_sel: list[str]) -> dict:
    step_a_dir = PROBE_ROOT / "step-a-quota-backfill"
    step_a_dir.mkdir(parents=True, exist_ok=True)
    lock_4b = read_json(REPO / "results/qwen35-4b-v3-seam-20261204t055845z/locked-tau-star-4b.json")
    dyn_ckpt = Path(lock_4b["checkpoint_path"])
    static_ckpt = Path(lock_4b["static24_checkpoint_path"])
    native_ckpt = REPO / "results/qwen35-4b-v3-seam-20261204t055845z/checkpoints/native32.pt"
    model_4b = MODELS / "Qwen3.5-4B"

    calib_file = step_a_dir / "calib/calib-quantiles.json"
    if not calib_file.is_file():
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REPO / "qwen_gsm8k_polish_sft.py"),
                "--calib-only",
                "--mode",
                "dyn20_32",
                "--model",
                str(model_4b),
                "--init-checkpoint",
                str(dyn_ckpt),
                "--data",
                str(POLISH_DATA / "4b"),
                "--out",
                str(step_a_dir / "calib"),
            ],
            cwd=REPO,
            env=base_env(gpu_uuids_sel[0]),
            check=True,
        )
    calib = read_json(calib_file)
    chosen_tau, calib_trace = calibrate_isolat_tau_on_calib128(
        dyn_ckpt=dyn_ckpt,
        model_4b=model_4b,
        calib_work_dir=step_a_dir / "calib128-isolat",
        gpu_uuids_sel=gpu_uuids_sel,
        tau_grid=calib["gsm8k_subval_tau_grid"],
        target_layers=23.85,
    )

    # Single-shot evaluation on sub-val GSM8K (134 items) with pre-locked chosen_tau!
    chosen_gsm8k_dir = step_a_dir / "eval-gsm8k-subval-134"
    subval_rep = decode_on_leased_gpus(
        data_dir=GSM8K_SUBVAL_REG,
        model_dir=model_4b,
        mode="dynamic-online",
        ckpt=dyn_ckpt,
        out_dir=chosen_gsm8k_dir,
        gpu_uuids_sel=gpu_uuids_sel,
        workers_per_gpu=2,
        threshold=chosen_tau,
    )

    # Exclusive 48-problem batch=1 timing on GPU 0 AND pilot-400 decode on remaining GPU(s) in parallel!
    timing_json = step_a_dir / "timing-4090-batch1-step-a.json"
    pilot_dir = step_a_dir / "pilot-400-isolat"
    timing_proc = None
    timing_log = None
    if not timing_json.is_file():
        t_cmd = [
            sys.executable,
            "-u",
            str(REPO / "qwen_native_skip_eval.py"),
            "timing",
            "--data",
            str(GSM8K_SUBVAL_REG),
            "--model",
            str(model_4b),
            "--dynamic-ckpt",
            str(dyn_ckpt),
            "--static18-ckpt",
            str(static_ckpt),
            "--native24-ckpt",
            str(native_ckpt),
            "--threshold",
            str(chosen_tau),
            "--devices",
            "0",
            "--num-prompts",
            "48",
            "--seed",
            "719",
            "--max-tokens",
            "384",
            "--out",
            str(timing_json),
        ]
        timing_log = (step_a_dir / "timing.log").open("w", encoding="utf-8")
        timing_proc = subprocess.Popen(
            t_cmd,
            cwd=REPO,
            env=base_env(
                gpu_uuids_sel[0],
                {
                    TIMING_GPU_ENV: gpu_uuids_sel[0],
                    "_QWEN_NSKIP_CHOSEN_IDX": str(gpu_indices_sel[0]),
                    "_QWEN_NSKIP_CHOSEN_UUID": gpu_uuids_sel[0],
                },
            ),
            stdout=timing_log,
            stderr=subprocess.STDOUT,
        )

    pilot_rep = decode_on_leased_gpus(
        data_dir=REG_V2,
        model_dir=model_4b,
        mode="dynamic-online",
        ckpt=dyn_ckpt,
        out_dir=pilot_dir,
        gpu_uuids_sel=gpu_uuids_sel[1:],
        workers_per_gpu=2,
        threshold=chosen_tau,
    )

    if timing_proc is not None:
        rc = timing_proc.wait()
        timing_log.close()
        if rc != 0:
            raise RuntimeError(f"Step A timing failed with rc={rc}")
    timing_data = read_json(timing_json)

    # Paired comparisons on sub-val GSM8K (134) — candidate FIRST, baseline SECOND (returns candidate - baseline)
    base_online_dir = REPO / "results/qwen35-v3-gsm8k-subval/4b/dynamic-online"
    base_static_dir = REPO / "results/qwen35-v3-gsm8k-subval/4b/static24"
    gsm_ids = [r["id"] for r in read_jsonl(GSM8K_SUBVAL_REG / "pilot-prompts.jsonl")]
    cm_step_a = correct_map_from_dir(chosen_gsm8k_dir)
    cm_base_online = correct_map_from_dir(base_online_dir)
    cm_base_static = correct_map_from_dir(base_static_dir)

    out = {
        "selected_tau": chosen_tau,
        "calibration_trace": calib_trace,
        "subval_gsm8k_134": subval_rep,
        "pilot_400": pilot_rep,
        "timing_4090_batch1": timing_data["arms"],
        "paired_vs_locked_tau2875_on_gsm8k_134": paired_accuracy_comparison(cm_step_a, cm_base_online, gsm_ids),
        "paired_vs_v3_static24_on_gsm8k_134": paired_accuracy_comparison(cm_step_a, cm_base_static, gsm_ids),
    }
    write_json(step_a_dir / "step-a-summary.json", out)
    return out


def run_torchrun_polish(
    *,
    mode: str,
    model_dir: Path,
    init_ckpt: Path,
    data_dir: Path,
    out_dir: Path,
    gpu_uuids_sel: list[str],
    batch_math: int,
    math_micro: int,
    replay_micro: int,
    cpu_offload_opt: bool,
    fla_conv_backward: bool,
    all_evals_done: bool,
) -> Path:
    final_pt = out_dir / "final.pt"
    sha_file = out_dir / "checkpoint.sha256"
    if final_pt.is_file() or (sha_file.is_file() and all_evals_done):
        return final_pt
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_f = out_dir / "curve.jsonl"
    if curve_f.is_file():
        curve_f.unlink()
    port = free_port()
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--nproc_per_node={len(gpu_uuids_sel)}",
        f"--master_port={port}",
        str(REPO / "qwen_gsm8k_polish_sft.py"),
        "--mode",
        mode,
        "--model",
        str(model_dir),
        "--init-checkpoint",
        str(init_ckpt),
        "--data",
        str(data_dir),
        "--out",
        str(out_dir),
        "--steps",
        "200",
        "--warmup-steps",
        "20",
        "--lr",
        "1e-5",
        "--lr-min",
        "2e-6",
        "--batch-math",
        str(batch_math),
        "--math-micro-per-step",
        str(math_micro),
        "--replay-micro-per-step",
        str(replay_micro),
        "--ckpt-seq-len",
        "0",
        "--chunk",
        "256",
    ]
    if cpu_offload_opt:
        cmd.append("--cpu-offload-opt")
    if fla_conv_backward:
        cmd.append("--fla-conv-backward")
    with (out_dir / "train.log").open("w", encoding="utf-8") as lf:
        subprocess.run(
            cmd,
            cwd=REPO,
            env=base_env(",".join(gpu_uuids_sel)),
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=True,
        )
    if not final_pt.is_file():
        raise FileNotFoundError(f"Expected checkpoint {final_pt} after training")
    return final_pt


def run_step_b_scale(scale: str, gpu_uuids_sel: list[str]) -> dict:
    s_root = PROBE_ROOT / "step-b-gsm8k-polish" / scale
    s_root.mkdir(parents=True, exist_ok=True)
    world = len(gpu_uuids_sel)
    assert world in (2, 4), f"Expected world in (2, 4), got {world}"
    replay_micro = 4 // world  # Exact 4 FineWeb/FineMath 1024-tok rows per step regardless of world=2 or world=4

    if scale == "4b":
        model_dir = MODELS / "Qwen3.5-4B"
        lock = read_json(REPO / "results/qwen35-4b-v3-seam-20261204t055845z/locked-tau-star-4b.json")
        dyn_init = Path(lock["checkpoint_path"])
        static_init = Path(lock["static24_checkpoint_path"])
        dyn_mode, static_mode, static_label = "dyn20_32", "static24_l1_16_l25_32", "static24"
        batch_math = 1
        math_micro = 64 // (world * batch_math)
        cpu_off, fla_bwd, workers = True, True, 2
        v3_gsm_dir = REPO / "results/qwen35-v3-gsm8k-subval/4b"
        v3_pilot_dir = REPO / "results/qwen35-4b-v3-seam-20261204t055845z/eval-pilot"
        expected_arm_names = ("dynamic-full", "dynamic-online-subval30", static_label, "dynamic-online-isolat")
    else:
        model_dir = MODELS / "Qwen3.5-0.8B"
        lock = read_json(REPO / "results/qwen35-08b-v3-endgame/locked-tau-star-08b.json")
        dyn_init = Path(lock["checkpoint_path"])
        static_init = REPO / "results/qwen35-08b-v3-endgame/sft/static18/best.pt"
        dyn_mode, static_mode, static_label = "dyn15_24", "static18_l1_12_l19_24", "static18"
        batch_math = 4
        math_micro = 64 // (world * batch_math)
        cpu_off, fla_bwd, workers = False, True, 3
        v3_gsm_dir = REPO / "results/qwen35-v3-gsm8k-subval/08b"
        v3_pilot_dir = REPO / "results/qwen35-08b-v3-endgame/eval-pilot"
        expected_arm_names = ("dynamic-full", "dynamic-online-subval30", static_label)

    dyn_train_dir = s_root / f"sft-{dyn_mode}"
    static_train_dir = s_root / f"sft-{static_label}"
    gsm_eval_root = s_root / "eval-gsm8k-subval-134"
    pilot_eval_root = s_root / "eval-pilot-400"

    dyn_evals_done = all(
        (gsm_eval_root / a / "mode-report.json").is_file() and (pilot_eval_root / a / "mode-report.json").is_file()
        for a in expected_arm_names
        if a != static_label
    )
    static_evals_done = (gsm_eval_root / static_label / "mode-report.json").is_file() and (
        pilot_eval_root / static_label / "mode-report.json"
    ).is_file()

    dyn_pt = run_torchrun_polish(
        mode=dyn_mode,
        model_dir=model_dir,
        init_ckpt=dyn_init,
        data_dir=POLISH_DATA / scale,
        out_dir=dyn_train_dir,
        gpu_uuids_sel=gpu_uuids_sel,
        batch_math=batch_math,
        math_micro=math_micro,
        replay_micro=replay_micro,
        cpu_offload_opt=cpu_off,
        fla_conv_backward=fla_bwd,
        all_evals_done=dyn_evals_done,
    )
    static_pt = run_torchrun_polish(
        mode=static_mode,
        model_dir=model_dir,
        init_ckpt=static_init,
        data_dir=POLISH_DATA / scale,
        out_dir=static_train_dir,
        gpu_uuids_sel=gpu_uuids_sel,
        batch_math=batch_math,
        math_micro=math_micro,
        replay_micro=replay_micro,
        cpu_offload_opt=cpu_off,
        fla_conv_backward=fla_bwd,
        all_evals_done=static_evals_done,
    )

    sv200 = read_json(dyn_train_dir / "subval-step-200.json")
    tau_subval30 = float(sv200["subval_tau"])
    tau_isolat = None
    isolat_calib_trace = None

    eval_arms = [
        ("dynamic-full", "dynamic-full", dyn_pt, None),
        ("dynamic-online-subval30", "dynamic-online", dyn_pt, tau_subval30),
        (static_label, "static18", static_pt, None),
    ]
    if scale == "4b":
        if not dyn_evals_done:
            tau_isolat, isolat_calib_trace = calibrate_isolat_tau_on_calib128(
                dyn_ckpt=dyn_pt,
                model_4b=model_dir,
                calib_work_dir=s_root / "calib128-isolat",
                gpu_uuids_sel=gpu_uuids_sel,
                tau_grid=sv200["gsm8k_subval_tau_grid"],
                target_layers=23.85,
            )
        else:
            isolat_calib_trace = read_json(s_root / "calib128-isolat/locked-isolat-tau.json")
            tau_isolat = float(isolat_calib_trace["locked_tau"])
        eval_arms.append(("dynamic-online-isolat", "dynamic-online", dyn_pt, tau_isolat))

    gsm_reports = {}
    pilot_reports = {}
    for arm_name, eval_mode, ckpt_path, tau in eval_arms:
        gsm_reports[arm_name] = decode_on_leased_gpus(
            data_dir=GSM8K_SUBVAL_REG,
            model_dir=model_dir,
            mode=eval_mode,
            ckpt=ckpt_path,
            out_dir=gsm_eval_root / arm_name,
            gpu_uuids_sel=gpu_uuids_sel,
            workers_per_gpu=workers,
            threshold=tau,
        )
        pilot_reports[arm_name] = decode_on_leased_gpus(
            data_dir=REG_V2,
            model_dir=model_dir,
            mode=eval_mode,
            ckpt=ckpt_path,
            out_dir=pilot_eval_root / arm_name,
            gpu_uuids_sel=gpu_uuids_sel,
            workers_per_gpu=workers,
            threshold=tau,
        )

    # Hash and clean up temporary .pt checkpoints ONLY after all downstream decodes succeed
    for tdir, pt in ((dyn_train_dir, dyn_pt), (static_train_dir, static_pt)):
        if pt.is_file():
            (tdir / "checkpoint.sha256").write_text(sha256_file(pt) + "\n", encoding="utf-8")
            pt.unlink()

    gsm_ids = [r["id"] for r in read_jsonl(GSM8K_SUBVAL_REG / "pilot-prompts.jsonl")]
    pilot_rows = read_jsonl(REG_V2 / "pilot-prompts.jsonl")
    pilot_ids = [r["id"] for r in pilot_rows]
    pilot_math_ids = [r["id"] for r in pilot_rows if r["dataset"] == "math"]

    cm_pol_on = correct_map_from_dir(gsm_eval_root / "dynamic-online-subval30")
    cm_pol_st = correct_map_from_dir(gsm_eval_root / static_label)
    cm_pol_full = correct_map_from_dir(gsm_eval_root / "dynamic-full")
    cm_v3_on = correct_map_from_dir(v3_gsm_dir / "dynamic-online")
    cm_v3_full = correct_map_from_dir(v3_gsm_dir / "dynamic-full")

    v3_on_pilot_subdir = (
        v3_pilot_dir / "dynamic-online"
        if (v3_pilot_dir / "dynamic-online/audit.jsonl").is_file()
        else v3_pilot_dir / "cot-warmup-online-subval"
    )
    cm_pol_pilot_on = correct_map_from_dir(pilot_eval_root / "dynamic-online-subval30")
    cm_pol_pilot_st = correct_map_from_dir(pilot_eval_root / static_label)

    # Candidate FIRST, baseline SECOND -> diff_b_minus_a = candidate - baseline!
    paired = {
        "gsm8k_134_polish_online_vs_polish_static": paired_accuracy_comparison(cm_pol_on, cm_pol_st, gsm_ids),
        "gsm8k_134_polish_online_vs_v3_online": paired_accuracy_comparison(cm_pol_on, cm_v3_on, gsm_ids),
        "gsm8k_134_polish_full_vs_v3_full": paired_accuracy_comparison(cm_pol_full, cm_v3_full, gsm_ids),
        "pilot_400_polish_online_vs_polish_static": paired_accuracy_comparison(
            cm_pol_pilot_on, cm_pol_pilot_st, pilot_ids
        ),
    }
    if v3_on_pilot_subdir.is_dir() and (v3_on_pilot_subdir / "audit.jsonl").is_file():
        cm_v3_pilot_on = correct_map_from_dir(v3_on_pilot_subdir)
        paired["pilot_400_polish_online_vs_v3_online"] = paired_accuracy_comparison(
            cm_pol_pilot_on, cm_v3_pilot_on, pilot_ids
        )
        paired["pilot_math_200_polish_online_vs_v3_online"] = paired_accuracy_comparison(
            cm_pol_pilot_on, cm_v3_pilot_on, pilot_math_ids
        )
    if scale == "4b":
        cm_pol_iso = correct_map_from_dir(gsm_eval_root / "dynamic-online-isolat")
        paired["gsm8k_134_polish_isolat_vs_polish_static"] = paired_accuracy_comparison(
            cm_pol_iso, cm_pol_st, gsm_ids
        )
        paired["gsm8k_134_polish_isolat_vs_v3_online"] = paired_accuracy_comparison(
            cm_pol_iso, cm_v3_on, gsm_ids
        )

    summary = {
        "scale": scale,
        "world_size_used": world,
        "tau_subval30": tau_subval30,
        "tau_isolat": tau_isolat,
        "isolat_calibration_trace": isolat_calib_trace,
        "subval_step_0": read_json(dyn_train_dir / "subval-step-0.json"),
        "subval_step_200": sv200,
        "gsm8k_subval_134": gsm_reports,
        "pilot_400": pilot_reports,
        "paired_comparisons": paired,
    }
    write_json(s_root / f"step-b-{scale}-summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip-wait-final-test", action="store_true")
    p.add_argument("--step-a-only", action="store_true")
    args = p.parse_args()

    if not args.skip_wait_final_test:
        wait_for_final_test_release()

    leased_indices, leased_uuids, leases = acquire_clean_idle_4090s()
    try:
        t0 = time.monotonic()
        print(f"[{utc_now()}] Starting Step A (4B v3 zero-retrain iso-latency quota backfill)...", flush=True)
        step_a = run_step_a(leased_indices, leased_uuids)
        print(
            f"[{utc_now()}] Step A finished in {time.monotonic() - t0:.1f}s: "
            f"tau={step_a['selected_tau']} -> {step_a['subval_gsm8k_134']['accuracy']*100:.2f}% "
            f"@ {step_a['subval_gsm8k_134']['routing']['decode_mean_layers']}L",
            flush=True,
        )
        if args.step_a_only:
            return

        t_b = time.monotonic()
        print(f"[{utc_now()}] Starting Step B (4B + 0.8B 200-step GSM8K-Polish symmetric fine-tuning)...", flush=True)
        step_b_4b = run_step_b_scale("4b", leased_uuids)
        step_b_08b = run_step_b_scale("08b", leased_uuids)
        print(f"[{utc_now()}] Step B finished in {time.monotonic() - t_b:.1f}s.", flush=True)

        full_report = {
            "completed_utc": utc_now(),
            "evaluation_scope_seal": {
                "subval_gsm8k_questions": 134,
                "pilot_questions": 400,
                "isolat_calibration_split": "gsm8k-train-calib-128 (100% disjoint from v3 train, Step B, sub-val, pilot, test)",
                "registered_v2_test_contacted": False,
            },
            "polish_dataset_manifest": read_json(POLISH_DATA / "polish-data-manifest.json"),
            "step_a_zero_retrain_quota_backfill_4b": step_a,
            "step_b_gsm8k_polish_4b": step_b_4b,
            "step_b_gsm8k_polish_08b": step_b_08b,
        }
        write_json(PROBE_ROOT / "subval-attribution-summary.json", full_report)
        print(f"[{utc_now()}] Wrote {PROBE_ROOT / 'subval-attribution-summary.json'}", flush=True)
    finally:
        for l in leases:
            l.close()


if __name__ == "__main__":
    main()

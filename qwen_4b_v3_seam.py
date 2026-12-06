"""Prepare full-length replay and train a 4B seam-only → Registered-v3 pair."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from teacher_rollouts import digest


CONTEXT = 1024
PAD_ID = 248044
SOURCES = ("finemath", "fineweb")
STAGE1_STEPS = 1200
STAGE1_REPLAY_MICROS = 10
RANKS = 4
MODE = "dyn20_32"
STATIC_MODE = "static24_l1_16_l25_32"


def prepare(args):
    import numpy as np

    preadapt = args.bank / "preadapt-manifest.json"
    v3 = args.v3 / "sft-data-manifest.json"
    bank = json.loads(preadapt.read_text())
    sft = json.loads(v3.read_text())
    for manifest in (bank, sft):
        if (manifest["context"], manifest["row_width"]) != (CONTEXT, CONTEXT + 1):
            raise ValueError("Replay and SFT require 1,025 tokens per full row")
    if digest(args.tokenizer) != digest(args.bank_tokenizer):
        raise ValueError("The replay bank and 4B must use the same tokenizer vocabulary")
    for directory, manifest in ((args.bank, bank), (args.v3, sft)):
        for name, expected in manifest["sha256"].items():
            if digest(directory / name) != expected:
                raise ValueError(f"Source checksum mismatch: {directory / name}")
    if args.out.exists():
        raise FileExistsError(args.out)

    seen = set()
    for directory, manifest, source in [(args.bank, bank, src) for src in SOURCES] + [(args.v3, sft, "fineweb")]:
        values = np.memmap(directory / f"{source}-dev-1024.u32", mode="r", dtype="<u4",
                           shape=(manifest[f"{source}_dev_rows"], CONTEXT + 1))
        seen.update(hashlib.blake2b(row, digest_size=16).digest() for row in values)

    pre_rows = STAGE1_STEPS * STAGE1_REPLAY_MICROS * RANKS // len(SOURCES)
    # Two epochs, 64 math questions and four replay rows per update.
    sft_steps = 2 * (sft["train_questions"] // (RANKS * 2 * 8))
    replay_rows = sft_steps * RANKS // len(SOURCES)
    rng = np.random.default_rng(args.seed)
    selected = {}
    valid_rows = {}
    for source in SOURCES:
        arr = np.memmap(args.bank / f"{source}-train-1024.u32", mode="r", dtype="<u4",
                        shape=(bank[f"{source}_train_rows"], CONTEXT + 1))
        full = np.concatenate([
            start + np.flatnonzero(np.all(arr[start:start + 2048] != PAD_ID, axis=1))
            for start in range(0, len(arr), 2048)
        ])
        valid_rows[source] = len(full)
        indices = []
        for idx in rng.permutation(full):
            signature = hashlib.blake2b(arr[idx], digest_size=16).digest()
            if signature in seen:
                continue
            seen.add(signature)
            indices.append(idx)
            if len(indices) == pre_rows + replay_rows:
                break
        if len(indices) != pre_rows + replay_rows:
            raise ValueError(f"Insufficient distinct full {source} rows: {len(indices)}")
        selected[source] = (arr, np.asarray(indices))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".qwen-v3-") as temp:
        package = Path(temp) / "data"
        package.mkdir()
        for stage, start, count in (("stage1", 0, pre_rows), ("stage2", pre_rows, replay_rows)):
            target = package / stage
            target.mkdir()
            info = dict(sft) if stage == "stage2" else {"context": CONTEXT, "row_width": CONTEXT + 1}
            names = ["math-subval-300.pt", "fineweb-dev-1024.u32"]
            if stage == "stage2":
                names.append("math-train-grouped.pt")
            for name in names:
                shutil.copyfile(args.v3 / name, target / name)
            replay = target / "fineweb-train-1024.u32"
            with replay.open("wb") as stream:
                for source in SOURCES:
                    arr, indices = selected[source]
                    for offset in range(start, start + count, 1024):
                        arr[indices[offset:min(offset + 1024, start + count)]].tofile(stream)
            info.update(
                subval_questions=sft["subval_questions"],
                fineweb_dev_rows=sft["fineweb_dev_rows"],
                fineweb_train_rows=count * len(SOURCES),
                replay_sources={"finemath-4plus": count, "fineweb-edu": count},
                replay_fineweb_period=2,
                sha256={name: digest(target / name) for name in (*names, replay.name)},
            )
            info.pop("replay_bank_meta_sha256", None)
            (target / "sft-data-manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        plan = dict(
            seed=args.seed, source_bank_sha256=digest(preadapt), v3_sha256=digest(v3),
            tokenizer_sha256=digest(args.tokenizer), full_rows_available=valid_rows,
            stage1_steps=STAGE1_STEPS, stage1_tokens=pre_rows * len(SOURCES) * CONTEXT,
            stage1_rows_per_source=pre_rows, stage2_steps=sft_steps, stage2_rows_per_source=replay_rows,
            stage2_train_questions=sft["train_questions"],
        )
        (package / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        package.rename(args.out)
    print(json.dumps(plan, indent=2), flush=True)


def stage_command(args, stage, *, init=None, max_steps=None):
    cmd = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={RANKS}",
        "-m", "qwen_native_skip_sft", "worker", "--bf16-zero", "--mode", args.mode,
        "--model", str(args.model), "--data", str(args.data / stage), "--out", str(args.out / stage),
        "--context", str(CONTEXT), "--seed", str(args.seed), "--route-deep-rate", "0.30",
        "--route-weight", "0.05", "--short-weight", "0.15", "--precompute-token-indices", "--eval-batch", "2",
        "--router-mask-warmup", "100" if not args.smoke else "0",
    ]
    if args.mode == MODE:
        cmd.extend(("--reuse-oracle-kl", "--precompute-batch-counts"))
    if stage == "stage1":
        cmd.extend(("--seam-only", "--max-steps", str(max_steps or STAGE1_STEPS),
                    "--replay-micro-per-step", str(STAGE1_REPLAY_MICROS), "--warmup-steps", "0",
                    "--lr", "5e-5", "--lr-min", "5e-6", "--inter-weight", "0.45", "--deep-weight", "0.40",
                    "--no-vocab-checkpoint", "--eval-every", "400"))
    else:
        cmd.extend(("--epochs", "2", "--batch-math", "2", "--math-micro-per-step", "8",
                    "--warmup-steps", "100", "--lr", "4e-5", "--lr-min", "4e-6",
                    "--inter-weight", "0.50", "--deep-weight", "0.35", "--eval-every", "400"))
        if max_steps is not None:
            cmd.extend(("--max-steps", str(max_steps)))
        if init is not None:
            cmd.extend(("--init-checkpoint", str(init)))
    if args.smoke:
        cmd.extend(("--benchmark-warmup", "1", "--log-every", "1"))
    return cmd


def run(args):
    plan = json.loads((args.data / "plan.json").read_text())
    if args.mode == "native32" and not args.direct:
        raise ValueError("The native32 control trains the full backbone directly")
    if digest(args.model / "tokenizer.json") != plan["tokenizer_sha256"]:
        raise ValueError("4B tokenizer checksum differs from the replay bank")
    if len(set(args.devices)) != RANKS:
        raise ValueError("Specify four distinct HIP device indices")
    args.data = args.data.resolve()
    args.model = args.model.resolve()
    args.out = args.out.resolve()
    stages = ("stage2",) if args.direct else ("stage1", "stage2")
    if args.smoke and not args.direct:
        stages = ("stage1",)
    commands = {}
    for stage in stages:
        directory = args.data / stage
        manifest = json.loads((directory / "sft-data-manifest.json").read_text())
        for name, sha in manifest["sha256"].items():
            if digest(directory / name) != sha:
                raise ValueError(f"Input checksum mismatch: {directory / name}")
        initial = args.out / "stage1/final.pt" if stage == "stage2" and not args.direct else None
        commands[stage] = stage_command(args, stage, init=initial, max_steps=3 if args.smoke else None)
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return

    from native_reader_gpu_availability import amd_smi, reserve_idle_rocm

    buses = json.loads(subprocess.check_output(["rocm-smi", "--showbus", "--json"], text=True))
    by_bus = {device["bdf"].lower(): device for device in amd_smi("list")}
    devices = [by_bus[buses[f"card{idx}"]["PCI Bus"].lower()] for idx in args.devices]
    args.out.mkdir(parents=True, exist_ok=True)
    with ExitStack() as leases:
        for device in devices:
            reservation = reserve_idle_rocm(device["gpu"], device["uuid"])
            if reservation is None:
                raise RuntimeError(f"GCD {device['bdf']} is busy")
            leases.enter_context(reservation[1])
        env = dict(os.environ, ROCR_VISIBLE_DEVICES=",".join(map(str, args.devices)), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTORCH_ALLOC_CONF="expandable_segments:True")
        env.pop("HIP_VISIBLE_DEVICES", None)
        env.pop("CUDA_VISIBLE_DEVICES", None)
        record = dict(devices=devices, commands=commands)
        launch_record = args.out / "launch.json"
        if launch_record.exists():
            if json.loads(launch_record.read_text()) != record:
                raise ValueError(f"Run parameters differ from {launch_record}")
        else:
            launch_record.write_text(json.dumps(record, indent=2) + "\n")
        for stage, cmd in commands.items():
            destination = args.out / stage
            marker = destination / ("benchmark.json" if args.smoke else "done.json")
            if marker.is_file() and (args.smoke or (destination / "final.pt").is_file()):
                print(f"Already completed: {destination}", flush=True)
                continue
            if destination.exists():
                raise RuntimeError(f"Incomplete training in {destination}; use a fresh output directory")
            print(f"Starting {stage} on HIP {args.devices}", flush=True)
            with (args.out / f"{stage}.log").open("w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not marker.is_file() or (not args.smoke and not (destination / "final.pt").is_file()):
                raise RuntimeError(f"Missing completion artifacts for {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("bank", "v3", "tokenizer", "bank-tokenizer", "out"):
        prep.add_argument(f"--{name}", type=Path, required=True)
    prep.add_argument("--seed", type=int, default=3417)
    prep.set_defaults(action=prepare)

    launch = sub.add_parser("run")
    for name in ("data", "model", "out"):
        launch.add_argument(f"--{name}", type=Path, required=True)
    launch.add_argument("--mode", choices=(MODE, STATIC_MODE, "native32"), default=MODE)
    launch.add_argument("--direct", action="store_true", help="Train v3 directly from the base model")
    launch.add_argument("--smoke", action="store_true", help="Time two updates after one warmup update")
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--devices", type=int, nargs=RANKS, required=True)
    launch.add_argument("--seed", type=int, default=3417)
    launch.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()

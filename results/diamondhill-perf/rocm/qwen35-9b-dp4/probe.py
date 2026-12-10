"""Measure the stock 9B SFT schedule on DiamondHill HIP 0–3."""

import argparse
from contextlib import nullcontext
import importlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = Path("/media/PM4500/skipllm")
STOCK = ROOT / "results/qwen35-9b-native-probe-20261206"
HIP_DEVICES = (0, 1, 2, 3)
TAIL_MODES = {
    "gpu-tiled-save-math-projection-tail-reference": "separate",
    "gpu-tiled-save-math-projection-traced-gemm": "separate",
    "gpu-tiled-save-math-projection-tail-packed": "packed",
    "gpu-tiled-save-math-projection-tail-split": "split-projections",
    "gpu-tiled-save-math-projection-tail-oracle": "packed",
    "gpu-tiled-save-math-projection-tail-oracle-split": "split-projections",
    "gpu-tiled-save-math-projection-tail-deferred": "separate",
}
MATH_PADDING = {
    "gpu-tiled-save-math-projection-pad32": 32,
    "gpu-tiled-save-math-projection-pad16": 16,
}
SPARSE_KL_MODES = {
    "gpu-tiled-save-math-projection-sparse-kl-math": "math",
    "gpu-tiled-save-math-projection-sparse-kl-all": "all",
}
ADAM_CROSSOVER = {f"gpu-tiled-save-math-projection-adam-crossover{i}": i for i in range(3)}
ARMS = {
    "resident": ("resident", 0),
    "cpu-full-checkpoint": ("cpu", 0),
    "cpu-short-no-checkpoint": ("cpu", 640),
    "pipelined-full-checkpoint": ("pipelined", 0),
    "pipelined-no-checkpoint": ("pipelined", 1024),
    "gpu-tiled-full-checkpoint": ("gpu-tiled", 0),
    "gpu-tiled-short-no-checkpoint": ("gpu-tiled", 640),
    "gpu-tiled-no-checkpoint": ("gpu-tiled", 1024),
    "gpu-tiled-profile": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection-pipeline": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-profile": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-shard-clip": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-shard-clip-allgather-profile": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-compact-ce": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-compact-ce-audit": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-compact-ce-gold-fma": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-compact-ce-gold-fma-audit": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline3": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-pipeline-replay256": ("gpu-tiled-pipeline", 1024),
    "gpu-tiled-save-math-projection-ddp25": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection-ddp128": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection-route-overlap": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection-and-replay": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection-and-fla": ("gpu-tiled", 1024),
    "gpu-tiled-save-math-projection-and-width": ("gpu-tiled", 1024),
    "gpu-tiled-chunk256": ("gpu-tiled", 1024),
    "gpu-tiled-allgather": ("gpu-tiled", 1024),
    **dict.fromkeys(TAIL_MODES, ("gpu-tiled", 1024)),
    **dict.fromkeys(MATH_PADDING, ("gpu-tiled", 1024)),
    **dict.fromkeys(SPARSE_KL_MODES, ("gpu-tiled", 1024)),
    **dict.fromkeys(ADAM_CROSSOVER, ("gpu-tiled-pipeline", 1024)),
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_tiled_adamw(torch, out, pinned_state, optimizer_class, staging, fixture_modes=()):
    from native_reader_qwen35_pilot import FP32MasterAdamW

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    with torch.cuda.device(device):
        rng = torch.Generator(device=device).manual_seed(538)
        stock = [
            torch.nn.Parameter(torch.randn(size, generator=rng, device=device).bfloat16())
            for size in (37, 583901)
        ]
        tiled = [torch.nn.Parameter(p.detach().clone()) for p in stock]

        def groups(params):
            return [{"params": [params[0]], "weight_decay": 0.0},
                    {"params": [params[1]], "weight_decay": 0.01}]

        settings = {"lr": 1.5e-5, "betas": (0.9, 0.95)}
        reference = FP32MasterAdamW(groups(stock), **settings)
        tiled_settings = {**settings, **staging, "resident_gib": 1e-6, "tile_mib": 1, "pinned_state": pinned_state}
        candidate = optimizer_class(groups(tiled), **tiled_settings)
        for step in range(12):
            for index, (first, second) in enumerate(zip(stock, tiled, strict=True)):
                gradient = torch.randn(first.shape, generator=rng, device=device).bfloat16()
                first.grad = gradient if index or step % 2 == 0 else None
                second.grad = first.grad
            reference.step()
            if fixture_modes:
                candidate.mode = fixture_modes[step % len(fixture_modes)]
            candidate.step()
            if fixture_modes and candidate.mode == "overlap":
                candidate.drain_state_writes()
            for first, second in zip(stock, tiled, strict=True):
                if not torch.equal(first, second):
                    raise AssertionError(f"BF16 weights differed at fixture update {step + 1}")
                for name, value in reference.state[first].items():
                    if not torch.equal(value, candidate.state[second][name].to(device)):
                        raise AssertionError(f"{name} differed at fixture update {step + 1}")
            if step == 5:
                with BytesIO() as checkpoint:
                    torch.save(candidate.state_dict(), checkpoint)
                    checkpoint.seek(0)
                    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                resumed = optimizer_class(groups(tiled), **tiled_settings)
                resumed.load_state_dict(saved)
                if resumed.bytes_left != candidate.bytes_left:
                    raise AssertionError("The optimizer's remaining GPU budget changed on restore")
                for param in tiled:
                    for name, value in candidate.state[param].items():
                        actual = resumed.state[param][name]
                        if (actual.dtype != torch.float32 or actual.device != value.device
                                or actual.is_pinned() != value.is_pinned() or not torch.equal(actual, value)):
                            raise AssertionError(f"{name} changed on restore")
                candidate = resumed
        write_json(out / f"optimizer-parity-rank{rank}.json",
                   {"updates": 12, "resumed_after_update": 6, "rank": rank,
                    "crossover_modes": fixture_modes,
                    "weights_and_fp32_states_bitwise_equal": True})


def worker():
    import torch
    import qwen_native_skip_sft as sft

    optimizer = os.environ["SKIPLLM_PROBE_OPTIMIZER"]
    tiled = optimizer.startswith("gpu-tiled")
    arm = os.environ["SKIPLLM_PROBE_ARM"]
    audit_final = os.environ.get("SKIPLLM_AUDIT_FINAL_STATE") == "1"
    staging = {"staging_slots": 3 if arm.endswith("-pipeline3") else 2} if optimizer.endswith("-pipeline") else {}
    replay_rows = {"gpu-tiled-save-math-projection-and-replay": 1024,
                   "gpu-tiled-save-math-projection-pipeline-replay256": 256}.get(arm, 0)
    ddp_mib = {"gpu-tiled-save-math-projection-ddp25": 25,
               "gpu-tiled-save-math-projection-ddp128": 128}.get(arm)
    timings = []
    crossover = nullcontext()
    fixture_modes = ()
    if optimizer != "resident":
        if optimizer == "cpu":
            from qwen_gsm8k_polish_sft import CPUOffloadFP32MasterAdamW as BaseAdamW
        elif optimizer == "pipelined":
            from offload import PipelinedCPUAdamW as BaseAdamW
        else:
            from offload import PipelinedTiledGPUAdamW, TiledGPUAdamW

            BaseAdamW = PipelinedTiledGPUAdamW if optimizer.endswith("-pipeline") else TiledGPUAdamW
            if arm in ADAM_CROSSOVER:
                from adam_crossover import MODES, crossover_scope
                from offload import CrossoverTiledGPUAdamW

                BaseAdamW = CrossoverTiledGPUAdamW
                fixture_modes = MODES
                warmup = int(sys.argv[sys.argv.index("--benchmark-warmup") + 1])
                crossover = crossover_scope(ADAM_CROSSOVER[arm], warmup)
            out = Path(sys.argv[sys.argv.index("--out") + 1])
            pinned_state = os.environ["SKIPLLM_PINNED_STATES"] == "1"
            verify_tiled_adamw(torch, out, pinned_state, BaseAdamW, staging, fixture_modes)

        class TimedAdamW(BaseAdamW):
            def __init__(self, *args, **kwargs):
                if tiled:
                    kwargs["resident_gib"] = float(os.environ["SKIPLLM_RESIDENT_GIB"])
                    kwargs["pinned_state"] = pinned_state
                    kwargs.update(staging)
                super().__init__(*args, **kwargs)

            def step(self, closure=None):
                if not timings:
                    torch.set_num_threads(int(os.environ["SKIPLLM_ADAM_THREADS"]))
                start = time.monotonic()
                result = super().step(closure)
                torch.cuda.current_stream().synchronize()
                timings.append(time.monotonic() - start)
                return result

        sft.FP32MasterAdamW = TimedAdamW
    from sft_probe import probe_scope

    tail = nullcontext()
    if audit_final or arm in TAIL_MODES or arm in MATH_PADDING or arm in SPARSE_KL_MODES or arm in ADAM_CROSSOVER:
        from tail_probe import tail_scope

        out = Path(sys.argv[sys.argv.index("--out") + 1])
        tail = tail_scope(sft, out, pair_oracle=arm.endswith(("-tail-oracle", "-tail-oracle-split")),
                          defer_head=arm.endswith("-tail-deferred"),
                          audit_routes=os.environ.get("SKIPLLM_AUDIT_TAIL_ROUTES") == "1")
    zero = nullcontext()
    if "-allgather" in arm:
        from zero_sync import allgather_scope

        zero = allgather_scope()
    final_state = nullcontext()
    if audit_final:
        from final_state_audit import final_state_scope

        final_state = final_state_scope(out, int(os.environ["RANK"]))
    clip = nullcontext()
    if "-shard-clip" in arm:
        from shard_clip import shard_clip_scope

        clip = shard_clip_scope(sft)
    with (final_state, clip as clip_records, tail as tail_stats, zero as sync_records, crossover as crossover_records, probe_scope(
            sft, profile=arm.endswith(("-profile", "-allgather")),
            save_math_projection="-save-math-projection" in arm,
            replay_projection_rows=replay_rows,
            ddp_bucket_mib=ddp_mib,
            route_overlap=arm.endswith("-route-overlap"),
            retain_math_fla=arm.endswith("-and-fla"),
            precompute_math_width=arm.endswith("-and-width"),
            sparse_kl=SPARSE_KL_MODES.get(arm),
            compact_ce="-compact-ce" in arm,
            compact_ce_audit="-compact-ce" in arm and arm.endswith("-audit"),
            compact_ce_gold_fma="-compact-ce-gold-fma" in arm,
            trace_gemm_update=int(os.environ.get("SKIPLLM_TRACE_GEMM_UPDATE", 0)) or None) as stats):
        sft.main()
    if timings:
        out = Path(sys.argv[sys.argv.index("--out") + 1])
        rank = int(os.environ["RANK"])
        write_json(out / f"optimizer-rank{rank}.json", {"rank": rank, "seconds": timings})
        if stats["phases"] or stats["saved_projection_calls"] or stats["precomputed_math_widths"] or stats.get("gemms"):
            write_json(out / f"sft-probe-rank{rank}.json", stats)
        if sync_records:
            write_json(out / f"zero-sync-rank{rank}.json", sync_records)
        if crossover_records is not None:
            if len(crossover_records) != len(timings):
                raise RuntimeError("Crossover coverage differed from the local optimizer timing")
            write_json(out / f"adam-crossover-rank{rank}.json", crossover_records)
        if tail_stats is not None:
            write_json(out / f"tail-probe-rank{rank}.json", tail_stats)
        if clip_records is not None:
            write_json(out / f"shard-clip-rank{rank}.json", clip_records)


def train(arm, out, data, settings):
    optimizer, threshold = ARMS[arm]
    launch = json.loads((STOCK / "dp8-stable/launch.json").read_text())
    argv = launch["argv"]
    args = argv[argv.index("worker"):]
    overrides = {"--out": str(out), "--data": str(data), "--max-steps": str(settings.steps),
                 "--benchmark-warmup": str(settings.warmup), "--layer-checkpoint-threshold": str(threshold)}
    for flag, value in overrides.items():
        args[args.index(flag) + 1] = value
    if settings.accumulation != 1:
        math = args.index("--math-micro-per-step") + 1
        args[math] = str(int(args[math]) * settings.accumulation)
        args.extend(("--replay-micro-per-step", str(settings.accumulation)))
    if arm.endswith("-chunk256"):
        args[args.index("--chunk") + 1] = "256"
    if settings.audit_final_state or arm in TAIL_MODES or arm in MATH_PADDING or arm in SPARSE_KL_MODES or arm in ADAM_CROSSOVER:
        args.extend(("--benchmark-eval", "--eval-batch", "1"))
    if arm in TAIL_MODES:
        args.extend(("--online-tail-mode", TAIL_MODES[arm]))
    if arm in MATH_PADDING:
        args.extend(("--math-pad-to-multiple", str(MATH_PADDING[arm])))
    gemm_table = settings.traced_gemm_table if arm.endswith("-traced-gemm") else settings.gemm_table
    if gemm_table is not None:
        args.extend(("--gemm-table", str(gemm_table.resolve(strict=True))))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--nproc-per-node=4", str(HERE / "probe.py"), *args]
    env = {key: value for key, value in os.environ.items() if key not in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")}
    env.update(PYTHONPATH=os.pathsep.join((str(STOCK / "code"), str(HERE), str(HERE.parents[3]), launch["pythonpath"])),
               ROCR_VISIBLE_DEVICES=",".join(map(str, HIP_DEVICES)), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               PYTHONFAULTHANDLER="1",
               PYTORCH_CUDA_ALLOC_CONF=launch["allocator"], SKIPLLM_PROBE_OPTIMIZER=optimizer,
               SKIPLLM_PROBE_ARM=arm,
               SKIPLLM_ADAM_THREADS=str(settings.adam_threads), SKIPLLM_RESIDENT_GIB=str(settings.resident_gib),
               SKIPLLM_PINNED_STATES=str(int(settings.pinned_states)),
               SKIPLLM_TRACE_GEMM_UPDATE=str(settings.trace_gemm_update or 0),
               SKIPLLM_AUDIT_FINAL_STATE=str(int(settings.audit_final_state)),
               SKIPLLM_AUDIT_TAIL_ROUTES=str(int(settings.audit_tail_routes)))
    out.mkdir()
    write_json(out / "launch.json", {"argv": command, "hip": HIP_DEVICES, "optimizer": optimizer,
                                    "adam_threads": settings.adam_threads, "arm": arm, "accumulation": settings.accumulation,
                                    "resident_gib": settings.resident_gib if optimizer.startswith("gpu-tiled") else None,
                                    "pinned_states": settings.pinned_states,
                                    "trace_gemm_update": settings.trace_gemm_update,
                                    "audit_tail_routes": settings.audit_tail_routes,
                                    "audit_final_state": settings.audit_final_state,
                                    "environment": {key: env[key] for key in ("PYTHONPATH", "PYTORCH_CUDA_ALLOC_CONF")},
                                    "data_manifest_sha256": launch["data_manifest_sha256"]})
    with (out / "train.log").open("w", buffering=1) as log:
        return subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode


def main():
    if sys.argv[1:2] == ["worker"]:
        worker()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--adam-threads", type=int, default=8)
    parser.add_argument("--accumulation", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resident-gib", type=float, default=9)
    parser.add_argument("--pinned-states", action="store_true")
    parser.add_argument("--audit-tail-routes", action="store_true")
    parser.add_argument("--audit-final-state", action="store_true")
    parser.add_argument("--trace-gemm-update", type=int)
    parser.add_argument("--gemm-table", type=Path)
    parser.add_argument("--traced-gemm-table", type=Path)
    args = parser.parse_args()
    if not 0 <= args.warmup < args.steps or not 1 <= args.adam_threads <= 16 or not 0 <= args.resident_gib <= 26:
        parser.error("Invalid probe duration, CPU optimizer thread count, or GPU optimizer state budget")
    if args.trace_gemm_update is not None and not 1 <= args.trace_gemm_update <= args.steps:
        parser.error("--trace-gemm-update must identify an update within the run")
    if any(arm.endswith("-traced-gemm") for arm in args.arms) and args.traced_gemm_table is None:
        parser.error("The traced GEMM arm requires --traced-gemm-table")
    if any(arm in ADAM_CROSSOVER for arm in args.arms) and (args.warmup < 1 or (args.steps - args.warmup) % 3):
        parser.error("AdamW crossover requires warmup and a multiple of three timed updates")
    if args.pinned_states and any(not ARMS[arm][0].startswith("gpu-tiled") for arm in args.arms):
        parser.error("--pinned-states requires a tiled GPU optimizer arm")
    if not args.pinned_states and any(ARMS[arm][0] == "gpu-tiled-pipeline" for arm in args.arms):
        parser.error("GPU pipelining requires --pinned-states")
    args.out.mkdir(parents=True, exist_ok=False)
    lease_group = importlib.import_module("run-diamondhill").lease_group
    results = []
    with lease_group(HIP_DEVICES):
        for idx, arm in enumerate(args.arms, 1):
            print(f"Running {arm} on HIP {HIP_DEVICES}", flush=True)
            out = args.out / f"{idx:02d}-{arm}"
            rc = train(arm, out, STOCK / "tokenized", args)
            results.append({"arm": arm, "exit": rc, "path": out.name})
            write_json(args.out / "progress.json", results)
    if any(result["exit"] != 0 for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

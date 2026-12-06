"""Run or audit two opposite-order FineWeb pairs on one DiamondHill GCD."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess


WORKDIR = Path("/media/PM4500/skipllm/diamondhill-perf")
RUNS = Path("runs/parity-packed-gqa-forward")
GPU_PAIRS = {"0": (2, 3), "2": (0, 1), "4": (6, 7), "6": (4, 5)}
DESIGN_KEYS = ("compatible", "steps", "stable", "batch_tokens", "parameters", "pytorch", "device")
HASH_KEYS = ("before_sha256", "gradient_sha256", "after_sha256", "moment_sha256")
TIME_KEYS = {"seconds", "active_seconds", "tps"}
DISPATCH_KEYS = ("gate_up_dispatches", "fused_query_delta_dispatches", "scheduled_query_delta_dispatches",
                 "persistent_kv_b48_calls", "ffn_deferred_gemms", "ffn_buffers_isolated", "ffn_deferred_down_only",
                 "fused_vocab_rows", "column_vocab_projections", "column_vocab_refreshes", "vector_swiglu_batches",
                 "ffn_weight_gemms_at_attention", "ffn_input_stream_priority", "ffn_weight_stream_priority",
                 "ffn_weight_queue_depth", "ffn_input_before_wait", "ffn_gate_up_weight_solution",
                 "ffn_gate_up_weight_calls", "ffn_partial_storage_bytes", "ffn_forward_reuse_graphs",
                 "ffn_backward_reuse_graphs", "ffn_backward_guarded_buffers", "ffn_uses_shared_side_stream",
                 "wide_swiglu_tile", "reciprocal_swiglu",
                 "residual_boundary_mode", "residual_deferred_blocks",
                 "vocab_stage_refreshes", "vocab_stage_uses", "vocab_logits_allocations", "vocab_unit_scale_checks",
                 "mixed_gate_up_adds", "mixed_vocab_adds",
                 "vocab_deferred_weight_gemms", "vocab_deferred_weight_joins", "vocab_early_deep_slabs",
                 "reader_kv_mode", "reader_kv_dispatches", "reader_kv_completed_banks", "reader_kv_prequery_events",
                 "reader_kv_shared_stream_requests", "reader_kv_writer_waits", "reader_kv_side_dispatches",
                 "reader_kv_side_to_main")


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def artifact(path):
    design = read(path / "design.json")
    done = read(path / "done.json")
    audit = read(path / "audit.json")
    curve = records(path / "curve.jsonl")
    dev = records(path / "dev.jsonl")
    steps = done["step"]
    tokens = design["batch_tokens"]
    if (design["steps"] != steps or len(curve) != steps or not dev or dev[-1]["step"] != steps
            or done["tokens"] != steps * tokens or not 0 < done["timed_steps"] <= steps):
        raise ValueError(f"Incomplete training or evaluation records in {path}")
    for step, row in enumerate(curve, start=1):
        if row["step"] != step or row["tokens"] != step * tokens or not row["seconds"] > 0:
            raise ValueError(f"Invalid update {step} in {path}")
    seconds = sum(row["seconds"] for row in curve[-done["timed_steps"]:])
    if (not math.isclose(seconds, done["timed_seconds"], rel_tol=1e-8)
            or not math.isclose(tokens * done["timed_steps"] / seconds, done["steady_tps"], rel_tol=1e-8)):
        raise ValueError(f"Timed train updates disagree with done.json in {path}")
    if not 1 <= audit["step"] <= steps or any(not re.fullmatch(r"[0-9a-f]{64}", audit[k]) for k in HASH_KEYS):
        raise ValueError(f"Missing complete update fingerprints in {path}")
    trace = {}
    for line in (path / "step.log").read_text().splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            trace.update((key, row[key]) for key in DISPATCH_KEYS if key in row)
    device_path = path / "timing-device.json"
    identity = read(device_path) if device_path.exists() else None
    return dict(path=str(path), design={key: design[key] for key in DESIGN_KEYS}, done=done, audit=audit,
                training=[{k: v for k, v in row.items() if k not in TIME_KEYS} for row in curve],
                dev=dev, trace=trace, identity=identity)


def compare(control, candidate):
    paths = f"{control['path']} / {candidate['path']}"
    if control["design"] != candidate["design"]:
        raise ValueError(f"Workload or runtime mismatch in {paths}")
    if control["identity"] != candidate["identity"]:
        raise ValueError(f"Device or checkout mismatch in {paths}")
    initial = control["audit"]
    later = candidate["audit"]
    if initial["step"] != later["step"] or initial["before_sha256"] != later["before_sha256"]:
        raise ValueError(f"Models differ at the start of the audited update in {paths}")
    first, second = control["done"], candidate["done"]
    if first["timed_steps"] != second["timed_steps"]:
        raise ValueError(f"Timing windows differ in {paths}")
    fingerprints = {key: initial[key] == later[key] for key in HASH_KEYS}
    training = control["training"] == candidate["training"]
    evaluation = control["dev"] == candidate["dev"]
    return dict(control=control["path"], candidate=candidate["path"],
                audited_update=initial["step"], fingerprints=fingerprints,
                training_equal=training, evaluation_equal=evaluation,
                exact=all(fingerprints.values()) and training and evaluation,
                timed_steps=second["timed_steps"],
                tps=[first["steady_tps"], second["steady_tps"]],
                speedup_pct=100 * (second["steady_tps"] / first["steady_tps"] - 1),
                peak_allocated_gib=[first["max_allocated_gib"], second["max_allocated_gib"]],
                candidate_dispatches=candidate["trace"])


def expected_calls(design, micro_sizes):
    fixture = design["compatible"]
    per_rank, micro = fixture["batch_rows"], fixture["micro"]
    full, tail = divmod(per_rank, micro)
    sizes = Counter({str(micro): full})
    if tail:
        sizes[str(tail)] += 1
    shape = fixture["shape"]
    blocks = shape["layers"] + shape["keep_tail"]
    return {size: sizes[size] * blocks * design["steps"] for size in micro_sizes if size in sizes}


def verify_dispatch(candidate, mode):
    trace = candidate["trace"]
    design = candidate["design"]
    full = expected_calls(design, ("32", "48"))
    context = design["compatible"]["shape"]["max_seq"]
    gate = {str(int(batch) * context): count for batch, count in full.items()}
    if mode in {"native-aot-paired-gate-up", "native-aot-paired-gate-up-32", "native-aot-opaque-gate-up"}:
        expected = {"gate_up_dispatches": gate}
    elif mode == "native-aot-paired-gate-up-delta":
        expected = {"gate_up_dispatches": gate, "fused_query_delta_dispatches": full}
    elif mode == "native-aot-query-delta":
        expected = {"fused_query_delta_dispatches": full}
    elif mode == "native-aot-query-delta-scheduled":
        expected = {"scheduled_query_delta_dispatches": full}
    elif mode == "native-aot-kv-persistent":
        expected = {"persistent_kv_b48_calls": full.get("48")}
    elif mode in {"native-aot-deferred-ffn-grad", "native-aot-deferred-down-grad",
                  "native-aot-deferred-exact-stack", "native-aot-deferred-attention-grad",
                  "native-aot-deferred-depth4-grad",
                  "native-aot-deferred-priority-main-grad", "native-aot-deferred-priority-weight-grad"}:
        shape = design["compatible"]["shape"]
        batches = sum(full.values()) // (shape["layers"] + shape["keep_tail"])
        projections = 1 if mode == "native-aot-deferred-down-grad" else 2
        expected = {"ffn_deferred_gemms": projections * (shape["layers"] - shape["keep_tail"]) * batches,
                    "ffn_buffers_isolated": True}
        if projections == 1:
            expected["ffn_deferred_down_only"] = True
        if mode == "native-aot-deferred-exact-stack":
            chunks = 2 * design["batch_tokens"] * design["steps"] // 16384
            expected.update(fused_vocab_rows={"8192": 0, "16384": chunks}, column_vocab_projections=chunks,
                            column_vocab_refreshes=design["steps"], vector_swiglu_batches=full)
        if mode == "native-aot-deferred-attention-grad" and not trace.get("ffn_weight_gemms_at_attention"):
            raise ValueError(f"No FFN GEMMs were submitted at an attention boundary in {candidate['path']}")
        if mode == "native-aot-deferred-priority-main-grad":
            expected["ffn_input_stream_priority"] = -1
        if mode == "native-aot-deferred-priority-weight-grad":
            expected["ffn_weight_stream_priority"] = -1
        if mode == "native-aot-deferred-depth4-grad":
            expected["ffn_weight_queue_depth"] = 4
    elif mode.startswith("native-aot-reader-kv-"):
        shape = design["compatible"]["shape"]
        batches = sum(full.values()) // (shape["layers"] + shape["keep_tail"])
        kv_mode = mode.removeprefix("native-aot-reader-kv-")
        for suffix in ("-swiglu", "-reciprocal", "-early", "-input-first", "-dw670",
                       "-residual-separate", "-residual-merged", "-reuse-partial", "-vocab-staged",
                       "-vocab-unit-scale", "-vocab-staged-unit-scale", "-vocab-ce4", "-forward-reuse",
                       "-vocab-ce4-staged-unit-scale", "-vocab-ce4-mixed-gradient", "-guarded-reuse", "-common-stream",
                       "-vocab-ce4-defer-weight1", "-vocab-ce4-defer-weight2", "-vocab-ce4-deep-first",
                       "-vocab-ce4-writer-wait", "-vocab-ce4-side-first6", "-vocab-ce4-side-middle14"):
            kv_mode = kv_mode.removesuffix(suffix)
        calls = (shape["layers"] - shape["split"] + shape["keep_tail"]) * batches
        expected = dict(reader_kv_mode=kv_mode, reader_kv_completed_banks=batches, reader_kv_dispatches=calls)
        if mode.endswith("-swiglu"):
            expected.update(wide_swiglu_tile=True, vector_swiglu_batches=full)
        elif mode.endswith("-reciprocal"):
            expected.update(reciprocal_swiglu=True, vector_swiglu_batches=full)
        elif mode.endswith("-early"):
            expected["reader_kv_prequery_events"] = calls
        elif mode.endswith(("-side-first6", "-side-middle14")):
            count = 6 if mode.endswith("-side-first6") else 14
            expected.update(reader_kv_side_dispatches=count * batches, reader_kv_side_to_main=batches)
        elif mode.endswith("-common-stream"):
            expected.update(ffn_uses_shared_side_stream=True, reader_kv_shared_stream_requests=1,
                            ffn_deferred_gemms=2 * (shape["layers"] - shape["keep_tail"]) * batches)
        elif mode.endswith("-input-first"):
            expected["ffn_input_before_wait"] = True
        elif mode.endswith("-dw670"):
            layers, tail = shape["layers"], shape["keep_tail"]
            weight_calls = full["48"] * (layers - tail) // (layers + tail)
            expected.update(ffn_gate_up_weight_solution=670, ffn_gate_up_weight_calls=weight_calls)
        elif mode.endswith("-residual-merged"):
            expected.update(residual_boundary_mode="merged", residual_deferred_blocks=shape["layers"] - 2)
        elif mode.endswith("-reuse-partial"):
            expected["ffn_partial_storage_bytes"] = 4 * shape["ffn_hidden"] * shape["width"]
        elif mode.endswith(("-forward-reuse", "-guarded-reuse")):
            backward = mode.endswith("-guarded-reuse")
            graph_key = "ffn_backward_reuse_graphs" if backward else "ffn_forward_reuse_graphs"
            graphs = trace.get(graph_key) or {}
            if not (graphs.get("forward") and graphs.get("backward")):
                raise ValueError(f"Missing forward or backward compilation in {candidate['path']}")
            if backward and not trace.get("ffn_backward_guarded_buffers"):
                raise ValueError(f"No opaque operator storage was protected in {candidate['path']}")
        elif mode.endswith(("-vocab-staged", "-vocab-staged-unit-scale", "-vocab-ce4-staged-unit-scale")):
            expected.update(vocab_stage_refreshes=design["steps"], vocab_stage_uses=2 * batches,
                            vocab_logits_allocations=1)
            if mode.endswith("-unit-scale"):
                expected["vocab_unit_scale_checks"] = batches
        elif mode.endswith("-vocab-unit-scale"):
            expected["vocab_unit_scale_checks"] = batches
        if mode.endswith(("-vocab-ce4", "-vocab-ce4-staged-unit-scale", "-vocab-ce4-mixed-gradient",
                          "-vocab-ce4-defer-weight1", "-vocab-ce4-defer-weight2", "-vocab-ce4-deep-first",
                          "-vocab-ce4-writer-wait")):
            chunks = 2 * design["batch_tokens"] * design["steps"] // 16384
            expected["fused_vocab_rows"] = {"8192": 0, "16384": chunks}
            if mode.endswith("-mixed-gradient"):
                expected.update(mixed_gate_up_adds=(batches - design["steps"]) * (shape["layers"] - shape["keep_tail"]),
                                mixed_vocab_adds=chunks - batches)
            elif "-defer-weight" in mode:
                expected.update(vocab_deferred_weight_gemms=batches * int(mode[-1]),
                                vocab_deferred_weight_joins=batches)
            elif mode.endswith("-deep-first"):
                expected["vocab_early_deep_slabs"] = batches
            elif mode.endswith("-writer-wait"):
                expected["reader_kv_writer_waits"] = batches
    else:
        return
    if any(not count or trace.get(key) != count for key, count in expected.items()):
        raise ValueError(f"Unexpected {mode} dispatches in {candidate['path']}: {trace}")


def report(paths, mode=None):
    arms = [artifact(path) for path in paths]
    repeats = None
    if len(arms) == 2:
        pairs = [(arms[0], arms[1])]
    elif len(arms) == 4:
        if len({arm["path"] for arm in arms}) != 4:
            raise ValueError("The ABBA report requires four independently run arms")
        repeats = {"control": compare(arms[0], arms[3]), "candidate": compare(arms[1], arms[2])}
        pairs = [(arms[0], arms[1]), (arms[3], arms[2])]
    else:
        raise ValueError("Supply AB or ABBA runs in their execution order")
    if mode is not None:
        for _, candidate in pairs:
            verify_dispatch(candidate, mode)
    result = [compare(control, candidate) for control, candidate in pairs]
    result_exact = all(pair["exact"] for pair in result)
    return dict(device=arms[0]["identity"], design=arms[0]["design"], pairs=result, repeats=repeats,
                exact_in_all_pairs=result_exact and (repeats is None or all(pair["exact"] for pair in repeats.values())),
                faster_in_all_pairs=all(pair["speedup_pct"] > 0 for pair in result))


def device_identity(hip):
    # The system amd-smi launcher imports its own sibling amdsmi_init module.
    smi_env = {key: value for key, value in os.environ.items() if key not in {"PYTHONSAFEPATH", "PYTHONPATH"}}
    devices = json.loads(subprocess.check_output(["amd-smi", "list", "--json"], env=smi_env, text=True))
    gpus = {gpu["gpu"]: gpu["uuid"] for gpu in devices}
    return {"host": os.uname().nodename, "hip": int(hip), "oam_uuids": [gpus[slot] for slot in GPU_PAIRS[hip]]}


def overlay_identity(paths):
    return {str(path): {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                        for file in sorted(path.glob("*.py"))} for path in paths}


def run(args):
    environment = dict(os.environ)
    if environment.get("TRACE_NATIVE_DIR"):
        raise ValueError("Use unprofiled steps for the timed comparison")
    runner = args.runner.read_bytes()
    overlay = tuple(Path(path).resolve() for path in environment.get("NATIVE_QUERY_STACK", "").split(":") if path)
    overlay_sources = overlay_identity(overlay)
    device = device_identity(args.hip)
    identity = {**device, "runner_sha256": hashlib.sha256(runner).hexdigest(), "overlay": overlay_sources}
    paths = []
    for index, mode in enumerate((args.control, args.candidate, args.candidate, args.control), start=1):
        prefix = f"{args.label}-{index}"
        output = WORKDIR / RUNS / f"{prefix}-{args.steps}-{args.seed}-hip{args.hip}-{mode}"
        if output.exists():
            if not args.resume:
                raise FileExistsError(output)
            if artifact(output)["identity"] != identity:
                raise ValueError(f"The finished arm used a different device, runner, or overlay in {output}")
        else:
            subprocess.run(["bash", "-s", "--", args.hip, mode], input=runner, check=True,
                           env={**environment, "RUN_PREFIX": prefix, "STEPS": str(args.steps), "SEED": str(args.seed),
                                "WARMUP": str(args.warmup), "MICRO_BATCH": "48"})
            if device_identity(args.hip) != device or overlay_identity(overlay) != overlay_sources:
                raise RuntimeError("The selected OAM or probe sources changed during the run")
            (output / "timing-device.json").write_text(json.dumps(identity, indent=2) + "\n")
        paths.append(output)
        if len(paths) == 2:
            pair = report(paths, args.candidate)
            print(json.dumps(pair["pairs"][0], allow_nan=False), flush=True)
            if not pair["exact_in_all_pairs"]:
                return pair
    return report(paths, args.candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("paths", type=Path, nargs="+")
    audit.add_argument("--candidate")
    audit.add_argument("--out", type=Path, required=True)
    live = sub.add_parser("run")
    live.add_argument("--hip", choices=GPU_PAIRS, required=True)
    live.add_argument("--steps", default=8, type=int)
    live.add_argument("--seed", default=379, type=int)
    live.add_argument("--warmup", default=3, type=int)
    live.add_argument("--label", required=True)
    live.add_argument("--runner", type=Path, default=Path(__file__).with_name("train.sh"))
    live.add_argument("--control", default="native-aot-shared-query")
    live.add_argument("--candidate", required=True)
    live.add_argument("--out", type=Path, required=True)
    live.add_argument("--resume", action="store_true", help="Reuse verified complete arms from a stopped runner")
    args = parser.parse_args()
    if args.command == "run" and not (0 < args.warmup < args.steps <= 32
                                       and re.fullmatch(r"[a-zA-Z0-9_-]+", args.label)):
        parser.error("Use a unique label, with 1–32 updates and a shorter positive warmup")
    result = report(args.paths, args.candidate) if args.command == "audit" else run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.out)


if __name__ == "__main__":
    main()

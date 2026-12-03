"""Reconcile whole-step tests of the native packed vocabulary entry point."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HASHES = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
METRICS = ("deep_ce", "short_ce", "router_bce", "grad_norm")


def load(path, file):
    return json.loads((path / file).read_text())


def lines(path, file):
    return [json.loads(line) for line in (path / file).read_text().splitlines()]


def compare(control, native):
    design = load(native, "design.json")
    assert design.pop("packed_vocab_gradient_abi") == 1
    assert design == load(control, "design.json")
    baseline_done, native_done = (load(path, "done.json") for path in (control, native))
    baseline_audit, native_audit = (load(path, "audit.json") for path in (control, native))
    assert baseline_audit["world"] == native_audit["world"] == design["compatible"]["world"]
    assert baseline_audit["step"] == native_audit["step"] == 1
    assert baseline_done["tokens"] == native_done["tokens"]
    assert baseline_done["timed_steps"] == native_done["timed_steps"]
    baseline_curve, native_curve = (lines(path, "curve.jsonl") for path in (control, native))
    baseline_dev, native_dev = (lines(path, "dev.jsonl") for path in (control, native))
    assert len(baseline_curve) == len(native_curve) == native_done["step"]
    assert len(baseline_dev) == len(native_dev)
    assert all(all(a[k] == b[k] for k in ("step", "tokens", "lr", "short_weight"))
               for a, b in zip(baseline_curve, native_curve))
    return {
        "tokens_per_update": design["batch_tokens"],
        "steps": native_done["step"],
        "timed_steps": native_done["timed_steps"],
        "baseline_tps": baseline_done["steady_tps"],
        "native_tps": native_done["steady_tps"],
        "relative_speed_gain": native_done["steady_tps"] / baseline_done["steady_tps"] - 1,
        "baseline_peak_allocated_gib": baseline_done["max_allocated_gib"],
        "native_peak_allocated_gib": native_done["max_allocated_gib"],
        "first_update_exact": {key: baseline_audit[key] == native_audit[key] for key in HASHES},
        "training_max_abs_delta": {
            key: max(abs(a[key] - b[key]) for a, b in zip(baseline_curve, native_curve)) for key in METRICS
        },
        "identical_dev": baseline_dev == native_dev,
        "dev_deltas": [
            {key: b[key] - a[key] for key in a if isinstance(a[key], float)}
            for a, b in zip(baseline_dev, native_dev)
        ],
    }


if __name__ == "__main__":
    runs = {}
    for name in ("dp1-hip6", "dp2-hip4"):
        native, control = (ROOT / f"{mode}-{name}" for mode in ("native", "baseline"))
        if all((path / "done.json").is_file() for path in (native, control)):
            runs[name] = compare(control, native)
    for seed, hip in ((211, 2), (379, 6)):
        native = ROOT / f"native-dp1-hip{hip}-{seed}-32"
        control = ROOT.parent / "parity-packed-vocab-ce" / f"baseline-{seed}-{hip}-32"
        if all((path / "done.json").is_file() for path in (native, control)):
            runs[f"dp1-hip{hip}-{seed}-32"] = compare(control, native)
    output = json.dumps(runs, indent=2) + "\n"
    (ROOT / "summary.json").write_text(output)
    print(output, end="")

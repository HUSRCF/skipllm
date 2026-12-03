"""Pair packed vocabulary kernel training runs on the same DiamondHill GCD."""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HASHES = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
METRICS = ("deep_ce", "short_ce", "router_bce", "grad_norm")
DEV = ("deep_bpb", "short_bpb", "threshold0_bpb", "threshold0_deep_rate")


def load_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def relative_l2(values, reference):
    assert len(values) == len(reference)
    return math.sqrt(math.fsum((x - y)**2 for x, y in zip(values, reference))
                     / math.fsum(y**2 for y in reference))


def paired_run(control, candidate):
    baseline, packed = (json.loads((path / "done.json").read_text()) for path in (control, candidate))
    assert packed["step"] == baseline["step"] and packed["timed_steps"] == baseline["timed_steps"]
    assert packed["tokens"] == baseline["tokens"]
    assert (control / "design.json").read_text() == (candidate / "design.json").read_text()
    audits = [json.loads((path / "audit.json").read_text()) for path in (control, candidate)]
    assert all(a["step"] == 1 and a["world"] == 1 for a in audits)
    assert audits[0]["before_sha256"] == audits[1]["before_sha256"]
    training_a, training_b = (load_lines(path / "curve.jsonl") for path in (control, candidate))
    dev_a, dev_b = (load_lines(path / "dev.jsonl") for path in (control, candidate))
    assert len(training_a) == len(training_b) == packed["step"] and len(dev_a) == len(dev_b)
    assert all(all(x[k] == y[k] for k in ("step", "tokens", "lr", "short_weight"))
               for x, y in zip(training_a, training_b))
    assert all(all(x[k] == y[k] for k in ("step", "tokens", "bytes"))
               for x, y in zip(dev_a, dev_b))
    return {
        "baseline_tps": baseline["steady_tps"],
        "packed_tps": packed["steady_tps"],
        "relative_speed_gain": packed["steady_tps"] / baseline["steady_tps"] - 1,
        "baseline_peak_allocated_gib": baseline["max_allocated_gib"],
        "packed_peak_allocated_gib": packed["max_allocated_gib"],
        "timed_steps": packed["timed_steps"],
        "first_update_exact": {key: audits[0][key] == audits[1][key] for key in HASHES},
        "first_gradient_sample_relative_l2": relative_l2(audits[1]["gradient_sample"],
                                                         audits[0]["gradient_sample"]),
        "training_max_abs_delta": {
            key: max(abs(x[key] - y[key]) for x, y in zip(training_a, training_b)) for key in METRICS
        },
        "final_dev_baseline": dev_a[-1],
        "final_dev_packed": dev_b[-1],
        "final_dev_delta": {key: dev_b[-1][key] - dev_a[-1][key] for key in DEV},
    }


if __name__ == "__main__":
    report = {}
    for mode, control_mode, key in (("packed", "baseline", "fineweb_pairs"),
                                    ("online", "baseline", "online_controls"),
                                    ("exact", "baseline", "exact_gradient_controls"),
                                    ("packed-overlap", "packed", "overlap_controls")):
        runs = {}
        for candidate in sorted(ROOT.glob(f"{mode}-*/done.json")):
            folder = candidate.parent
            name = folder.name.removeprefix(f"{mode}-")
            control = ROOT / f"{control_mode}-{name}"
            if (control / "done.json").is_file():
                runs[name] = paired_run(control, folder)
        if runs:
            report[key] = runs
    output = json.dumps(report, indent=2) + "\n"
    (ROOT / "summary.json").write_text(output)
    print(output, end="")

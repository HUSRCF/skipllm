"""Check the blended BF16 kernel's scans and true 9B DP4 training replay."""

import importlib.util
from itertools import product
import json
from pathlib import Path
import sys


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_text())


def scan(root):
    assert (root / "overall-preflight").read_text().strip() == "0"
    parts = [read(root / f"part-{rank}.json") for rank in range(4)]
    configs = [(part, trial) for part in parts for trial in part["configs"]]
    comparable = [(part, trial) for part, trial in configs
                  if "parity" in trial and trial["parity"]["bits_different"] == 0]
    part, selected = min(comparable, key=lambda pair: pair[1]["timing"]["median_ms"])
    baseline = part["separate"]["median_ms"]
    return dict(count=len(configs), exact_count=len(comparable), best=selected, paired_baseline_ms=baseline,
                weight_gemm_ms=part["gemm"]["median_ms"], add_ms=part["accumulate"]["median_ms"],
                speedup=baseline / selected["timing"]["median_ms"], device=part["part"])


def training(root, config):
    helper = import_file("reader", root.parent / "ao/summarize.py")
    phases = import_file("phases", root.parent / "ar/summarize.py")
    path = root / "train-v2"
    assert (path / "overall-ordered-replay").read_text().strip() == "0"
    before, before_exact = helper.load_arm(root.parent / "at", "reference", 0, verify_writer=False)
    assert before_exact["config"].pop("checkpoint_group_size") == 1
    reference, expected = helper.load_arm(path, "reference", 0, verify_writer=False)
    assert expected["config"].pop("ordered_vocab_gradient") is None
    assert expected == before_exact
    candidate, actual = helper.load_arm(path, "fused-ordered", 0, verify_writer=False)
    assert actual["config"].pop("ordered_vocab_gradient") == config
    assert actual["config"] == expected["config"]
    assert all(actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
               for key in ("input_tokens", "supervised_tokens"))
    candidate["same_metrics"] = expected["metrics"] == actual["metrics"]
    candidate["same_validation"] = expected["validation"] == actual["validation"]
    candidate["same_full_weights"] = expected["workload_and_weights"] == actual["workload_and_weights"]
    world = actual["config"]["world"]
    for arm, results in (("fused-ordered", candidate), ("reference", reference)):
        results["median_stage_ms"] = phases.stage_times(path / arm, world, range(3, 7))
    counts = [read(path / "fused-ordered" / f"benchmark-ordered-head-rank-{rank}.json")
              for rank in range(world)]
    for rank in counts:
        assert [(row["step"], row["microbatch"], row["chunks"]) for row in rank] == [
            (step, microbatch, 96) for step, microbatch in product(range(3, 7), range(2))
        ]
    candidate["verified_fused_accumulations_per_rank_per_step"] = sum(
        row["chunks"] - 1 for row in counts[0]) // 4
    earlier, now = (arm["benchmark"]["seconds"] for arm in (before, reference))
    measured = candidate["benchmark"]["seconds"]
    candidate["speed_vs_reference_mean"] = (earlier + now) / 2 / measured
    candidate["speed_vs_current_reference"] = now / measured
    candidate["speed_vs_faster_reference"] = min(earlier, now) / measured
    return dict(previous_reference=before, reference=reference, candidate=candidate)


def main():
    root = Path(sys.argv[1])
    default = scan(root)
    wide = scan(root / "wide")
    cpu = read(root / "cpu-order.json")
    assert default["exact_count"] == default["count"] == 12
    assert wide["exact_count"] == wide["count"] == 20
    assert cpu["bitwise_equal"]
    paired = training(root, wide["best"]["config"])
    (root / "summary.json").write_text(json.dumps(dict(initial=default, wide=wide, cpu=cpu, paired=paired),
                                                       indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

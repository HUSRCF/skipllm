"""Validate the normal SFT entry point with and without replay-gradient fusion."""

import importlib.util
from itertools import product
import json
from pathlib import Path
import sys


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    root = Path(sys.argv[1])
    reader = load_module("bench_reader", root.parent / "ao/summarize.py")
    phase = load_module("stages", root.parent / "ar/summarize.py")
    assert (root / "overall-vocab-cli").read_text().strip() == "0"
    fusion, actual = reader.load_arm(root, "fused-cli", 0, verify_writer=False)
    baseline, expected = reader.load_arm(root, "reference", 0, verify_writer=False)
    assert actual["config"].pop("fused_replay_vocab_gradient") is True
    assert expected["config"] == actual["config"]
    assert "fused_replay_vocab_gradient" not in expected["config"]
    assert expected["config"]["router_mask_warmup_steps"] == 1
    fusion["same_metrics"] = actual["metrics"] == expected["metrics"]
    fusion["same_validation"] = actual["validation"] == expected["validation"]
    fusion["same_full_weights"] = actual["workload_and_weights"] == expected["workload_and_weights"]
    assert all(actual["workload_and_weights"][key] == expected["workload_and_weights"][key]
               for key in ("input_tokens", "supervised_tokens"))
    assert all(fusion[k] for k in ("same_metrics", "same_validation", "same_full_weights"))
    ranks = actual["config"]["world"]
    for name, arm in (("fused-cli", fusion), ("reference", baseline)):
        arm["median_stage_ms"] = phase.stage_times(root / name, ranks, range(3, 7))
    expected_counts = [dict(step=step, microbatch=micro, fused_calls=95)
                       for step, micro in product(range(2, 7), range(2))]
    for rank in range(ranks):
        counts = reader.read(root / "fused-cli" / f"benchmark-fused-replay-rank-{rank}.json")
        assert counts == expected_counts
    fusion["fused_calls_per_rank_per_active_step"] = 2 * 95
    fusion["warmup_step_without_fusion"] = 1
    fusion["speed_vs_reference"] = baseline["benchmark"]["seconds"] / fusion["benchmark"]["seconds"]
    cpu = reader.read(root / "cpu-cli.json")
    assert cpu["cpu_output_input_and_weight_gradients_exact"] and cpu["no_rocm_flag_fails_before_reservation"]
    (root / "summary.json").write_text(json.dumps(dict(fused=fusion, baseline=baseline, cpu=cpu),
                                                  indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

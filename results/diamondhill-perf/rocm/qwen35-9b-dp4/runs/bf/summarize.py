"""Verify the final production source after restoring the single-kernel schedule."""

import importlib.util
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def main():
    root = Path(__file__).resolve().parent
    assert (root / "overall-kernels").read_text().strip() == "0"
    assert (root / "overall-final-sft").read_text().strip() == "0"
    cases = read(root / "cpu-order.json")
    assert [row["chunks"] for row in cases] == list(range(1, 10)) and all(row["exact"] for row in cases)
    tests = [read(root / f"single-audit-{rank}.json") for rank in range(4)]
    assert all(row["rank"] == rank and row["exact"] and row["elements"] == 248_320 * 4096
               for rank, row in enumerate(tests))
    keys = ("prior_ms", "current_ms", "pair_prototype_ms", "pair_current_ms")
    timings = {key: median(row[key] for row in tests) for key in keys}
    spec = importlib.util.spec_from_file_location("production_summary", root.parent / "be/summarize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference, control = module.load(root.parent / "be", "reference", False)
    first_pair, first_values = module.load(root.parent / "be", "paired", True)
    final, values = module.load(root, "final", True)
    assert values == control == first_values
    summary = dict(
        kernels=timings, bitwise_equal=True, final=final, prior_pair=first_pair, prior_reference=reference,
        throughput_ratio_to_previous_reference=reference["benchmark"]["seconds"] / final["benchmark"]["seconds"],
    )
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

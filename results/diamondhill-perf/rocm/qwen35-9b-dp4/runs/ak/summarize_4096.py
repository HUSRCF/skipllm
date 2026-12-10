"""Audit the completed 4096-token updates and any optimizer-budget fallbacks."""

import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "aj"))
from summarize import arm_results, read


def main():
    root = Path(sys.argv[1])
    plan = read(root / "math-shape-plan.json")
    assert set(plan) == {"4096", "4096-stress"}
    report = {}
    for label, steps in plan.items():
        attempts = []
        result = None
        for budget in (9, 7, 5):
            arm = f"{label}-all-budget{budget}"
            marker = root / f"{arm}.exit"
            if not marker.exists():
                break
            status = int(marker.read_text())
            log = (root / f"{arm}.log").read_text()
            oom = bool(re.search(r"OutOfMemoryError|(?:HIP|CUDA) out of memory", log, re.I))
            attempts.append(dict(budget=budget, exit=status, oom=oom))
            if status == 0:
                result, _ = arm_results(root, label, steps, name=arm)
                if label.endswith("-stress"):
                    assert result["long_math_examples"] and result["math_max_supervised"] > 3584
                assert not oom
                break
        report[label] = {"attempts": attempts, "result": result}
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Verify a larger resident AdamW budget against matching 9 GiB controls."""

import importlib.util
import json
from pathlib import Path
import re
import sys


def main():
    root, writer, caches = (Path(arg) for arg in sys.argv[1:])
    script = Path(__file__).resolve().parents[1] / "ao" / "summarize.py"
    spec = importlib.util.spec_from_file_location("writer_summary", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    status = int((root / "overall-resident").read_text())
    if status:
        assert re.search(r"OutOfMemoryError|(?:HIP|CUDA) out of memory", (root / "resident-11.log").read_text(), re.I)
        result = {"resident_gib": 11, "oom": True}
    else:
        candidate, got = module.load_arm(root, "resident-11", 0, resident_gib=11)
        first, expected = module.load_arm(caches, "full", 0, verify_writer=False)
        last, after = module.load_arm(writer, "control", 0)
        assert expected == after
        for config in (expected["config"], got["config"]):
            config.pop("pipelined_adamw_gib")
        seconds = candidate["benchmark"]["seconds"]
        result = dict(
            resident_gib=11, oom=False, candidate=candidate, control_before=first, control_after=last,
            speed_vs_control_mean=(first["benchmark"]["seconds"]+last["benchmark"]["seconds"])/2/seconds,
            speed_vs_faster_control=min(first["benchmark"]["seconds"],last["benchmark"]["seconds"])/seconds,
        )
        for key in expected:
            result[f"same_{key}"] = expected[key] == got[key]
    (root / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

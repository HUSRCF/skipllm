import json
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AUDIT = runpy.run_path(str(ROOT.with_name("parity-dp4-rank-readiness") / "summarize.py"))["audit"]
VOCAB = ROOT.with_name("parity-vocab-layout-scan")


def compare(reference, variant):
    if not (reference / "done.json").is_file() or not (variant / "done.json").is_file():
        return None
    old, new = (json.loads((folder / "done.json").read_text()) for folder in (reference, variant))
    return {"reference": reference.name, "variant": variant.name,
            "steps": new["step"], "timed_steps": new["timed_steps"],
            "baseline_tps": old["steady_tps"], "candidate_tps": new["steady_tps"],
            "change_pct": 100 * (new["steady_tps"] / old["steady_tps"] - 1),
            "peak_allocated_gib": [old["max_allocated_gib"], new["max_allocated_gib"]],
            "numerics": AUDIT(reference, variant)}


if __name__ == "__main__":
    pairs = {
        "writer-211": (ROOT / "baseline-211-hip2", ROOT / "fused-211-hip2"),
        "writer-379": (ROOT / "baseline-379-hip4", ROOT / "fused-379-hip4"),
        "writer-379-long-previous-baseline": (VOCAB / "native-mixed32-baseline-379-hip6", ROOT / "32-fused-379-hip6"),
        "writer-379-long-adjacent-baseline": (ROOT / "32-baseline-379-hip6", ROOT / "32-fused-379-hip6"),
        "head-211": (VOCAB / "hidden-dx-ref-baseline-211-hip0", VOCAB / "hidden-dx-direct-baseline-211-hip0"),
    }
    results = {name: result for name, folders in pairs.items() if (result := compare(*folders)) is not None}
    (ROOT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")

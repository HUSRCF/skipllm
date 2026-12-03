"""Summarize the real-cache MI250 pairs and the matched 4090 measurement."""

import json
from pathlib import Path


def load_run(path):
    curve = list(map(json.loads, (path / "curve.jsonl").read_text().splitlines()))
    design = json.loads((path / "design.json").read_text())
    done = json.loads((path / "done.json").read_text())
    if done["step"] != 48 or [row["step"] for row in curve] != list(range(1, 49)):
        raise ValueError(f"Incomplete benchmark {path}")
    count = [row["supervised_tokens_since_start"] for row in curve]
    start, stop = curve[31], curve[-1]
    tokens = count[-1] - count[31]
    elapsed = stop["wall"] - start["wall"]
    result = {"device": design["device"], "torch": design["torch"], "hip": design["hip"],
              "tokens_per_second": tokens / elapsed, "supervised_tokens": tokens,
              "wall_seconds": elapsed, "peak_reserved_gib": stop["memory_gib"],
              "first_loss": curve[0]["loss"], "dev": done["dev"]}
    return design, count, result


def main():
    root = Path(__file__).resolve().parent
    names = ("pack-reference", "pack-reader", "reverse/pack-reference", "reverse/pack-reader", "4090-matched")
    runs = {name: load_run(root / name) for name in names}
    design, count, _ = runs[names[0]]
    hardware_fields = ("torch", "hip", "device", "init_weights", "model", "cached_pack_reader")
    for name, (candidate, targets, _) in runs.items():
        assert targets == count, name
        assert {k: v for k, v in candidate.items() if k not in hardware_fields} == {
            k: v for k, v in design.items() if k not in hardware_fields
        }, name
    rates = {name: runs[name][2]["tokens_per_second"] for name in names}
    summary = {"warm_steps": [33, 48], "hip_gcd": 6, "local_4090_index": 7,
               "initial_weights_sha256": "c4121b842ad896456deb3008689d323633eef8e6bda291388e53a82416417310",
               "data_manifest_sha256": design["data_manifest_sha256"],
               "runs": {name: runs[name][2] for name in names},
               "mi250_pack_speedups": [rates[names[1]] / rates[names[0]], rates[names[3]] / rates[names[2]]],
               "mi250_packed_over_4090": [rates[names[1]] / rates[names[4]], rates[names[3]] / rates[names[4]]]}
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

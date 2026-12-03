import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HASHES = ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256")
METRICS = ("deep_ce", "short_ce", "router_bce", "grad_norm")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(reference, variant):
    control, candidate = (read(path / "audit.json") for path in (reference, variant))
    assert control["step"] == candidate["step"]
    samples = zip(control["gradient_sample"], candidate["gradient_sample"], strict=True)
    relative_l2 = math.sqrt(sum((a - b) ** 2 for a, b in samples) / sum(a ** 2 for a in control["gradient_sample"]))
    curve = list(zip(lines(reference / "curve.jsonl"), lines(variant / "curve.jsonl"), strict=True))
    assert all(a["step"] == b["step"] for a, b in curve)
    dev_control, dev_candidate = (lines(path / "dev.jsonl")[-1] for path in (reference, variant))
    return {"audit_step": candidate["step"], "hashes_match": {key: control[key] == candidate[key] for key in HASHES},
            "gradient_sample_relative_l2": relative_l2,
            "maximum_training_deltas": {key: max(abs(a[key] - b[key]) for a, b in curve) for key in METRICS},
            "final_bpb_deltas": {key: dev_candidate[key] - dev_control[key]
                                 for key in ("deep_bpb", "short_bpb", "threshold0_bpb")}}


def summarize_trace(directory, rank_map, clocks):
    grouped = defaultdict(list)
    for record in read(directory / "overlap.json"):
        grouped[record["step"]].append(record)
    updates = []
    for step, ranks in sorted(grouped.items()):
        assert len(ranks) == 4
        ready = [r["embedding_gradient_add_end_ns"] for r in ranks]
        sample_start = max(r["step_start_ns"] for r in ranks)
        sample_end = min(r["step_end_ns"] for r in ranks)
        rows = []
        for rank in ranks:
            device = rank_map[rank["process"]]
            first_forward = next(p for p in rank["microbatch_phases"] if p["kind"] == "forward")
            rows.append({"rank": device["rank"], "smi": device["gpu"],
                         "delay_at_embedding_grad_ms": (rank["embedding_gradient_add_end_ns"] - min(ready)) / 1e6,
                         "gpu_busy_to_embedding_grad_ms": rank["compute_to_embedding_add_ms"],
                         "first_forward_gpu_busy_ms": first_forward["gpu_busy_ms"],
                         "non_compute_to_embedding_grad_ms": ((rank["embedding_gradient_add_end_ns"]
                                                               - rank["step_start_ns"]) / 1e6
                                                              - rank["compute_to_embedding_add_ms"])})
        updates.append({"step": step, "ready_range_ms": (max(ready) - min(ready)) / 1e6,
                        "tail_ms": (max(r["last_gradient_collective_end_ns"] for r in ranks) - max(ready)) / 1e6,
                        "ranks": sorted(rows, key=lambda r: r["rank"]),
                        "clock_samples": [s["devices"] for s in clocks if sample_start <= s["monotonic_raw_ns"] < sample_end]})
    return updates


def main():
    all_devices = {gpu["hip_unique_id"]: gpu for gpu in read(ROOT / "devices.json")}
    results = {}
    for directory in sorted(ROOT.iterdir()):
        if not (directory / "done.json").exists():
            continue
        rank_map = {}
        for path in sorted((directory / "ranks").glob("rank-*.json")):
            rank = read(path)
            unique = bytes.fromhex(rank["uuid"].replace("-", "")).decode()
            rank_map[rank["pid"]] = all_devices[unique] | rank
        done = read(directory / "done.json")
        clocks = lines(directory / "clocks.jsonl")
        result = {"tps": done["steady_tps"], "wall_tps": done["steady_wall_tps"],
                  "timed_steps": done["timed_steps"], "rank_map": list(rank_map.values())}
        if directory.name.startswith("trace-"):
            reference = ROOT / "trace-default-first"
            if (directory / "overlap.json").exists():
                result["updates"] = summarize_trace(directory, rank_map, clocks)
        else:
            reference = ROOT / ("ordered-packed-first" if directory.name.startswith("ordered-") else "timing-packed-first")
            warmup = done["step"] - done["timed_steps"]
            steady = [d for sample in clocks for d in sample["devices"]
                      if warmup <= (sample.get("completed_step") or 0) < done["step"]]
            result["steady_clocks"] = [
                {"smi": smi, "samples": len(gfx), "gfx_mhz_median": statistics.median(gfx),
                 "gfx_mhz_min": min(gfx), "gfx_mhz_max": max(gfx)}
                for smi in sorted({d["smi"] for d in steady})
                if (gfx := [d["gfx_mhz"] for d in steady if d["smi"] == smi])]
            result["socket_power_range_w"] = {device: [min(watts), max(watts)]
                                               for device in sorted({d["smi"] for d in steady})
                                               if (watts := [d["power_w"] for d in steady
                                                             if d["smi"] == device and d["power_w"] > 0])}
            result["hotspot_c_max"] = max((d["hotspot_c"] for d in steady if d.get("hotspot_c") is not None),
                                          default=None)
        result["numerics"] = audit(reference, directory)
        results[directory.name] = result
    (ROOT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

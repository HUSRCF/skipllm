"""Offline, descriptive comparison of completed v1/v2 four-gear evaluations."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np


RUN = Path(__file__).resolve().parent
V1 = RUN.parent / "qwen35-9b-multiskip-20261210/evaluation"
V2 = RUN / "evaluation-v2"
ONLINE = "four-gear-online"
FULL = "four-gear-full"
GROUPS = ("evalplus", "science", "math-primary", "math-canonical-extra")
REPORT = RUN / "depth-comparison.json"
BOOTSTRAPS = 10000


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(root, arm, group):
    return root / "arms" / arm / "decode" / group


def rows(folder, files, size, expected_counts):
    with (folder / "audit.jsonl").open() as stream:
        audit = [json.loads(line) for line in stream]
    index = {item["id"]: item for item in audit}
    if len(index) != size or len(audit) != size:
        raise ValueError(f"Invalid audit roster in {folder}")
    data = {}
    counts = dict.fromkeys((20, 24, 28, 32), 0)
    for path in files:
        with path.open() as stream:
            for line in stream:
                item = json.loads(line)
                key = item["id"]
                depths = item["decode_depths"]
                label = index[key]
                if (key in data or len(depths) + 1 != item["completion_tokens"]
                        or label.get("completion_tokens", len(depths) + 1) != len(depths) + 1):
                    raise ValueError(f"Duplicate ID or inconsistent length for {key} in {path}")
                for depth in depths:
                    counts[depth] += 1
                data[key] = (label["panel"], int(label["status"] == "correct"), len(depths), sum(depths))
    if data.keys() != index.keys() or any(expected_counts.get(str(k), 0) != v for k, v in counts.items()):
        raise ValueError(f"Invalid shard coverage or depth histogram in {folder}")
    return data


def read_arm(root, arm, group, registry):
    folder = panel(root, arm, group)
    plan_path = root / "arms" / arm / "evaluation-plan.json"
    summary = read(folder / "summary.json")
    digest = sha(plan_path)
    if (summary["plan_sha256"] != digest or read(plan_path)["groups"][group] != registry
            or summary["max_new_tokens"] != registry["cap"]):
        raise ValueError(f"Changed evaluation plan in {folder}")
    files = []
    for i in range(registry["shards"]):
        shard = folder / arm / f"shard-{i}-of-{registry['shards']}"
        recipe = read(shard / "decode-recipe.json")
        if (recipe["plan_sha256"], recipe["arm"], recipe["group"], recipe["shard"]) != (digest, arm, group, i):
            raise ValueError(f"Mismatched shard in {shard}")
        files.append(shard / "raw.jsonl")
    return rows(folder / arm, files, registry["questions"], summary["decode_depth"]["depth_counts"])


def read_sweep(setting, registry, checkpoint):
    folder = RUN / "eval-9b" / setting
    spec = read(folder / "plan.json")
    digest = sha(folder / "plan.json")
    summary = read(folder / "summary.json")
    if (spec["checkpoint_sha256"] != checkpoint or spec["panel_sha256"] != registry["registry_sha256"]
            or spec["cap"] != registry["cap"] or summary["spec_sha256"] != digest):
        raise ValueError(f"Different model or panel in {folder}")
    files = []
    for i in range(spec["shards"]):
        path = folder / f"shard-{i:02}.jsonl"
        receipt = read(path.with_suffix(".done.json"))
        if receipt["spec_sha256"] != digest or receipt["sha256"] != sha(path):
            raise ValueError(f"Changed sweep file {path}")
        files.append(path)
    return rows(folder, files, registry["questions"], summary["slices"]["all"]["decoded_depth_counts"])


def measure(data):
    correct, steps, layers = data.sum(axis=0)
    return dict(correct=int(correct), mean_layers=layers / steps, steps_per_question=steps / len(data),
                layers_per_question=layers / len(data))


def match(totals):
    # Column order per policy is correct answers, decode steps, total layer executions.
    # Choose the two closest policies bracketing the target using depths alone.
    target = totals[:, -1, 2] / totals[:, -1, 1]
    policies = totals[:, :-1]
    gaps = policies[:, :, 2] - target[:, None] * policies[:, :, 1]
    depths = policies[:, :, 2] / policies[:, :, 1]
    low = np.where(gaps <= 0, depths, -np.inf).argmax(axis=1)
    high = np.where(gaps >= 0, depths, np.inf).argmin(axis=1)
    pos = np.arange(len(totals))
    left, right = gaps[pos, low], gaps[pos, high]
    weight = np.divide(-left, right - left, out=np.zeros_like(left), where=right != left)
    expected = (1 - weight) * policies[pos, low, 0] + weight * policies[pos, high, 0]
    expected[(left > 0) | (right < 0)] = np.nan
    return totals[:, -1, 0] - expected, low, high, weight


def compare(policies, ids):
    arrays = {name: np.array([data[k][1:] for k in ids], dtype=np.int64) for name, data in policies.items()}
    a, b = arrays["v1_online"], arrays["v2_online"]
    # Require a decode step in both completions before comparing question means.
    valid = (a[:, 1] > 0) & (b[:, 1] > 0)
    delta = np.abs(a[:, 2] * b[:, 1] - b[:, 2] * a[:, 1])
    close = valid & (2 * delta <= a[:, 1] * b[:, 1])
    report = {
        "questions": len(ids),
        "observed": {name: measure(data) for name, data in arrays.items()},
        "within_half_layer": {
            "questions": int(close.sum()), "v1_correct": int(a[close, 0].sum()), "v2_correct": int(b[close, 0].sum()),
        },
    }
    names = [name for name in arrays if name.startswith("v1_")] + ["v2_online"]
    table = np.stack([arrays[name] for name in names], axis=1)
    net, low, high, prob = match(table.sum(axis=0)[None])
    if not np.isfinite(net[0]):
        report["matched_v1"] = None
        return report
    # Resample the same questions across every policy, refitting the depth match in each draw.
    rng = np.random.default_rng(3417)
    draws = []
    for start in range(0, BOOTSTRAPS, 100):
        sample = rng.integers(len(ids), size=(min(100, BOOTSTRAPS - start), len(ids)))
        draws.extend(match(table[sample].sum(axis=1))[0])
    draws = np.array(draws)
    usable = draws[np.isfinite(draws)]
    report["matched_v1"] = {
        "low": names[low[0]], "high": names[high[0]], "probability_high": float(prob[0]),
        "expected_correct": float(b[:, 0].sum() - net[0]), "v2_net_questions": float(net[0]),
        "v2_delta_pp": float(100 * net[0] / len(ids)), "bootstrap_in_range": len(usable),
        "paired_ci95_pp": (np.quantile(100 * usable / len(ids), [.025, .975]).tolist()
                           if len(usable) >= .99 * BOOTSTRAPS else None),
    }
    return report


def build(group, full_ready):
    plan = read(V1 / "arms" / ONLINE / "evaluation-plan.json")
    registry = plan["groups"][group]
    policies = {}
    hashes = {}
    for arm, label in ((ONLINE, "online"), (FULL, "full")):
        policies["v1_" + label] = read_arm(V1, arm, group, registry)
        if arm == ONLINE or full_ready:
            paired = read(panel(V2, arm, group) / "paired-vs-v1.json")
            for name, base in (("v1", V1), ("v2", V2)):
                checksum = sha(panel(base, arm, group) / arm / "audit.jsonl")
                if checksum != paired[name + "_audit_sha256"]:
                    raise ValueError(f"Changed audit for {group} {arm}")
                hashes[f"{name}_{label}"] = checksum
            policies["v2_" + label] = read_arm(V2, arm, group, registry)
    if group == "math-primary":
        for value in ("22.5", "25.2", "27.0"):
            policies["v1_" + value] = read_sweep(value, registry, plan["arms"][ONLINE]["checkpoint_sha256"])
    labels = {k: row[0] for k, row in policies["v1_online"].items()}
    for name, data in policies.items():
        if {k: row[0] for k, row in data.items()} != labels:
            raise ValueError(f"Different question IDs or panels for {name}")
    slices = {"all": sorted(labels)}
    if len(set(labels.values())) > 1:
        for label in sorted(set(labels.values())):
            slices[label] = sorted(k for k in labels if labels[k] == label)
    return dict(registry=registry, audit_sha256=hashes, full_ready=full_ready,
                slices={key: compare(policies, ids) for key, ids in slices.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    groups = {}
    while True:
        changed = False
        for group in GROUPS:
            if not (panel(V2, ONLINE, group) / "paired-vs-v1.json").is_file():
                continue
            ready = (panel(V2, FULL, group) / "paired-vs-v1.json").is_file()
            if group not in groups or groups[group]["full_ready"] != ready:
                groups[group] = build(group, ready)
                changed = True
                print(group, "online and full" if ready else "online", flush=True)
        pending = [g for g in GROUPS if not groups.get(g, {}).get("full_ready")]
        if changed:
            report = {
                "method": "Post-hoc expected v1 accuracy under random per-request choice between stored policies. "
                          "Each slice matches v2 aggregate layer executions per decode step, allowing different lengths. "
                          "A fixed threshold or equal latency would require separate measurement.",
                "bootstrap": "10000 paired question resamples, seed 3417, percentile intervals for expected differences.",
                "subset": "Both observed online answers differ by at most 0.5 layers per token. Selection depends on generated answers.",
                "pending": pending, "groups": groups,
            }
            tmp = REPORT.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(REPORT)
        if not args.watch or not pending:
            break
        for arm in (ONLINE, FULL):
            status = V2 / "arms" / arm / "progress.json"
            progress = read(status)
            stale = not (status.parent / "complete.json").exists() and time.time() - status.stat().st_mtime > 1800
            if progress.get("failed") or stale:
                raise RuntimeError(f"Check {arm} for failed shards or a stalled controller")
            for name, panel_status in progress["panels"].items():
                paired = panel(V2, arm, name) / "paired-vs-v1.json"
                if panel_status["score_status"] == "complete" and not paired.is_file():
                    raise RuntimeError(f"Missing paired report for {arm} {name}")
        time.sleep(30)


if __name__ == "__main__":
    main()

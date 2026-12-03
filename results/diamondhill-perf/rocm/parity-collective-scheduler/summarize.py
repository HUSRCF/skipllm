"""Verify equivalent updates and summarize timings from the DP8 bucket sweep."""

import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEDULE = [0, 0, 0, 0, 0, 4, 4, 0, 0, 12, 12, 0, 0, 40, 40, 0]
AUDIT_STEP = 6
WARMUP_STEPS = 4


def run_records(path, filename):
    return [json.loads(line) for line in (path / filename).read_text().splitlines()]


def measure(rows):
    tokens_per_step = rows[0]["tokens"] // rows[0]["step"]
    seconds = [row["seconds"] for row in rows]
    return dict(updates=len(rows), tps=tokens_per_step / statistics.mean(seconds),
                median_ms=statistics.median(seconds) * 1000)


def checked_runs(control, overlap):
    reference = run_records(control, "curve.jsonl")
    scheduled = run_records(overlap, "curve.jsonl")
    keys = ("step", "tokens", "deep_ce", "short_ce", "router_bce", "grad_norm", "lr", "short_weight")
    assert len(reference) == len(scheduled) == 28
    assert all(all(a[key] == b[key] for key in keys) for a, b in zip(reference, scheduled))
    assert run_records(control, "dev.jsonl") == run_records(overlap, "dev.jsonl")
    ref_audit, new_audit = [json.loads((path / "audit.json").read_text()) for path in (control, overlap)]
    assert all(ref_audit[key] == new_audit[key] for key in
               ("gradient_sha256", "before_sha256", "after_sha256", "moment_sha256"))
    return reference, scheduled, new_audit["schedule_delays"]


def timed(rows):
    return [row for row in rows[WARMUP_STEPS:] if row["step"] != AUDIT_STEP]


def compare(size):
    control, overlap = (ROOT / f"{size}-{mode}" for mode in ("control", "overlap"))
    reference, scheduled, delays = checked_runs(control, overlap)
    assert delays == SCHEDULE
    times = {delay: [] for delay in sorted(set(SCHEDULE))}
    for row in timed(scheduled):
        times[delays[(row["step"] - 1) % len(delays)]].append(row)
    result = dict(
        control=measure(timed(reference)),
        overlap={str(delay): measure(rows) for delay, rows in times.items()},
        audited_step=AUDIT_STEP,
        identical_training_metrics=True, identical_audit=True, identical_dev=True,
    )
    delay = 4 if size == "large" else 40
    repeat, fixed_delay = (ROOT / f"{size}-{mode}" for mode in ("repeat", f"delay{delay}"))
    if all((path / "done.json").is_file() for path in (repeat, fixed_delay)):
        _, control_repeat, _ = checked_runs(control, repeat)
        _, repeated_schedule, delays = checked_runs(control, fixed_delay)
        assert delays == [delay]
        result["repeat"] = dict(control=measure(timed(control_repeat)), delay=delay,
                                candidate=measure(timed(repeated_schedule)))
    return result


def peer_results():
    results = {}
    for mode in ("package", "cross-package", "four"):
        with (ROOT / f"peer-{mode}.csv").open(newline="") as stream:
            rows = list(csv.reader(stream))
        assert len(rows) == 51
        configurations = {}
        for with_gemm, mib, method, blocks, median, p95 in rows:
            case = configurations.setdefault(f"{mib}MiB_{'gemm' if int(with_gemm) else 'solo'}", {})
            result = dict(median_ms=float(median), p95_ms=float(p95), blocks=int(blocks))
            if method not in case or result["median_ms"] < case[method]["median_ms"]:
                case[method] = result
        results[mode] = configurations
    return results


if __name__ == "__main__":
    report = {size: compare(size) for size in ("large", "small")}
    report["peer_microbenchmark"] = peer_results()
    text = json.dumps(report, indent=2) + "\n"
    (ROOT / "summary.json").write_text(text)
    print(text, end="")

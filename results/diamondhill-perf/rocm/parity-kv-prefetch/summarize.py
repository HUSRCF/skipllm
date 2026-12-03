"""Summarize bitwise-matching attention timings on both deployed microbatches."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def select(record, predicate=lambda row: True):
    baseline = mean(record["baseline_us"])
    trials = [row for row in record["trials"] if predicate(row)]
    exact = [row for row in trials if row.get("mismatches") and not any(row["mismatches"])]
    result = {
        "baseline_us": baseline,
        "trials": len(trials),
        "bitwise_matches": len(exact),
        "compile_failures": sum("error" in row for row in trials),
    }
    if exact:
        fastest = min(exact, key=lambda row: row["us"])
        result.update(fastest=fastest, relative_time_change=fastest["us"] / baseline - 1)
    return result


def main():
    modes = ("gluon", "gluon-direct", "gluon-buffer", "llvm", "pipeline", "pipeline-async")
    report = {"runtime": read(ROOT / "runtime.json"), "shapes": []}
    for batch, hip in ((32, 2), (48, 0)):
        suffix = f"b{batch}-hip{hip}"
        prefetch = read(ROOT / suffix / "operators.json")
        item = {
            "batch": batch,
            "hip": hip,
            "prefetch": select(prefetch, lambda row: row["prefetch"] > 0),
        }
        for mode in modes:
            suffix_for_mode = f"{suffix}-audited" if mode == "pipeline-async" else suffix
            result = read(ROOT / f"{mode}-{suffix_for_mode}" / "operators.json")
            if "operators" in result:
                item[mode] = {operator["direction"]: select(operator) for operator in result["operators"]}
            else:
                item[mode] = select(result)
        report["shapes"].append(item)
    for label, filename in (("mixed", "half-diagonal-hip4.json"),
                            ("partitioned", "half-diagonal-partitioned-hip0.json")):
        if (ROOT / filename).is_file():
            report.setdefault("half_diagonal", {})[label] = read(ROOT / filename)
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (ROOT / "summary.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()

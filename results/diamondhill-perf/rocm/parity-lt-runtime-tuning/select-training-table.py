"""Build a candidate training table from whole-tensor-exact default GEMM replays."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean


def key(shape):
    m, n, k, ta, tb, lda, ldb, ldc = shape
    op = ("t" if ta else "n") + ("t" if tb else "n")
    return f"GemmTunableOp_BFloat16_{op.upper()}", f"{op}_{m}_{n}_{k}_ld_{lda}_{ldb}_{ldc}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("scans", nargs="+", type=Path)
    args = parser.parse_args()
    with args.base.open(newline="") as stream:
        table = list(csv.reader(stream))
    existing = {tuple(row[:2]): row[2] for row in table if row}
    selected = {}
    for scan in args.scans:
        for case in json.loads(scan.read_text()):
            signature = key(case["shape"])
            old = existing.get(signature)
            baseline = min(case["baseline_us"])
            eligible = [row for row in case["exact_replay"]
                        if row["bitwise_equal"] and not row["split_k"] and not row["mapping"]
                        and max(row["replay_us"]) < baseline * .995]
            if eligible:
                best = min(eligible, key=lambda row: max(row["replay_us"]))
                solver = f"Gemm_Hipblaslt_{best['index']}"
                if solver != old:
                    selected[signature] = (solver, mean(best["replay_us"]) / 1000)
    if not selected:
        raise RuntimeError("No new solver passed the exact replay and timing gate")
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        for row in table:
            signature = tuple(row[:2])
            if signature not in selected:
                writer.writerow(row)
        writer.writerows([*signature, *solver] for signature, solver in selected.items())
    print(json.dumps([{"key": signature, "previous": existing.get(signature), "candidate": candidate}
                      for signature, candidate in selected.items()], indent=2))


if __name__ == "__main__":
    main()

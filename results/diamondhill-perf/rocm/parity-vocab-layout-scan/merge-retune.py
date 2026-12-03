"""Merge independently generated ROCm 10.2 projection and head tuning tables."""

import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--projection-only", action="store_true")
    args = parser.parse_args()
    validators = None
    shapes = {}
    batches = [("tuned32", 12), ("tuned48", 12)]
    if not args.projection_only:
        batches.append(("tuned-head", 3))
    for tag, expected in batches:
        path = args.root / f"version-rocm102-gemm-{tag}" / "tuning.csv"
        with path.open(newline="") as source:
            rows = list(csv.reader(source))
        validation = {row[1]: row[2] for row in rows if row[0] == "Validator"}
        if validators is None:
            validators = validation
        if not validation or validators != validation:
            raise ValueError(f"Tuning table validators differ for {tag}")
        runs = {tuple(row[:2]): row for row in rows if row[0].startswith("GemmTunableOp_")}
        if len(runs) != expected or runs.keys() & shapes.keys():
            raise ValueError(f"Missing or duplicate GEMM signatures in {tag}")
        shapes.update(runs)
    with args.out.open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerows(("Validator", name, value) for name, value in validators.items())
        writer.writerows(shapes.values())


if __name__ == "__main__":
    main()

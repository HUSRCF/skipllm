import argparse
import csv
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Replay production FFN solutions with 64 padding columns in weight storage.")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.base.open() as stream:
        table = list(csv.reader(stream))
    records = {tuple(row[:2]): row for row in table if row[0].startswith("GemmTunableOp_")}
    padded = []
    for rows in (32768, 49152):
        for inputs, outputs in ((768, 4096), (2048, 768)):
            base = f"tn_{outputs}_{rows}_{inputs}_ld_{inputs}_{inputs}_{outputs}"
            operation = "GemmTunableOp_BFloat16_TN"
            row = records[operation, base]
            if not row[2].startswith("Gemm_Rocblas_"):
                raise ValueError(f"Expected the tested rocBLAS solution for {base}")
            key = f"tn_{outputs}_{rows}_{inputs}_ld_{inputs + 64}_{inputs}_{outputs}"
            if (operation, key) in records:
                raise ValueError(f"The base tuning table already contains {key}")
            padded.append([operation, key, *row[2:]])
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(table + padded)


if __name__ == "__main__":
    main()

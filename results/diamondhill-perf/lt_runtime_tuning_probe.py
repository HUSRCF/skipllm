"""Measure hipBLASLt split-K and workgroup mapping choices on the current FineWeb layouts."""

import argparse
import csv
import ctypes as ct
from itertools import product
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from ffn_stride_probe import shape_for
from gemm_probe import check_fp32, time_operator
from vocab_lt_scan import matrices, projection_matrices


class Trial(ct.Structure):
    _fields_ = [("algorithm", ct.c_int), ("split_k", ct.c_int), ("mapping", ct.c_int),
                ("microseconds", ct.c_float), ("workspace", ct.c_uint64)]


class Tuner:
    def __init__(self, library):
        self.library = ct.CDLL(str(library.resolve()))
        self.tune = self.library.tune_matmul
        self.tune.argtypes = ([ct.c_int] * 8 + [ct.c_void_p] * 4
                              + [ct.c_uint64, ct.c_void_p, ct.POINTER(Trial), ct.POINTER(Trial), ct.c_int, ct.c_int])
        self.tune.restype = ct.c_int
        self.workspace = torch.empty(256 * 2**20, device="cuda", dtype=torch.uint8)

    def run(self, shape, configs, repeats):
        choices = (Trial * len(configs))(*(Trial(*config, 0.0, 0) for config in configs))
        results = (Trial * len(choices))()
        count = self.tune(*shape.signature()[2], shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr(),
                          self.workspace.data_ptr(), self.workspace.numel(), torch.cuda.current_stream().cuda_stream,
                          choices, results, len(choices), repeats)
        if count < 0:
            raise RuntimeError("hipBLASLt runtime tuning failed")
        return [{"index": trial.algorithm, "split_k": trial.split_k, "mapping": trial.mapping,
                 "us": trial.microseconds, "workspace_bytes": trial.workspace} for trial in results[:count]]


def exact_layout(shape, rows, padded_gate_input):
    if shape.name in ("gate-up-forward", "down-forward"):
        shape = shape_for(shape, "right", 64)
    if padded_gate_input and rows == 49152 and shape.name in ("gate-up-forward", "gate-up-dw"):
        shape = shape_for(shape, "left" if shape.name.endswith("forward") else "right", 64)
    return shape


def measure(shape, index_rows, tuner, count):
    def baseline():
        torch.mm(shape.left, shape.right, out=shape.out)

    first = time_operator(baseline)
    reference = shape.out.clone()
    indices = list(dict.fromkeys(row["index"] for row in sorted(index_rows, key=lambda row: row["us"])))[:count]
    configs = []
    for position, index in enumerate(indices):
        locations = [(0, 0), *((split, 0) for split in (1, 2, 3, 4, 6, 8, 12, 16, 24)),
                     *((0, mapping) for mapping in (-8, -4, 1, 2, 4, 8, 16, 32))]
        if position < 6:
            locations.extend(product((2, 4, 8, 16), (2, 4, 8, 16)))
        configs.extend((index, split, mapping) for split, mapping in locations)
    candidates = tuner.run(shape, configs, 4)
    final = []
    by_kind = (("default", [c for c in candidates if not (c["split_k"] or c["mapping"])]),
               ("runtime", [c for c in candidates if c["split_k"] or c["mapping"]]))
    for kind, subset in by_kind:
        for item in sorted(subset, key=lambda row: row["us"])[:6]:
            config = [(item["index"], item["split_k"], item["mapping"])]
            measurements = [tuner.run(shape, config, 24) for _ in range(2)]
            if any(len(replay) != 1 for replay in measurements):
                raise RuntimeError(f"Could not replay {config}")
            entry = {"kind": kind, **item, "replay_us": [result[0]["us"] for result in measurements],
                     "bitwise_equal": torch.equal(reference.view(torch.int16), shape.out.view(torch.int16)),
                     "sample_fp32_relative_l2": check_fp32(shape.out, shape.left, shape.right)}
            final.append(entry)
    return {"direction": shape.name, "shape": shape.signature()[2], "baseline_us": [first, time_operator(baseline)],
            "tested": len(configs), "supported": len(candidates), "exact_replay": final, "screen": candidates}


def current_table(base, destination):
    with base.open(newline="") as stream:
        rows = list(csv.reader(stream))
    additional = {
        "tn_4096_49152_768_ld_832_768_4096": "tn_4096_49152_768_ld_832_832_4096",
        "nt_768_4096_49152_ld_768_4096_768": "nt_768_4096_49152_ld_832_4096_768",
    }
    with destination.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerows(rows)
        writer.writerows([row[0], additional[row[1]], *row[2:]] for row in rows if row[1] in additional)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--algorithms", type=Path, required=True)
    parser.add_argument("--directions", nargs="+", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--vocabulary", action="store_true")
    parser.add_argument("--training-layout", action="store_true",
                        help="Use the regular training input strides instead of the padded Gate/Up experiment")
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or args.candidates < 1:
        parser.error("Select one HIP GCD and a positive algorithm count")
    torch.manual_seed(379)
    table = args.out.with_suffix(".csv")
    current_table(args.base, table)
    tunable.set_filename("/dev/null")
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(table)):
        raise RuntimeError("Failed to read the current table")
    algorithm_rows = {row["direction"]: row["trials"] for row in json.loads(args.algorithms.read_text())
                      if row["rows"] == args.rows}
    tuner = Tuner(args.library)
    results = []
    for shape in (matrices if args.vocabulary else projection_matrices)(args.rows):
        if shape.name not in args.directions:
            continue
        layout = exact_layout(shape, args.rows, not args.training_layout)
        result = measure(layout, algorithm_rows[shape.name], tuner, args.candidates)
        results.append(result)
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "screen"}, allow_nan=False), flush=True)
    if len(results) != len(args.directions):
        raise ValueError("Unknown direction selected")


if __name__ == "__main__":
    main()

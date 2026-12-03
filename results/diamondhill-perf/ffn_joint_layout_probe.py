"""Search combined physical row padding for the existing gfx90a FFN solutions."""

import argparse
import csv
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from ffn_stride_probe import layout
from gemm_probe import check_fp32, time_operator
from rocblas_gemm_scan import Rocblas
from vocab_lt_scan import projection_matrices


def padded(tensor, count, transposed=False, *, copy=True):
    return layout(tensor, count, transposed, copy=copy) if count else tensor


def measure(shape, table, blas):
    with table.open(newline="") as stream:
        selected = {(row[0], row[1]): row[2] for row in csv.reader(stream)}
    kernel_id = int(selected[shape.signature()[:2]].removeprefix("Gemm_Rocblas_"))
    if shape.name.endswith("-forward"):
        baseline_pads = (0, 64, 0)
    else:
        baseline_pads = (0, 0, 0)
    lefts = {pad: padded(shape.left, pad, shape.transpose_b) for pad in (0, 32, 64, 96, 128)}
    rights = {pad: padded(shape.right, pad, shape.transpose_a) for pad in (0, 32, 64, 96, 128)}
    outputs = {pad: padded(shape.out, pad, copy=False) for pad in (0, 32, 64, 96, 128)}

    def variant(pads):
        left, right, output = pads
        return replace(shape, left=lefts[left], right=rights[right], out=outputs[output])

    base = variant(baseline_pads)
    base_args = blas.args(base)
    first = time_operator(lambda: blas.check(blas.launch(base_args, kernel_id)))
    reference = base.out.clone()
    readings = []
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for pads in product(lefts, rights, outputs):
        test = variant(pads)
        args = blas.args(test)
        status = blas.launch(args, kernel_id)
        if status:
            readings.append({"pads": pads, "status": status})
            continue
        begin.record()
        for _ in range(4):
            blas.check(blas.launch(args, kernel_id))
        end.record()
        end.synchronize()
        readings.append({"pads": pads, "screen_us": begin.elapsed_time(end) * 250})
    rank = sorted((row for row in readings if "screen_us" in row), key=lambda row: row["screen_us"])
    for fast in rank[:10]:
        test = variant(fast["pads"])
        args = blas.args(test)
        fast.update(us=time_operator(lambda: blas.check(blas.launch(args, kernel_id))),
                    exact=torch.equal(reference.view(torch.int16), test.out.view(torch.int16)),
                    fp32_sample_relative_l2=check_fp32(test.out, test.left, test.right))
    last = time_operator(lambda: blas.check(blas.launch(base_args, kernel_id)))
    return {"projection": shape.name, "solution": kernel_id, "baseline_pads": baseline_pads,
            "baseline_us": [first, last], "candidates": readings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--directions", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one gfx90a GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError("Could not load the production tuning table")
    report = []
    cases = {shape.name: shape for shape in projection_matrices(args.rows) if shape.name in args.directions}
    for direction in args.directions:
        shape = cases[direction]
        torch.mm(shape.left, shape.right, out=shape.out)
        blas = Rocblas(32)
        try:
            result = measure(shape, args.table, blas)
        finally:
            blas.close()
        ranked = sorted((row for row in result["candidates"] if "us" in row), key=lambda row: row["us"])
        print(json.dumps({"projection": result["projection"], "baseline_us": result["baseline_us"],
                          "fastest": ranked[:3]}, allow_nan=False), flush=True)
        report.append(result)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

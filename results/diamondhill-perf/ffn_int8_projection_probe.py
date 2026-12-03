"""Benchmark row-scaled INT8 FFN projections against the tuned BF16 path."""

import argparse
import json
from pathlib import Path

import torch
import triton
from torch.cuda import tunable
from triton import language as tl
from triton.compiler.errors import CompilationError
from triton.language.extra import libdevice

from ffn_stride_probe import shape_for
from gemm_probe import time_operator
from vocab_lt_scan import projection_matrices


@triton.jit
def quantize_rows(source, quantized, scales, rows: tl.constexpr, width: tl.constexpr,
                  row_stride: tl.constexpr, tile_rows: tl.constexpr, tile_cols: tl.constexpr):
    row = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    column = tl.arange(0, tile_cols)
    mask = (row[:, None] < rows) & (column[None, :] < width)
    value = tl.load(source + row[:, None] * row_stride + column[None, :], mask, 0).to(tl.float32)
    maximum = tl.max(tl.abs(value), 1)
    scale = tl.where(maximum > 0, maximum / 127.0, 1.0)
    scaled = value / scale[:, None]
    rounded = libdevice.rint(scaled)
    encoded = tl.minimum(127.0, tl.maximum(-127.0, rounded)).to(tl.int8)
    tl.store(quantized + row[:, None] * width + column[None, :], encoded, mask)
    tl.store(scales + row, scale, row < rows)


@triton.jit
def project_int8(left, weight, left_scales, weight_scales, output, rows: tl.constexpr, channels: tl.constexpr,
                 width: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr,
                 group: tl.constexpr):
    block = tl.program_id(0)
    col_blocks: tl.constexpr = channels // bn
    if group == 1:
        row_block = block // col_blocks
        col_block = block % col_blocks
    else:
        row_block = (block // (group * col_blocks)) * group + block % group
        col_block = (block // group) % col_blocks
    row = row_block * bm + tl.arange(0, bm)
    column = col_block * bn + tl.arange(0, bn)
    depth = tl.arange(0, bk)
    sum_values = tl.full((bm, bn), 0, tl.int32)
    for offset in range(width // bk):
        a = tl.load(left + row[:, None] * width + depth[None, :] + offset * bk)
        b = tl.load(weight + column[None, :] * width + depth[:, None] + offset * bk)
        sum_values = tl.dot(a, b, sum_values, out_dtype=tl.int32)
    a_scale = tl.load(left_scales + row)
    b_scale = tl.load(weight_scales + column)
    result = sum_values.to(tl.float32) * (a_scale[:, None] * b_scale[None, :])
    tl.store(output + row[:, None] * channels + column[None, :], result)


class QuantizedRows:
    def __init__(self, source):
        if source.ndim != 2 or source.stride(1) != 1:
            raise ValueError("Expected a row-contiguous projection operand")
        self.source = source
        self.codes = torch.empty(source.shape, device=source.device, dtype=torch.int8)
        self.scales = torch.empty(source.size(0), device=source.device, dtype=torch.float32)

    def refresh(self):
        rows, width = self.source.shape
        quantize_rows[(triton.cdiv(rows, 4),)](
            self.source, self.codes, self.scales, rows, width,
            self.source.stride(0), 4, triton.next_power_of_2(width), num_warps=4,
        )


CONFIGS = (
    (64, 128, 64, 4, 2, 8), (64, 128, 128, 4, 2, 8),
    (64, 256, 64, 8, 2, 8), (64, 256, 128, 8, 2, 8),
    (128, 64, 64, 4, 2, 8), (128, 128, 64, 4, 2, 8),
    (128, 128, 128, 4, 2, 8), (128, 128, 128, 4, 2, 1),
    (128, 256, 64, 8, 2, 8), (128, 256, 128, 8, 2, 8),
)


def compare(shape, configs=CONFIGS):
    left, weight, output = shape.left, shape.right.T, shape.out
    rows, width = left.shape
    channels = weight.size(0)
    x, w = QuantizedRows(left), QuantizedRows(weight)
    x.refresh()
    w.refresh()

    def control():
        torch.mm(left, weight.T, out=output)

    first = time_operator(control)
    expected = output.clone()
    samples = torch.linspace(0, rows - 1, 63, device=left.device).long()
    columns = torch.linspace(0, channels - 1, 63, device=left.device).long()
    sample_codes = x.codes[samples].to(torch.float64) @ w.codes[columns].to(torch.float64).T
    scale = x.scales[samples, None] * w.scales[None, columns]
    software = (sample_codes.float() * scale).bfloat16()
    measured = []
    for config in configs:
        bm, bn, bk, waves, stages, group = config
        if rows % (bm * group) or channels % bn or width % bk:
            continue

        def dispatch():
            return project_int8[(rows * channels // (bm * bn),)](
                x.codes, w.codes, x.scales, w.scales, output,
                rows, channels, width, bm, bn, bk, group, num_warps=waves, num_stages=stages,
            )

        try:
            kernel = dispatch()
        except CompilationError as error:
            measured.append({"config": config, "compilation_error": str(error)})
            continue
        if not torch.equal(output[samples[:, None], columns], software):
            raise ArithmeticError(f"Integer GEMM or scaling differed from the reference for {config}")
        assembly = kernel.asm["amdgcn"]
        if "v_mfma_i32" not in assembly:
            raise RuntimeError("The compiler did not emit INT8 matrix instructions")

        def prepare_and_dispatch():
            x.refresh()
            dispatch()

        measured.append({"config": config, "gemm_us": time_operator(dispatch),
                         "activation_quant_and_gemm_us": time_operator(prepare_and_dispatch)})
    best = min((row for row in measured if "activation_quant_and_gemm_us" in row),
               key=lambda row: row["activation_quant_and_gemm_us"], default=None)
    if best is None:
        return {"direction": shape.name, "rows": rows, "bf16_us": first, "candidates": measured}
    actual = output.float()
    reference = expected.float()
    error = actual - reference
    relative_error = float(error.norm() / reference.norm())
    return {"direction": shape.name, "rows": rows, "width": width, "channels": channels,
            "bf16_us": [first, time_operator(control)], "activation_quant_us": time_operator(x.refresh),
            "weight_quant_us": time_operator(w.refresh), "best": best,
            "bf16_relative_l2": relative_error, "bf16_max_absolute_error": float(error.abs().max()),
            "candidates": measured}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(49152, 32768))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select a single ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise ValueError(f"Unable to load {args.table}")
    results = []
    for rows in args.rows:
        for shape in projection_matrices(rows):
            if shape.name in ("gate-up-forward", "down-forward"):
                result = compare(shape_for(shape, "right", 64))
                results.append(result)
                args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
                print(json.dumps({key: value for key, value in result.items() if key != "candidates"}), flush=True)


if __name__ == "__main__":
    main()

"""Fuse two ordered BF16 output-head gradient additions at one destination tile."""

from functools import lru_cache
import json
from pathlib import Path

import triton
import triton.language as tl


@triton.jit
def _chunk_dot(dy, hidden, row, col, vocabulary: tl.constexpr, width: tl.constexpr,
               rows: tl.constexpr, cols: tl.constexpr):
    k = tl.arange(0, 32)
    partial = tl.full((rows, cols), 0, tl.float32)
    for start in range(4):
        step = start * 32 + k
        left = tl.load(dy + step[None, :] * vocabulary + row[:, None])
        right = tl.load(hidden + step[:, None] * width + col[None, :])
        partial = tl.dot(left, right, partial)
    return partial.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pair(dy0, hidden0, dy1, hidden1, destination, vocabulary: tl.constexpr, width: tl.constexpr,
          rows: tl.constexpr, cols: tl.constexpr, transpose_grid: tl.constexpr,
          second_first: tl.constexpr):
    row = tl.program_id(0 if transpose_grid else 1) * rows + tl.arange(0, rows)
    col = tl.program_id(1 if transpose_grid else 0) * cols + tl.arange(0, cols)
    offset = row[:, None] * width + col[None, :]
    if second_first:
        second = _chunk_dot(dy1, hidden1, row, col, vocabulary, width, rows, cols)
        first = _chunk_dot(dy0, hidden0, row, col, vocabulary, width, rows, cols)
        previous = tl.load(destination + offset).to(tl.float32)
        updated = (previous + first).to(tl.bfloat16).to(tl.float32)
    else:
        first = _chunk_dot(dy0, hidden0, row, col, vocabulary, width, rows, cols)
        previous = tl.load(destination + offset).to(tl.float32)
        updated = (previous + first).to(tl.bfloat16).to(tl.float32)
        second = _chunk_dot(dy1, hidden1, row, col, vocabulary, width, rows, cols)
    tl.store(destination + offset, updated + second)


def launch(dy0, hidden0, dy1, hidden1, destination, tile):
    rows, cols, waves, waves_per_eu, transpose_grid, second_first = tile
    vocabulary, width = destination.shape
    if vocabulary % rows or width % cols:
        raise ValueError("The paired gradient tile must exactly cover the vocabulary weight")
    grid = (width // cols, vocabulary // rows)
    return _pair[grid[::-1] if transpose_grid else grid](
        dy0, hidden0, dy1, hidden1, destination, vocabulary, width, rows, cols,
        transpose_grid, second_first, num_warps=waves, num_stages=1,
        matrix_instr_nonkdim=32, waves_per_eu=waves_per_eu,
    )


@lru_cache(maxsize=1)
def selected_tile():
    return tuple(json.loads(Path(__file__).with_name("tile.json").read_text())["tile"])


def accumulate(dy0, hidden0, dy1, hidden1, destination):
    launch(dy0, hidden0, dy1, hidden1, destination, selected_tile())

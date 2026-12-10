"""Apply three or four ordered BF16 replay gradients to one destination tile."""

from functools import lru_cache
import json
from pathlib import Path

import triton
import triton.language as tl

from replay_pair import _chunk_dot


@triton.jit
def _bf16_add(value, partial):
    return (value + partial).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _group(gradients, features, destination, vocabulary: tl.constexpr, width: tl.constexpr,
           rows: tl.constexpr, cols: tl.constexpr, transpose_grid: tl.constexpr,
           move_second: tl.constexpr):
    row = tl.program_id(0 if transpose_grid else 1) * rows + tl.arange(0, rows)
    col = tl.program_id(1 if transpose_grid else 0) * cols + tl.arange(0, cols)
    offset = row[:, None] * width + col[None, :]
    if move_second:
        second = _chunk_dot(gradients[1], features[1], row, col, vocabulary, width, rows, cols)
        first = _chunk_dot(gradients[0], features[0], row, col, vocabulary, width, rows, cols)
        current = tl.load(destination + offset).to(tl.float32)
        current = _bf16_add(_bf16_add(current, first), second)
    else:
        first = _chunk_dot(gradients[0], features[0], row, col, vocabulary, width, rows, cols)
        current = tl.load(destination + offset).to(tl.float32)
        current = _bf16_add(current, first)
        second = _chunk_dot(gradients[1], features[1], row, col, vocabulary, width, rows, cols)
        current = _bf16_add(current, second)
    for index in tl.static_range(2, len(gradients)):
        partial = _chunk_dot(gradients[index], features[index], row, col, vocabulary, width, rows, cols)
        current = _bf16_add(current, partial)
    tl.store(destination + offset, current)


def launch(parts, destination, tile):
    rows, cols, waves, occupancy, transpose_grid, move_second = tile
    vocabulary, width = destination.shape
    if len(parts) not in (3, 4) or vocabulary % rows or width % cols:
        raise ValueError("Expected three or four full replay chunks and an exact destination tile")
    gradients, features = zip(*parts, strict=True)
    grid = (width // cols, vocabulary // rows)
    return _group[grid[::-1] if transpose_grid else grid](
        gradients, features, destination, vocabulary, width, rows, cols, transpose_grid, move_second,
        num_warps=waves, num_stages=1, matrix_instr_nonkdim=32, waves_per_eu=occupancy,
    )


@lru_cache(maxsize=1)
def selected():
    return json.loads(Path(__file__).with_name("group-tile.json").read_text())


def accumulate(parts, destination):
    launch(parts, destination, tuple(selected()["tile"]))

"""Test padded RMSNorm output in the exact FineWeb Gate/Up path."""

import argparse
import csv
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

import torch

import ddp_probe
import native_reader_wave64_ffn as ffn


def pad_norm_out(module, hidden):
    normal = module._dense_forward(hidden)
    if normal.shape != (48, 1024, 768) or not torch.is_grad_enabled():
        return normal
    pitch = 832
    padded = torch.empty_strided(normal.shape, (1024 * pitch, pitch, 1),
                                 dtype=torch.bfloat16, device=normal.device)
    padded.copy_(normal.bfloat16())
    return padded


def build_table(original, destination):
    with original.open(newline="") as stream:
        rows = list(csv.reader(stream))
    replacements = {
        "tn_4096_49152_768_ld_832_768_4096": "tn_4096_49152_768_ld_832_832_4096",
        "nt_768_4096_49152_ld_768_4096_768": "nt_768_4096_49152_ld_832_4096_768",
    }
    extra = [[row[0], replacements[row[1]], *row[2:]] for row in rows if row[1] in replacements]
    if len(extra) != len(replacements):
        raise ValueError("Could not find the two dense Gate/Up layouts in the source tuning table")
    with destination.open("x", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([*rows, *extra])


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--probe-layout-table", type=Path, required=True)
    args, rest = parser.parse_known_args()
    if not {"--wave64-stage-ffn-weights", "--tuning-table", "--benchmark"} <= set(rest):
        parser.error("The probe requires staged FFN weights and the production tuning table")
    table_index = rest.index("--tuning-table") + 1
    build_table(Path(rest[table_index]), args.probe_layout_table)
    rest[table_index] = str(args.probe_layout_table)
    original = ffn.prepare_ffn

    def prepare(blocks):
        original(blocks)
        for block in blocks:
            norm = block.ffn_norm
            norm._dense_forward = norm.forward
            norm.forward = MethodType(pad_norm_out, norm)

    sys.argv = [sys.argv[0], *rest]
    with patch.object(ffn, "prepare_ffn", prepare):
        ddp_probe.main()


if __name__ == "__main__":
    main()

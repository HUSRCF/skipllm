"""Replay independent dK/dV matrix products as batched MFMA tiles."""

import argparse
import json
from pathlib import Path

import torch
import triton
from triton.compiler import CompilationError
from triton.experimental.gluon._runtime import GluonASTSource
from triton.runtime.errors import OutOfResources

from attention_delta_probe import (HEAD_MAJOR, KEY_MAJOR, SEQUENCE_MAJOR, VALUE_INTERLEAVED,
                                   compile_gfx90a, tensors)
from attention_kv_persistent_pair import persistent_pair
from gemm_probe import time_operator
from native_reader_aotriton import load_library, setup_forward
from native_reader_gpu_availability import check_timing_gpu
from native_reader_wave64_attention import SERIAL_KV_SCHEDULE, make_delta, serial_heads_dkv


MODES = {0: "separate", 1: "score_pair", 2: "kv_pair", 3: "both_pairs"}


def options(hip, waves):
    common = dict(num_warps=waves, num_stages=1)
    if hip:
        common.update(matrix_instr_nonkdim=32, kpack=1, waves_per_eu=2)
    return common


def placements(waves):
    pair_axis = waves, 1, 1
    score_rows, grad_columns = (1, waves, 1), (1, 1, waves)
    return ((score_rows, grad_columns), (pair_axis, grad_columns),
            (score_rows, pair_axis), (pair_axis, pair_axis))


def offline():
    cases = []
    for batch in (32, 48):
        group, cyclic = SERIAL_KV_SCHEDULE[batch]
        for waves in (2, 4):
            shared = dict(q_s=HEAD_MAJOR, k_s=KEY_MAJOR, v_s=VALUE_INTERLEAVED, u_s=SEQUENCE_MAJOR,
                          dk_s=KEY_MAJOR, dv_s=(3 * 1024 * 64, 64, 3 * 64, 1), group=group, single_loop=cyclic)
            for mode in MODES:
                result = dict(batch=batch, waves=waves, mode=MODES[mode])
                try:
                    result.update(compile_gfx90a(serial_heads_dkv, {**shared, "pair_mma": mode},
                                                 {"lse", "delta"}, options(True, waves), include_mfma_layouts=True))
                except (CompilationError, OutOfResources) as error:
                    result["error"] = f"{type(error).__name__}: {str(error)[-750:]}"
                cases.append(result)
            for score, grad in placements(waves):
                layout = dict(score_waves=score, grad_waves=grad)
                result = dict(batch=batch, waves=waves, mode="persistent_pair", **layout)
                try:
                    result.update(compile_gfx90a(persistent_pair, {**shared, **layout, "waves": waves},
                                                 {"lse", "delta"},
                                                 dict(num_warps=waves, num_stages=1, waves_per_eu=2),
                                                 source_type=GluonASTSource, include_mfma_layouts=True))
                except (CompilationError, OutOfResources) as error:
                    result["error"] = f"{type(error).__name__}: {str(error)[-750:]}"
                cases.append(result)
    return cases


def measure(batch, library, reverse):
    q, k, v, out, lse, _, _ = tensors(batch, library)
    dy = torch.empty_strided(q.shape, SEQUENCE_MAJOR, device=q.device, dtype=q.dtype).normal_()
    delta = torch.empty_like(lse)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    strides = tuple(t.stride() for t in (q, k, v, dy, dk, dv))
    hip = bool(torch.version.hip)
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    make_delta[(32, batch * 12)](out, dy, delta, 1024, 64, out.stride(), dy.stride(), 32, num_warps=4)

    def run(waves, mode):
        return serial_heads_dkv[(32, batch * 3)](
            q, k, v, dy, lse, delta, dk, dv, *strides, group, cyclic, mode, **options(hip, waves))

    def measure_trial(launch, expected, entry):
        try:
            kernel = launch()
            entry["mismatches"] = [
                int(torch.count_nonzero(t.view(torch.int16) != ref.view(torch.int16)))
                for t, ref in zip((dk, dv), expected, strict=True)]
            entry["relative_l2"] = [
                0.0 if count == 0 else float((t.float() - ref.float()).norm() / ref.float().norm())
                for t, ref, count in zip((dk, dv), expected, entry["mismatches"], strict=True)]
            entry.update(us=time_operator(launch), regs=kernel.n_regs,
                         spills=kernel.n_spills, lds_bytes=int(kernel.metadata.shared))
        except (CompilationError, OutOfResources) as error:
            entry["error"] = f"{type(error).__name__}: {str(error)[-750:]}"
        return entry

    rows = []
    for waves in (2, 4):
        run(waves, 0)
        expected = (dk.clone(), dv.clone())
        modes = (0, 1, 2, 3) if not reverse else (3, 2, 1, 0)
        for mode in (*modes, *modes[::-1]):
            rows.append(measure_trial(lambda: run(waves, mode), expected, dict(waves=waves, mode=MODES[mode])))
        if hip:
            for score, grad in placements(waves):
                def launch():
                    return persistent_pair[(32, batch * 3)](
                        q, k, v, dy, lse, delta, dk, dv, *strides, group, cyclic, waves, score, grad,
                        num_warps=waves, num_stages=1, waves_per_eu=2)

                rows.append(measure_trial(launch, expected, dict(waves=waves, mode="persistent_pair",
                                                                 score_waves=score, grad_waves=grad)))
    return dict(batch=batch, measurements=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.offline:
        result = dict(target="gfx90a offline compiler", triton=triton.__version__, cases=offline())
    else:
        if torch.cuda.device_count() != 1 or (torch.version.hip and args.library is None):
            parser.error("Expose one GPU and pass the AOTriton forward library on ROCm")
        library = load_library(args.library) if args.library else None
        if library:
            setup_forward(library)
        check_timing_gpu()
        rows = []
        for batch in (32, 48):
            torch.manual_seed(379)
            rows.append(measure(batch, library, args.reverse))
        check_timing_gpu()
        result = dict(target=torch.cuda.get_device_name(), triton=triton.__version__, cases=rows)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

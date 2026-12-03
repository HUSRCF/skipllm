"""Screen attention backward tiles while matching the installed AOTriton gradients."""

import argparse
import json
import math
from pathlib import Path

import torch
import triton
from triton import language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

import native_reader_aotriton as aot
from aotriton_schedule_probe import compare
from attention_kv_layout_kernels import serial_heads_dkv
from gemm_probe import time_operator
from native_reader_wave64_attention import (
    SERIAL_KV_SCHEDULE, make_delta, packed_backward, tile_offsets, tiled_dq,
)


def fixture(batch, library):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    shape = (batch, 12, 1024, 64)
    q = torch.randn(*shape, **opts)
    k = torch.randn(batch, 3, 1024, 64, **opts)
    v = torch.randn(batch, 1024, 2, 3, 64, **opts)[:, :, 1].transpose(1, 2)
    upstream = torch.randn(batch, 1024, 12, 64, **opts).transpose(1, 2)
    y, lse = aot.direct_forward(library, q, k, v, .125, sequence_output=True)
    reference = aot.split_backward(library, q, k, v, y, upstream, lse, .125)
    delta = torch.empty_like(lse)
    make_delta[(32, batch * 12)](y, upstream, delta, 1024, 64, y.stride(), upstream.stride(), 32,
                                 num_warps=4)
    return (q, k, v, upstream, lse, delta), reference, y


def geometries(batch, direction):
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    if direction == "kv":
        baseline = (32, 2, 32, 1, 1, 2, group, cyclic, 1)
        candidates = [
            (kn, warps, mfma, kpack, stages, waves, g, use_cycle, heads)
            for kn, warps, mfma, kpack, stages, waves in (
                (16, 2, 16, 2, 1, 2), (16, 2, 32, 1, 1, 2),
                (32, 2, 32, 1, 1, 2), (32, 2, 32, 1, 2, 2), (32, 2, 32, 1, 3, 2),
                (32, 2, 32, 1, 1, 1), (32, 2, 16, 2, 1, 2), (32, 4, 32, 1, 2, 1),
                (64, 2, 32, 1, 1, 2), (64, 2, 32, 1, 2, 2), (64, 2, 32, 1, 3, 2),
                (64, 2, 32, 1, 1, 1), (64, 4, 32, 1, 1, 2), (64, 4, 32, 1, 2, 2),
                (64, 4, 16, 2, 1, 2), (64, 4, 16, 2, 2, 2))
            for g, use_cycle, heads in ((group, cyclic, 1), (group, not cyclic, 1), (group, cyclic, 2))
        ]
        candidates.extend([(64, 2, 32, 1, 1, 2, g, cyclic, 1) for g in (4, 8, 32, 48, 64)])
    else:
        baseline = (64, 32, 2, 32, 1, 1, 3, min(16, group), True)
        candidates = [
            (qm, kn, warps, mfma, kpack, stages, waves, min(16, group), packed)
            for qm, kn, warps, mfma, kpack, stages, waves, packed in (
                (32,16,2,16,1,1,3,False), (32,32,2,32,1,2,2,False),
                (64,16,2,32,1,1,3,True), (64,32,2,32,1,1,3,True), (64,64,2,32,1,1,3,True),
                (64,32,2,32,1,2,3,True), (64,32,2,32,1,3,3,True), (64,32,2,32,1,1,2,True),
                (64,32,2,16,2,2,2,True), (64,32,2,32,1,2,2,True),
                (64,32,2,32,1,1,3,False), (64,64,4,32,1,2,2,False),
                (128,16,2,32,1,2,2,True), (128,32,2,32,1,1,3,True), (128,64,2,32,1,1,2,True),
                (128,32,2,32,1,2,2,True), (128,32,4,32,1,1,2,True), (128,32,4,16,2,2,2,True),
                (128,64,4,32,1,2,2,True), (256,32,4,32,1,1,2,True), (256,64,8,32,1,2,1,True))
        ]
        candidates.extend([(64,32,2,32,1,1,3,g,True) for g in (4,8,24,32,48,64)])
    return baseline, dict.fromkeys((baseline, *candidates))


def kernel_launch(direction, data, output, geometry, compute_dk=True, compute_dv=True, layout=(False, False)):
    q, k, v, u, lse, delta = data
    strides = tuple(t.stride() for t in (q, k, v, u))
    if direction == "kv":
        kn, warps, mfma, kpack, stages, waves, group, cyclic, heads = geometry
        if q.size(0) * 3 % group:
            raise ValueError("Group must divide the key/value head count")
        dk, dv = output
        return serial_heads_dkv[(1024 // kn, q.size(0) * 3)](
            *data, dk, dv, *strides, dk.stride(), dv.stride(), group, cyclic, kn, heads, compute_dk, compute_dv, *layout,
            num_warps=warps, num_stages=stages, matrix_instr_nonkdim=mfma, kpack=kpack, waves_per_eu=waves,
        )
    qm, kn, warps, mfma, kpack, stages, waves, group, packed = geometry
    count = q.size(0) * (3 if packed else 12)
    if count % group:
        raise ValueError("Group must divide the query work count")
    dq, = output
    bw = qm // 4 if packed else qm
    return tiled_dq[(1024 // bw, count)](
        *data, dq, 1024, 64, math.log2(math.e), *strides, dq.stride(), qm, kn, packed, True,
        pair_group=group, reverse_tiles=True, num_warps=warps, num_stages=stages,
        matrix_instr_nonkdim=mfma, kpack=kpack, waves_per_eu=waves,
    )


def split_probe(batch, data, reference, output):
    baseline, _ = geometries(batch, "kv")
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    candidates = [
        (kn, warps, mfma, kpack, stages, waves, group, cyclic, 1)
        for kn, warps, mfma, kpack, stages, waves in (
            (16, 2, 16, 2, 1, 3), (16, 2, 32, 1, 2, 3),
            (32, 2, 32, 1, 1, 3), (32, 2, 32, 1, 2, 3), (32, 2, 32, 1, 3, 3),
            (32, 2, 32, 1, 1, 2), (32, 2, 32, 1, 2, 2), (32, 4, 32, 1, 2, 2),
            (64, 2, 32, 1, 1, 2), (64, 2, 32, 1, 2, 2), (64, 4, 32, 1, 2, 2),
            (64, 4, 16, 2, 2, 2), (64, 4, 32, 1, 1, 1))
    ]
    base_us = time_operator(lambda: kernel_launch("kv", data, output, baseline))
    records = []
    for grad_index in (0, 1):
        rows = []
        for cfg in candidates:
            def run():
                return kernel_launch("kv", data, output, cfg, grad_index == 0, grad_index == 1)

            try:
                kernel = run()
                sets = slice(grad_index, grad_index + 1)
                equal, error = compare(reference[sets], output[sets])
                row = dict(config=cfg, bitwise_equal=equal, relative_l2=error, us=time_operator(run),
                           registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared)
            except (CompilationError, OutOfResources) as error:
                row = dict(config=cfg, error=type(error).__name__)
            rows.append(row)
            print(json.dumps(dict(gradient=("dk", "dv")[grad_index], **row)), flush=True)
        records.append(rows)
    selected = [min((row for row in rows if row.get("bitwise_equal")), key=lambda row: row["us"], default=None)
                for rows in records]
    result = dict(batch=batch, combined_baseline_us=base_us, split_candidates=records, selected=selected)
    if all(selected):
        def ordered():
            kernel_launch("kv", data, output, selected[0]["config"], True, False)
            kernel_launch("kv", data, output, selected[1]["config"], False, True)

        result["split_us"] = time_operator(ordered)
        result["bitwise_equal"] = compare(reference, output)[0]
    return result


def matrix_layouts(batch, data, reference, output):
    group, cyclic = SERIAL_KV_SCHEDULE[batch]
    baseline, _ = geometries(batch, "kv")
    rows = []
    for layout in ((False, False), (False, True), (True, False), (True, True)):
        geometries_to_test = [baseline]
        if any(layout):
            geometries_to_test.extend(
                (kn, warps, mfma, kpack, stage, waves, group, use_cycle, 1)
                for kn, warps, mfma, kpack, stage, waves in (
                    (32,2,16,2,1,2), (32,2,32,1,1,2), (32,2,32,1,2,2),
                    (64,2,32,1,1,2), (64,2,32,1,2,2), (64,4,16,2,1,2), (64,4,32,1,1,2))
                for use_cycle in (cyclic, not cyclic)
            )
        for cfg in dict.fromkeys(geometries_to_test):
            def run():
                return kernel_launch("kv", data, output, cfg, layout=layout)

            try:
                kernel = run()
                equal, error = compare(reference, output)
                if max(error) > .01:
                    raise RuntimeError(f"Matrix layout mismatch for {cfg}, {layout}: {error}")
                row = dict(config=cfg, layout=layout, bitwise_equal=equal, relative_l2=error,
                           us=time_operator(run), registers=kernel.n_regs, spills=kernel.n_spills)
            except (CompilationError, OutOfResources) as error:
                row = dict(config=cfg, layout=layout, error=type(error).__name__)
            rows.append(row)
            print(json.dumps(row), flush=True)
    return dict(batch=batch, candidates=rows)


@triton.jit
def pack_upstream_delta(out, upstream, packed, delta, out_s: tl.constexpr, up_s: tl.constexpr):
    pair = tl.program_id(1)
    batch, head = pair // 12, pair % 12
    pos = tl.program_id(0) * 32 + tl.arange(0, 32)
    dim = tl.arange(0, 64)
    y = tl.load(out + tile_offsets(batch, head, pos, dim, out_s)).to(tl.float32)
    dy = tl.load(upstream + tile_offsets(batch, head, pos, dim, up_s))
    tl.store(packed + (pair * 1024 + pos[:, None]) * 64 + dim[None, :], dy)
    tl.store(delta + pair * 1024 + pos, tl.sum(y * dy.to(tl.float32), 1))


def input_layouts(batch, data, reference, y):
    q, k, v, upstream, lse, delta = data
    packed_upstream = torch.empty_like(upstream, memory_format=torch.contiguous_format)
    output = tuple(map(torch.empty_like, reference))
    dq_geometry, _ = geometries(batch, "q")
    kv_geometry, _ = geometries(batch, "kv")

    def baseline():
        return packed_backward(q, k, v, y, upstream, lse, serial_kv=True)

    def packed_dout():
        return packed_backward(q, k, v, y, upstream.contiguous(), lse, serial_kv=True)

    def packed_dout_and_v():
        return packed_backward(q, k, v.contiguous(), y, upstream.contiguous(), lse, serial_kv=True)

    def packed_with_delta():
        pack_upstream_delta[(32, batch * 12)](y, upstream, packed_upstream, delta, y.stride(), upstream.stride(),
                                              num_warps=4)
        inputs = q, k, v, packed_upstream, lse, delta
        kernel_launch("q", inputs, output[:1], dq_geometry)
        kernel_launch("kv", inputs, output[1:], kv_geometry)
        return output

    rows = []
    for name, launch in (("baseline",baseline), ("packed_dout",packed_dout),
                         ("packed_dout_and_v",packed_dout_and_v), ("packed_with_delta",packed_with_delta)):
        equal, error = compare(reference, launch())
        if not equal:
            raise RuntimeError(f"Input stride mismatch for {name}: {error}")
        row = dict(name=name, bitwise_equal=equal, us=time_operator(launch))
        rows.append(row)
        print(json.dumps(row), flush=True)
    return dict(batch=batch, candidates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=(32, 48), required=True)
    parser.add_argument("--direction", choices=("q", "kv"), required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", help="Run one configuration as a JSON list")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-kv", action="store_true")
    mode.add_argument("--matrix-layouts", action="store_true")
    mode.add_argument("--input-layouts", action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a":
        parser.error("Select one gfx90a device")

    torch.manual_seed(379)
    lib = aot.load_library(args.library)
    aot.setup_forward(lib)
    data, ref, y = fixture(args.batch, lib)
    if args.input_layouts:
        if args.only:
            parser.error("Input layout mode has a fixed schedule")
        args.out.write_text(json.dumps(input_layouts(args.batch, data, ref, y), indent=2) + "\n")
        return
    target = ref[:1] if args.direction == "q" else ref[1:]
    output = tuple(map(torch.empty_like, target))
    if args.split_kv:
        if args.direction != "kv" or args.only:
            parser.error("Separate output mode requires the full dK/dV scan")
        args.out.write_text(json.dumps(split_probe(args.batch, data, target, output), indent=2) + "\n")
        return
    if args.matrix_layouts:
        if args.direction != "kv" or args.only:
            parser.error("Layout mode requires the full dK/dV scan")
        args.out.write_text(json.dumps(matrix_layouts(args.batch, data, target, output), indent=2) + "\n")
        return
    baseline, schedule = geometries(args.batch, args.direction)
    if args.only:
        specified = tuple(json.loads(args.only))
        if specified not in schedule:
            parser.error("Provide a scheduled configuration")
        schedule = (specified,)
    rows = []
    for cfg in schedule:
        heads = 12 if args.direction == "q" and not cfg[-1] else 3
        if (heads * args.batch) % (cfg[-2] if args.direction == "q" else cfg[6]):
            continue

        def run():
            return kernel_launch(args.direction, data, output, cfg)

        try:
            kernel = run()
            torch.cuda.synchronize()
            equal, error = compare(target, output)
            if max(error) > .01:
                raise RuntimeError(f"Gradient mismatch for {cfg}: {error}")
            row = dict(config=cfg, bitwise_equal=equal, relative_l2=error, us=time_operator(run),
                       registers=kernel.n_regs, spills=kernel.n_spills, shared=kernel.metadata.shared)
        except (CompilationError, OutOfResources) as error:
            row = dict(config=cfg, error=type(error).__name__)
        rows.append(row)
        print(json.dumps(row), flush=True)
        args.out.write_text(json.dumps(dict(batch=args.batch, direction=args.direction, baseline=baseline, candidates=rows),
                                       indent=2) + "\n")


if __name__ == "__main__":
    main()

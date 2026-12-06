"""Replay Writer Q/KV pullbacks without changing either input-gradient GEMM."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import check_fp32, time_operator
from lt_runtime_tuning_probe import Tuner
from vocab_lt_scan import Gemm, Trial


def compare(reference, candidate):
    left = reference.float()
    right = candidate.float()
    return {
        "different_bf16": int((reference.view(torch.int16) != candidate.view(torch.int16)).count_nonzero()),
        "relative_l2": float((left - right).norm() / left.norm()),
    }


def scan(tuner, shape, reference, guard, limit):
    find = tuner.library.scan_vocab_gemm
    find.argtypes = ([ct.c_int] * 8 + [ct.c_void_p] * 4 + [ct.c_uint64, ct.c_void_p,
                     ct.POINTER(Trial), ct.c_int])
    find.restype = ct.c_int
    records = (Trial * limit)()
    before_guard = guard.clone()
    count = find(*shape.signature()[2], shape.right.data_ptr(), shape.left.data_ptr(), shape.out.data_ptr(),
                 tuner.workspace.data_ptr(), tuner.workspace.numel(), torch.cuda.current_stream().cuda_stream,
                 records, limit)
    if count < 0 or not torch.equal(before_guard, guard):
        raise RuntimeError("Packed GEMM scan failed or wrote outside the output")
    final = []
    for row in sorted(records[:count], key=lambda result: result.microseconds)[:12]:
        shape.out.fill_(float("nan"))
        replay = tuner.run(shape, [(row.algorithm, 0, 0)], 12)
        if len(replay) != 1 or not bool(shape.out.isfinite().all()) or not torch.equal(before_guard, guard):
            raise RuntimeError(f"Invalid packed GEMM replay for solution {row.algorithm}")
        final.append({
            **replay[0],
            **compare(reference, shape.out),
            "sample_fp32_relative_l2": check_fp32(shape.out, shape.left, shape.right),
        })
    return {"supported": count, "replayed": final}


def measure(rows, tuner, limit, reverse):
    def sample(*dims):
        return torch.randn(dims, device="cuda", dtype=torch.bfloat16)

    hidden = sample(rows, 768)
    q_weight, kv_weight = sample(768, 768), sample(384, 768)
    grad = sample(rows, 1152)
    q_view, kv_view = grad.split((768, 384), dim=1)
    q, kv = q_view.contiguous(), kv_view.contiguous()
    packed = torch.empty_like(grad)
    destination = torch.full((1152 * 768 + 1024,), -51, device="cuda", dtype=torch.bfloat16)
    joined, guard = destination[:-1024].view(1152, 768), destination[-1024:]
    q_dx, kv_dx = torch.empty_like(hidden), torch.empty_like(hidden)
    q_dw, kv_dw = torch.empty_like(q_weight), torch.empty_like(kv_weight)
    main = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    dx_ready, dw_ready = torch.cuda.Event(), torch.cuda.Event()

    def dx():
        torch.mm(q, q_weight, out=q_dx)
        torch.mm(kv, kv_weight, out=kv_dx)

    def separate():
        torch.mm(q.T, hidden, out=q_dw)
        torch.mm(kv.T, hidden, out=kv_dw)

    def split_views():
        torch.mm(q_view.T, hidden, out=q_dw)
        torch.mm(kv_view.T, hidden, out=kv_dw)

    def pack():
        torch.cat((q, kv), dim=1, out=packed)

    def joined_compute():
        torch.mm(grad.T, hidden, out=joined)

    def pack_then_compute():
        pack()
        torch.mm(packed.T, hidden, out=joined)

    def serial():
        dx()
        separate()

    def overlapped(weight_first):
        dx_ready.record(main)
        if not weight_first:
            dx()
        with torch.cuda.stream(side):
            side.wait_event(dx_ready)
            separate()
            dw_ready.record(side)
        if weight_first:
            dx()
        main.wait_event(dw_ready)

    serial()
    weights = torch.cat((q_dw, kv_dw), dim=0)
    inputs = (q_dx.clone(), kv_dx.clone())
    checks = {
        "reference_fp32": [
            check_fp32(q_dw, q.T, hidden), check_fp32(kv_dw, kv.T, hidden),
            check_fp32(q_dx, q, q_weight), check_fp32(kv_dx, kv, kv_weight),
        ]
    }
    split_views()
    checks["split_from_packed"] = compare(weights, torch.cat((q_dw, kv_dw), dim=0))
    joined_compute()
    checks["joined"] = compare(weights, joined)
    pack_then_compute()
    if not torch.equal(grad, packed):
        raise RuntimeError("The explicit Q/KV packing changed the inputs")
    checks["pack_then_join"] = compare(weights, joined)
    timings = [("dw_split", separate), ("dw_split_from_packed", split_views), ("pack", pack),
               ("dw_joined_prepacked", joined_compute), ("dw_pack_then_join", pack_then_compute),
               ("full_serial", serial), ("full_overlap_dx_first", lambda: overlapped(False)),
               ("full_overlap_dw_first", lambda: overlapped(True))]
    if reverse:
        timings.reverse()
    readings = {}
    for key, kernel in timings:
        readings[key] = time_operator(kernel)
        if key.startswith("full_"):
            q_reference, kv_reference = weights.split((768, 384))
            actual = (q_dx, kv_dx, q_dw, kv_dw)
            expected = (*inputs, q_reference, kv_reference)
            if any(not torch.equal(left.view(torch.int16), right.view(torch.int16))
                   for left, right in zip(expected, actual, strict=True)):
                raise RuntimeError(f"The full projection schedule changed the pullback: {key}")
    shape = Gemm("writer-joint-dw", grad.T, hidden, joined, False, True)
    algorithms = scan(tuner, shape, weights, guard, limit)
    readings["dw_split_after"] = time_operator(separate)
    readings["full_serial_after"] = time_operator(serial)
    return {"rows": rows, "reverse": reverse, "checks": checks, "us": readings, "hipblaslt": algorithms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.set_filename("/dev/null")
    tunable.enable(True)
    tunable.tuning_enable(False)
    if not tunable.read_file(str(args.table)):
        raise ValueError(f"Cannot load {args.table}")
    report = measure(args.rows, Tuner(args.library), 48, args.reverse)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Benchmark joined FineWeb vocabulary projections with unchanged backward chunk order."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable

from gemm_probe import time_operator
from native_reader_web_vocab import PackedVocabularyCE


CHUNK = 16384
WIDTH = 768


def compare(reference, other):
    dtype = torch.int32 if reference.dtype == torch.float32 else torch.int16
    exact = torch.equal(reference.view(dtype), other.view(dtype))
    delta = other.float() - reference.float()
    return dict(exact=exact, relative_l2=float(delta.norm() / reference.float().norm()),
                max_abs=float(delta.abs().max()))


def project_groups(head, hidden, weight, labels, scales, mode):
    rows = labels.numel()
    ranges = [slice(start, start + CHUNK) for start in reversed(range(0, rows, CHUNK))]
    nll = [torch.empty_like(labels, dtype=torch.float32) for _ in hidden]
    dx = [torch.empty_like(part) for part in hidden]
    dw = None
    deferred = []
    if mode == "per-path":
        groups = [[(path, region) for region in ranges] for path in range(2)]
    elif mode == "all":
        groups = [[(path, region) for path in range(2) for region in ranges]]
    else:
        groups = [[(0, region), (1, region)] for region in ranges]
    maximum_rows = len(groups[0]) * CHUNK
    slab = torch.empty_strided((maximum_rows, head.vocab), (head.stride, 1), dtype=weight.dtype,
                               device=weight.device)
    for group in groups:
        if mode == "per-path":
            source = hidden[group[0][0]]
        elif mode == "all":
            source = torch.cat(hidden, dim=0)
        else:
            source = torch.cat([hidden[path][region] for path, region in group], dim=0)
        head.project(source, weight, slab)
        for slot, (path, region) in enumerate(group):
            if mode == "per-path":
                gradient = slab[region]
            elif mode == "all":
                start = path * rows + region.start
                gradient = slab[start:start + CHUNK]
            else:
                gradient = slab[slot * CHUNK:(slot + 1) * CHUNK]
            stats = gradient.new_empty(2 * CHUNK, dtype=torch.float32)
            head.row_gradient(gradient, labels[region], scales[path], nll[path][region], stats)
            dx[path][region].copy_(gradient @ weight)
            partial = gradient.T @ hidden[path][region]
            if path == 1 and mode == "paired":
                # Visit the short gradients first in the FP32 sum, as in StreamedDualCE.
                deferred.append(partial)
            elif dw is None:
                dw = partial.float()
            else:
                dw.add_(partial)
    for partial in deferred:
        dw.add_(partial)
    return nll, dx, dw


def weight_overlap(head, hidden, weight, labels, scales, mode, side):
    rows = labels.numel()
    main = torch.cuda.current_stream(weight.device)
    nll = [torch.empty_like(labels, dtype=torch.float32) for _ in hidden]
    dx = [torch.empty_like(part) for part in hidden]
    slab_count = 1 if mode == "direct-dx" else 2
    slabs = [torch.empty_strided((CHUNK, head.vocab), (head.stride, 1), dtype=weight.dtype,
                                 device=weight.device) for _ in range(slab_count)]
    completed = [None] * slab_count
    dw = None
    slot = 0

    def accumulate(gradient, source, total):
        partial = gradient.T @ source
        if total is None:
            return partial.float()
        total.add_(partial)
        return total

    if slab_count == 2:
        for tensor in (*slabs, *hidden):
            tensor.record_stream(side)
    for path, features in enumerate(hidden):
        for start in reversed(range(0, rows, CHUNK)):
            region = slice(start, start + CHUNK)
            gradient = slabs[slot]
            source = features[region]
            if completed[slot] is not None:
                main.wait_event(completed[slot])
            stats = gradient.new_empty(2 * CHUNK, dtype=torch.float32)
            head.project(source, weight, gradient)
            head.row_gradient(gradient, labels[region], scales[path], nll[path][region], stats)
            if mode == "direct-dx":
                torch.mm(gradient, weight, out=dx[path][region])
                dw = accumulate(gradient, source, dw)
                continue
            ready = main.record_event()
            if mode == "dx-first":
                dx[path][region].copy_(gradient @ weight)
            with torch.cuda.stream(side):
                side.wait_event(ready)
                dw = accumulate(gradient, source, dw)
                completed[slot] = side.record_event()
            if mode == "dw-first":
                dx[path][region].copy_(gradient @ weight)
            slot = 1 - slot
    if slab_count == 2:
        main.wait_stream(side)
        dw.record_stream(main)
    return nll, dx, dw


def measure(rows, head, reverse, overlap=False):
    spec = dict(device="cuda", dtype=torch.bfloat16)
    hidden = [torch.empty((rows, WIDTH), **spec).normal_(std=.7) for _ in range(2)]
    weight = torch.empty((head.vocab, WIDTH), **spec).normal_(std=.04)
    labels = torch.randint(head.vocab, (rows,), device="cuda")
    labels[::313] = -100
    labels[:2] = torch.tensor([0, head.vocab - 1], device="cuda")
    fractions = [torch.tensor(rows * w / 524288, device="cuda") for w in (.25, 1.)]
    scales = [fraction / rows for fraction in fractions]

    def baseline():
        nll0, dh0, dw = head.advance(hidden[0], weight, labels, CHUNK, fractions[0], None)
        nll1, dh1, dw = head.advance(hidden[1], weight, labels, CHUNK, fractions[1], dw)
        return [nll0, nll1], [dh0, dh1], dw

    before = time_operator(baseline)
    nll, dx, dw = baseline()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    baseline()
    torch.cuda.synchronize()
    control_bytes = torch.cuda.max_memory_allocated() - start
    modes = ["direct-dx", "dx-first", "dw-first"] if overlap else ["per-path", "paired", "all"]
    side = torch.cuda.Stream() if overlap else None
    trials = []
    for mode in modes[::-1] if reverse else modes:
        def run():
            if overlap:
                return weight_overlap(head, hidden, weight, labels, scales, mode, side)
            return project_groups(head, hidden, weight, labels, scales, mode)

        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        candidate_nll, candidate_dx, candidate_dw = run()
        torch.cuda.synchronize()
        candidate_bytes = torch.cuda.max_memory_allocated() - start
        trial = dict(mode=mode,
                     nll=[compare(a, b) for a, b in zip(nll, candidate_nll)],
                     dx=[compare(a, b) for a, b in zip(dx, candidate_dx)],
                     dw=compare(dw, candidate_dw),
                     peak_bytes=candidate_bytes, us=time_operator(run))
        trials.append(trial)
        print(json.dumps(trial, allow_nan=False), flush=True)
    return dict(rows=rows, baseline_us=[before, time_operator(baseline)], baseline_peak_bytes=control_bytes,
                candidates=trials, torch=torch.__version__, hip=torch.version.hip)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(32768, 49152), required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--weight-overlap", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Could not load {args.table}")
    head = PackedVocabularyCE(None, args.library)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        results = measure(args.rows, head, args.reverse, args.weight_overlap)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

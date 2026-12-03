"""Replay the Down residual add and the next block's RMSNorm across the compile boundary."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from gemm_probe import time_operator
from native_reader_gpu_availability import check_timing_gpu


def norm(x, weight):
    return F.rms_norm(x, (x.size(-1),), weight, 1e-5).to(x.dtype)


def merge(residual, projected, weight):
    x = residual + projected
    return x, norm(x, weight)


def exact(a, b):
    storage = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return torch.equal(a.view(storage), b.view(storage))


def measure(rows, reverse, emulate_precision_casts, matched_casts):
    dtype = dict(device="cuda", dtype=torch.bfloat16)
    residual = (torch.randn((rows, 768), **dtype) * 0.4).requires_grad_()
    projected = (torch.randn(residual.shape, **dtype) * 0.06).requires_grad_()
    weight = (1 + 0.03 * torch.randn((768,), device="cuda")).requires_grad_()
    args = (residual, projected, weight)
    inputs = (torch.randn(residual.shape, **dtype) * .007, torch.randn(residual.shape, **dtype) * .005)
    compiled_norm = torch.compile(norm, fullgraph=True, dynamic=False,
                                  options={"emulate_precision_casts": matched_casts})
    compiled_merge = torch.compile(merge, fullgraph=True, dynamic=False,
                                    options={"emulate_precision_casts": emulate_precision_casts})

    def control(skip, update, scale):
        x = skip + update
        return x, compiled_norm(x, scale)

    arms = (("separate", control), ("merged", compiled_merge))
    if reverse:
        arms = arms[::-1]
    durations = []
    for name, operator in (*arms, *arms[::-1]):
        # Autograd captures the same two incoming gradients in both arms.
        output = operator(*args)
        gradients = torch.autograd.grad(output, args, inputs, retain_graph=True)
        output_labels = ("residual", "normalized")
        gradient_labels = ("skip", "projection", "weight")
        tensors = (tensor.detach() for tensor in (*output, *gradients))
        results = dict(zip((*output_labels, *gradient_labels), tensors, strict=True))
        if not durations:
            reference = {key: value.detach().clone() for key, value in results.items()}
        mismatch = {key: int(torch.count_nonzero(value != reference[key])) for key, value in results.items()}
        bitwise = {key: exact(value, reference[key]) for key, value in results.items()}
        relative = {key: float((value.float() - reference[key].float()).norm() / reference[key].float().norm())
                    for key, value in results.items()}
        forward_us = time_operator(lambda: operator(*args))
        backward_us = time_operator(lambda: torch.autograd.grad(output, args, inputs, retain_graph=True))
        durations.append(dict(mode=name, forward_us=forward_us, backward_us=backward_us,
                              bitwise_equal=bitwise, different_elements=mismatch, relative_l2=relative))
    return {"rows": rows, "durations": durations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", choices=(32768, 49152), default=(32768, 49152))
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--emulate-precision-casts", action="store_true")
    parser.add_argument("--matched-casts", action="store_true",
                        help="Also enable cast emulation in the separate RMSNorm control")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose one idle GPU")
    if args.matched_casts and not args.emulate_precision_casts:
        parser.error("Matched casts require cast emulation in the merged arm")
    report = dict(target=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  emulate_precision_casts=args.emulate_precision_casts, matched_casts=args.matched_casts,
                  measurements=[])
    check_timing_gpu()
    for rows in args.rows:
        torch.manual_seed(379)
        report["measurements"].append(measure(rows, args.reverse, args.emulate_precision_casts, args.matched_casts))
    check_timing_gpu()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

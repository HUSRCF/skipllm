"""Measure joint Gate/Up projection in the actual Qwen3.5-0.8B MLP shape."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from gemm_probe import time_operator


def separate(x, gate, up, down):
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def joined(x, weight, down):
    gate, up = F.linear(x, weight).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, down)


def joined_cast(x, gate, up, down):
    return joined(x, torch.cat((gate.bfloat16(), up.bfloat16())), down)


def errors(reference, current):
    return [{"relative_l2": float((expected.float() - actual.float()).norm() / expected.float().norm()),
             "exact": torch.equal(expected, actual)}
            for expected, actual in zip(reference, current, strict=True)]


def measure(rows):
    kwargs = {"device": "cuda", "dtype": torch.float32}
    hidden = torch.randn(rows, 1024, **kwargs).requires_grad_()
    gate = (torch.randn(3584, 1024, **kwargs) * .02).requires_grad_()
    up = (torch.randn_like(gate) * .02).requires_grad_()
    down = (torch.randn(1024, 3584, **kwargs) * .02).requires_grad_()
    packed = torch.cat((gate.detach(), up.detach())).requires_grad_()
    grad = torch.randn_like(hidden, dtype=torch.bfloat16)
    reference, teacher_reference = None, None
    results = []
    for name, operation, params in (
        ("separate", separate, (hidden, gate, up, down)),
        ("join-and-cast", joined_cast, (hidden, gate, up, down)),
        ("prepacked-parameters", joined, (hidden, packed, down)),
    ):
        compiled = torch.compile(operation, fullgraph=True, dynamic=False,
                                 options={"emulate_precision_casts": True, "triton.cudagraphs": False})

        def train():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = compiled(*params)
            gradients = torch.autograd.grad(output, params, grad_outputs=grad)
            if name == "prepacked-parameters":
                gradients = (gradients[0], *gradients[1].chunk(2, dim=0), gradients[2])
            return (output, *gradients)

        teacher = tuple(parameter.detach().bfloat16() for parameter in params)

        def infer():
            with torch.no_grad():
                return compiled(*teacher)

        current, current_teacher = train(), infer()
        if reference is None:
            reference = tuple(tensor.detach() for tensor in current)
            teacher_reference = current_teacher
        with torch.no_grad():
            fp32_sample = separate(teacher[0][:32].float(), gate.float(), up.float(), down.float())
        metrics = {"case": name, "training_us": time_operator(train), "teacher_us": time_operator(infer),
                   "output_and_gradients": errors(reference, current),
                   "teacher_vs_separate": errors([teacher_reference], [current_teacher])[0],
                   "teacher_fp32_sample_relative_l2": errors([fp32_sample], [current_teacher[:32]])[0]["relative_l2"]}
        results.append(metrics)
        print(json.dumps({"rows": rows, **metrics}, allow_nan=False), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(4096, 8192))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1 or min(args.rows) < 32:
        parser.error("Select a single gfx90a GCD and at least 32 rows")
    torch.manual_seed(379)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    report = {}
    with torch._dynamo.config.patch(recompile_limit=32):
        for rows in dict.fromkeys(args.rows):
            report[rows] = measure(rows)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

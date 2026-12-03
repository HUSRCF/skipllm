"""Compare separate gradient clipping with scaling in the existing fused AdamW kernel."""

import argparse
import json
from pathlib import Path

import torch

from gemm_probe import time_operator


class Update:
    def __init__(self, source, gradients):
        self.parameters = [torch.nn.Parameter(value.to("cuda", dtype=torch.float32)) for value in source]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=1e-4, betas=(.9, .95), fused=True)
        self.gradients = gradients
        for parameter, grad in zip(self.parameters, gradients, strict=True):
            parameter.grad = torch.empty_like(grad)
        self.raw = [p.grad for p in self.parameters]

    def step(self, mode):
        torch._foreach_copy_(self.raw, self.gradients)
        if mode == "separate":
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, 1.)
            self.optimizer.step()
            return norm
        norm = torch.nn.utils.get_total_norm(self.raw, 2.)
        denominator = (norm + 1e-6).clamp_min(1)
        self.optimizer.grad_scale = denominator if mode == "denominator" else denominator.reciprocal().reciprocal()
        try:
            self.optimizer.step()
        finally:
            del self.optimizer.grad_scale
        return norm

    def state(self, kind):
        if kind == "parameter":
            return self.parameters
        if kind == "gradient":
            return self.raw
        return [self.optimizer.state[p][kind] for p in self.parameters]


@torch.no_grad()
def compare(left, right):
    compare = {}
    for kind in ("gradient", "parameter", "exp_avg", "exp_avg_sq", "step"):
        a, b = left.state(kind), right.state(kind)
        numerators = torch.stack([(x - y).norm() for x, y in zip(a, b, strict=True)]).norm()
        norm = torch.stack([x.norm() for x in a]).norm()
        compare[kind] = {"relative_l2": float(numerators / norm.clamp_min(1e-30)),
                         "bitwise_equal": all(torch.equal(x, y) for x, y in zip(a, b, strict=True))}
    return compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    checkpoint = torch.load(args.weights, map_location="cpu", mmap=True, weights_only=True)
    weights = [value for value in checkpoint["model"].values() if value.dtype == torch.float32]
    gradients = [torch.randn_like(value, device="cuda") for value in weights]
    norm = torch.nn.utils.get_total_norm(gradients, 2.)
    report = {"updated_elements": sum(value.numel() for value in weights), "fixtures": []}
    for target in (2.125, .875):
        torch._foreach_mul_(gradients, target / norm)
        norm = torch.nn.utils.get_total_norm(gradients, 2.)
        row = {"target_norm": target, "modes": {}}
        for mode in ("denominator", "round_trip"):
            left, right = Update(weights, gradients), Update(weights, gradients)
            left_norm, right_norm = float(left.step("separate")), float(right.step(mode))
            if left_norm != right_norm:
                raise RuntimeError("The fused variant must use the same pre-clip norm")
            parity = compare(left, right)
            a = time_operator(lambda: left.step("separate"))
            b = time_operator(lambda: right.step(mode))
            row["modes"][mode] = {"reference_us": [a, time_operator(lambda: left.step("separate"))],
                                  "fused_us": b, "first_update": parity}
            del left, right
        report["fixtures"].append(row)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()

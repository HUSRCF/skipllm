"""Measure full-size Q and KV projection packing with the Writer's layouts."""

import argparse
import json
from pathlib import Path

import torch
from torch.cuda import tunable
from torch.nn import functional as F

from gemm_probe import time_operator


def measure(rows):
    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    hidden = random(rows, 768)
    q_weight, kv_weight = random(768, 768), random(384, 768)
    q_grad, kv_grad = random(rows, 768), random(rows, 384)
    joint_weight = torch.cat((q_weight, kv_weight))
    joint_grad = torch.cat((q_grad, kv_grad), dim=-1)

    def separate_forward():
        return F.linear(hidden, q_weight), F.linear(hidden, kv_weight)

    def joint_forward(prepacked=False, contiguous=False):
        weight = joint_weight if prepacked else torch.cat((q_weight, kv_weight))
        outputs = F.linear(hidden, weight).split((768, 384), dim=-1)
        return tuple(output.contiguous() for output in outputs) if contiguous else outputs

    def separate_backward():
        first, second = q_grad @ q_weight, kv_grad @ kv_weight
        # In the Writer the two contributions enter the FP32 normalizer pullback.
        return first.float() + second.float(), q_grad.T @ hidden, kv_grad.T @ hidden

    def joint_backward(prepacked=False):
        gradient = joint_grad if prepacked else torch.cat((q_grad, kv_grad), dim=-1)
        weight = joint_weight if prepacked else torch.cat((q_weight, kv_weight))
        return (gradient @ weight).float(), *(gradient.T @ hidden).split((768, 384), dim=0)

    def comparison(reference, candidate):
        return {"mismatches": [int((a != b).sum()) for a, b in zip(reference, candidate)],
                "relative_l2": [float((a.float() - b.float()).norm() / a.float().norm())
                                for a, b in zip(reference, candidate)]}

    reference_forward, reference_backward = separate_forward(), separate_backward()
    result = {"rows": rows, "forward_exactness": comparison(reference_forward, joint_forward()),
              "backward_exactness": comparison(reference_backward, joint_backward()),
              "us": {name: time_operator(run) for name, run in {
                  "forward_split": separate_forward,
                  "forward_joined": joint_forward,
                  "forward_joined_with_copies": lambda: joint_forward(contiguous=True),
                  "forward_cached_weight": lambda: joint_forward(prepacked=True),
                  "backward_split": separate_backward,
                  "backward_joined": joint_backward,
                  "backward_cached_weight_and_gradient": lambda: joint_backward(prepacked=True),
              }.items()}}
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    tunable.enable(True)
    tunable.tuning_enable(False)
    tunable.set_filename("/dev/null")
    if not tunable.read_file(str(args.table)):
        raise RuntimeError(f"Cannot load {args.table}")
    args.out.write_text(json.dumps([measure(rows) for rows in (32768, 49152)], indent=2) + "\n")

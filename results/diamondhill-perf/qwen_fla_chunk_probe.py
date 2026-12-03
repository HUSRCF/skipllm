"""Compare FLA chunking, recurrent-state layout and fused gates at the Qwen 0.8B dimensions."""

import argparse
import itertools
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

from gemm_probe import time_operator


NAMES = ("output", "q", "k", "v", "a", "b", "a_log", "dt_bias")


def inputs(batch, length, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def normal(shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device="cuda", generator=generator)

    shape = (batch, length, 16, 128)
    hidden = [normal(shape) * 0.25 for _ in range(3)]
    gates = [normal(shape[:3]) for _ in range(2)]
    parameters = [normal((16,), torch.float32) * 0.25, normal((16,), torch.float32) * 0.5 - 2]
    return [value.requires_grad_() for value in hidden + gates + parameters], normal(shape)


def call(tensors, upstream, chunk, value_first, fuse_gate, operation=chunk_gated_delta_rule):
    q, k, v, a, b, a_log, dt_bias = tensors
    options = {}
    if fuse_gate:
        g, beta = a, b
        options.update(use_gate_in_kernel=True, A_log=a_log, dt_bias=dt_bias, use_beta_sigmoid_in_kernel=True)
    else:
        g, beta = -a_log.exp() * F.softplus(a.float() + dt_bias), b.sigmoid()
    output, state = operation(
        q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True, chunk_size=chunk,
        state_v_first=value_first, output_final_state=False, **options,
    )
    if state is not None:
        raise RuntimeError("The training fixture should not return recurrent state")
    return (output, *torch.autograd.grad(output, tensors, grad_outputs=upstream))


def recurrent_reference(tensors, upstream):
    tensors = [value.detach().float().requires_grad_() for value in tensors]
    q, k, v, a, b, a_log, dt_bias = tensors
    q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * q.size(-1)**-0.5
    k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
    gates = (-a_log.exp() * F.softplus(a + dt_bias)).exp()
    beta = b.sigmoid()
    state = v.new_zeros((v.size(0), v.size(2), k.size(-1), v.size(-1)))
    predictions = []
    for t in range(v.size(1)):
        kt, qt, vt = k[:, t], q[:, t], v[:, t]
        state = state * gates[:, t, :, None, None]
        residual = (vt - torch.einsum("bhk,bhkv->bhv", kt, state)) * beta[:, t, :, None]
        state = state + kt[..., None] * residual[..., None, :]
        predictions.append(torch.einsum("bhk,bhkv->bhv", qt, state))
    output = torch.stack(predictions, dim=1)
    return (output, *torch.autograd.grad(output, tensors, grad_outputs=upstream.float()))


def compare(outputs, reference):
    errors = {}
    for name, actual, expected in zip(NAMES, outputs, reference, strict=True):
        if not torch.isfinite(actual).all().item():
            raise FloatingPointError(f"Invalid values in {name}")
        error = torch.linalg.vector_norm(actual.detach().float() - expected.detach().float())
        norm = torch.linalg.vector_norm(expected.detach().float()).clamp_min(1e-12)
        errors[name] = float(error / norm)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    batch, length = 8, 512
    train, cotangent = inputs(batch, length, 379)
    tiny, tiny_cotangent = inputs(1, 32, 211)
    exact = recurrent_reference(tiny, tiny_cotangent)
    baseline = call(train, cotangent, 64, False, False)
    output = dict(batch=batch, context=length, heads=16, head_dim=128, candidates=[])
    baseline_us = time_operator(lambda: call(train, cotangent, 64, False, False))
    output["baseline_us"] = baseline_us
    variants = [(64, False, False), (32, False, False), (16, False, False)]
    variants += [(chunk, value_first, fuse_gate)
                 for chunk, value_first, fuse_gate in itertools.product((64, 32, 16), (False, True), (False, True))
                 if value_first or fuse_gate]
    for chunk, value_first, fuse_gate in variants:
        row = dict(chunk=chunk, state_v_first=value_first, fused_gate=fuse_gate)
        try:
            actual = call(train, cotangent, chunk, value_first, fuse_gate)
            row["default_relative_l2"] = compare(actual, baseline)
            row["fp32_recurrence_relative_l2"] = compare(call(tiny, tiny_cotangent, chunk, value_first, fuse_gate), exact)
            row["microseconds"] = time_operator(lambda: call(train, cotangent, chunk, value_first, fuse_gate))
        except (RuntimeError, ValueError) as error:
            if (chunk, value_first, fuse_gate) == (64, False, False):
                raise
            row["error"] = str(error)
        output["candidates"].append(row)
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
    output["baseline_repeat_us"] = time_operator(lambda: call(train, cotangent, 64, False, False))
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

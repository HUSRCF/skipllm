"""Check both FLA retention modes for Qwen3.5-4B GVA and sequence boundaries."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

import torch

from gemm_probe import time_operator
from qwen_fla_retain_probe import make_variant


SPECS = (
    ("math", 2, 256, None, False),
    ("packed-short-and-tail", 1, 193, (0, 1, 4, 71, 193), False),
    ("fineweb-with-state", 1, 1024, None, True),
)
FIELDS = ("output", "final_state", "dq", "dk", "dv", "dg", "dbeta", "dinitial")


def compare(actual, expected):
    errors = {}
    for name, a, b in zip(FIELDS[:len(expected)], actual, expected, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{name} changed dtype or shape")
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise FloatingPointError(f"Non-finite {name}")
        dtype = torch.int16 if a.element_size() == 2 else torch.int32
        a_bits, b_bits = a.contiguous().view(dtype), b.contiguous().view(dtype)
        errors[name] = int((a_bits != b_bits).count_nonzero())
    return errors


def fixture(batch, context, offsets, initial):
    options = dict(device="cuda", dtype=torch.bfloat16)
    values = [torch.randn(batch, context, heads, 128, **options) * .2 for heads in (16, 16, 32)]
    g = -torch.rand(batch, context, 32, device="cuda") * .15
    beta = torch.rand(batch, context, 32, **options) * .8
    inputs = [*values, g, beta]
    state_rows = batch if offsets is None else len(offsets) - 1
    if initial:
        inputs.append(torch.randn(state_rows, 32, 128, 128, device="cuda") * .02)
    seq = None if offsets is None else torch.tensor(offsets, dtype=torch.long, device="cuda")
    input_grad = torch.randn_like(values[2]) * .1
    state_grad = torch.randn(state_rows, 32, 128, 128, device="cuda") * .1
    return tuple(x.requires_grad_() for x in inputs), seq, input_grad, state_grad


def measure(stock, variants, name, batch, context, offsets, initial):
    inputs, seq, do, ds = fixture(batch, context, offsets, initial)
    state = inputs[-1] if initial else None

    def replay(operation):
        output, final = operation(*inputs[:3], g=inputs[3], beta=inputs[4], initial_state=state,
                                  output_final_state=True, cu_seqlens=seq, state_v_first=True,
                                  use_qk_l2norm_in_kernel=True)
        gradients = torch.autograd.grad((output, final), inputs, (do, ds))
        return (output.detach(), final.detach(), *gradients)

    reference = replay(stock)
    before = time_operator(lambda: replay(stock))
    results = {}
    for mode, operation in variants.items():
        actual = replay(operation)
        errors = compare(actual, reference)
        del actual
        results[mode] = dict(microseconds=time_operator(lambda: replay(operation)), changed_bits=errors)
    after = time_operator(lambda: replay(stock))
    return dict(shape=name, batch=batch, context=context, offsets=offsets, initial_state=initial,
                baseline_us=[before, after], candidates=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    torch.set_num_threads(1)
    stock = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    source = Path(stock.__file__).read_bytes()
    variants = {mode: make_variant(source.decode(), args.out.with_name(f"chunk_{mode}.py"), retention=mode)
                for mode in ("all", "state")}
    report = dict(source_sha256=hashlib.sha256(source).hexdigest(), trials=[])
    for spec in SPECS:
        result = measure(stock.chunk_gated_delta_rule, variants, *spec)
        report["trials"].append(result)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

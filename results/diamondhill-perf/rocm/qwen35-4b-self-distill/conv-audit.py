"""Replay the 4B convolution discrepancy with routing and vocab layout held fixed."""

import argparse
import statistics
import time
from collections import Counter
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from native_reader_qwen35_pilot import (
    configure_delta_kernel,
    fla_convolution,
    loss_batch,
    qwen_kernels,
    write_json,
)
from native_reader_qwen35_pilot_speed import MathProbeBatches, load_text_teacher
from qwen_native_skip import NativeSkipLM


def differences(reference, actual):
    reference = reference.detach().float()
    error = actual.detach().float() - reference
    return {
        "relative_l2": float(error.norm() / reference.norm().clamp_min(1e-12)),
        "max_abs": float(error.abs().max()),
    }


def reference_conv(x, weight, bias=None, activation="silu", **_):
    value = F.conv1d(x, weight.unsqueeze(1), bias, padding=3, groups=x.size(1))[..., :x.size(2)]
    return F.silu(value) if activation else value


def conv_gradients(conv, inputs, weight, cotangents, *, contiguous=False):
    w = weight.detach().requires_grad_(True)
    x = [value.detach().requires_grad_(True) for value in inputs]
    dy = tuple(value.contiguous() for value in cotangents) if contiguous else tuple(cotangents)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = tuple(conv(value, w, activation="silu") for value in x)
    gradients = torch.autograd.grad(outputs, (*x, w), grad_outputs=dy)
    return dict(y=outputs, dx=gradients[:-1], dw=gradients[-1:])


def compare_calls(stock, inputs, weight, cotangents):
    reference = conv_gradients(stock, inputs, weight, cotangents)
    result = {}
    for name, contiguous in (("fla", False), ("fla_contiguous_dy", True)):
        actual = conv_gradients(fla_convolution, inputs, weight, cotangents, contiguous=contiguous)
        result[name] = {key: [differences(a, b) for a, b in zip(reference[key], actual[key])]
                        for key in reference}
    return result


def packed_edges():
    lengths = [1, 2, 3, 4, 65, 67]
    offset_cpu = torch.tensor([0, *np.cumsum(lengths)], dtype=torch.int32)
    offsets = offset_cpu.cuda()
    inputs = torch.randn(1, 8192, sum(lengths), device="cuda", dtype=torch.bfloat16).requires_grad_(True)
    weight = (torch.randn(8192, 4, device="cuda", dtype=torch.bfloat16) * .15).requires_grad_(True)
    dy = torch.randn_like(inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference = torch.cat([reference_conv(part, weight) for part in inputs.split(lengths, dim=-1)], dim=-1)
        actual = fla_convolution(inputs, weight, activation="silu",
                                 cu_seq_lens_q=offsets, cu_seqlens_cpu=offset_cpu)
    refs = torch.autograd.grad(reference, (inputs, weight), dy)
    grads = torch.autograd.grad(actual, (inputs, weight), dy, retain_graph=True)
    results = {"lengths": lengths, "y": differences(reference, actual),
               "dx": differences(refs[0], grads[0]), "dw": differences(refs[1], grads[1])}
    isolation = []
    for start, stop in zip(offset_cpu.tolist(), offset_cpu.tolist()[1:]):
        boundary_dy = torch.zeros_like(dy)
        boundary_dy[..., start] = dy[..., start]
        dx, = torch.autograd.grad(actual, inputs, boundary_dy, retain_graph=True)
        isolation.append(int(torch.count_nonzero(dx[..., :start])) + int(torch.count_nonzero(dx[..., stop:])))
    results["nonzero_dx_outside_sequence"] = isolation
    return results


class UseConvOutput(torch.autograd.Function):
    """Take the measured forward value and a separately chosen backward graph."""

    @staticmethod
    def forward(ctx, measured, gradient_source):
        return measured

    @staticmethod
    def backward(ctx, gradient):
        return None, gradient


class StockForwardFlaBackward(torch.autograd.Function):
    """Use identical BF16 Conv1d forward values with a Triton linear backward."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        output = reference_conv(x, weight, bias=bias, activation=None)
        ctx.save_for_backward(x, weight, bias)
        return output

    @staticmethod
    def backward(ctx, gradient):
        from fla.modules.causal_conv1d.ops import causal_conv1d_bwd

        x, w, bias = ctx.saved_tensors
        dx, dw, db, *_ = causal_conv1d_bwd(x.transpose(1, 2), gradient.transpose(1, 2),
                                         None, weight=w, bias=bias)
        return dx.transpose(1, 2), dw, db


def stock_forward_fla_backward(x, weight, bias=None, activation=None, **kwargs):
    if any(kwargs.get(k) is not None for k in ("seq_idx", "cu_seq_lens_q")):
        raise ValueError("This comparison uses rectangular batches")
    output = StockForwardFlaBackward.apply(x, weight, bias)
    return F.silu(output) if activation else output


def conv_scope(model, stock, group, variant):
    layer_groups = {}
    for group_name in ("writer", "middle", "tail"):
        for block in getattr(model, group_name):
            if hasattr(block, "linear_attn"):
                layer_groups[id(block.linear_attn)] = group_name
    active_group = []
    handles = []
    for block in model.modules():
        if id(block) not in layer_groups:
            continue
        handles.append(block.register_forward_pre_hook(
            lambda module, args: active_group.append(layer_groups[id(module)])))
        handles.append(block.register_forward_hook(
            lambda _module, _args, _output: active_group.clear()))

    def replace(*args, **kwargs):
        replace_active = active_group and (group == "student" or active_group[-1] == group)
        if not replace_active:
            return stock(*args, **kwargs)
        if variant == "both":
            return fla_convolution(*args, **kwargs)
        if variant == "preserve_forward":
            return stock_forward_fla_backward(*args, **kwargs)
        forward_conv, backward_conv = (fla_convolution, stock) if variant == "forward" else (
            stock, fla_convolution)
        with torch.no_grad():
            measured = forward_conv(*args, **kwargs)
        return UseConvOutput.apply(measured, backward_conv(*args, **kwargs))

    return replace, handles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--localize", action="store_true", help="Separate forward rounding from backward kernels")
    parser.add_argument("--hybrid", action="store_true", help="Time the stock-forward and FLA-backward combination")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(3417)
    device = torch.device("cuda", 0)
    stock = qwen_kernels.causal_conv1d_fn
    teacher = load_text_teacher(args.model)
    configure_delta_kernel(teacher, "native")
    model = NativeSkipLM(deepcopy(teacher), "dyn20_32").to(device=device, dtype=torch.bfloat16).train()
    model.requires_grad_(True)
    teacher.to(device)
    with np.load(args.fixture, allow_pickle=False) as fixture:
        rows = MathProbeBatches(fixture, "train").train(37, 2, 4, 2, device)
    route_cfg = dict(labels=rows[1], deep_rate=.30, use_router=True, noise_std=0.)
    cfg = SimpleNamespace(native_triplet=True, route_deep_rate=.30, topk=64, chunk=512,
                          joint_vocab=False, compiled_terms=None)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _, _, _, scores = model.forward_writer(rows[0])
    fixed_mask = model.build_auto_active_mask(None, None, scores, rows[2], route_cfg)

    active_layer = []
    hooks = []
    for name, block in (("L1", model.writer[0]), ("L17", model.middle[0]), ("L29", model.tail[0])):
        hooks.append(block.linear_attn.register_forward_pre_hook(
            lambda module, args, name=name: active_layer.append(name)))
        hooks.append(block.linear_attn.register_forward_hook(
            lambda module, args, output: active_layer.clear()))
    calls = []
    counts = Counter()

    def capture(*args, **kwargs):
        output = stock(*args, **kwargs)
        if active_layer:
            x, w = args[:2]
            name = active_layer[-1]
            counts[name] += 1
            call = {"layer": name, "call": counts[name], "shape": list(x.shape), "input_stride": list(x.stride()),
                    "x": x.detach().cpu(), "w": w.detach().cpu()}

            def save_dy(gradient):
                call["dy"] = gradient.detach().cpu()
                call["dy_stride"] = list(gradient.stride())

            output.register_hook(save_dy)
            calls.append(call)
        return output

    def measure(conv, joint):
        model.zero_grad(set_to_none=True)
        cfg.joint_vocab = joint
        torch.cuda.synchronize()
        start = time.perf_counter()
        with patch.object(qwen_kernels, "causal_conv1d_fn", conv):
            with patch.object(model, "forward", partial(model.forward, active_mask=fixed_mask)):
                loss, metrics, _, _ = loss_batch(model, model, teacher, rows, cfg, .25, training=True, dual=True)
            loss.backward()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        samples = {name: parameter.grad.flatten()[::4093].float()
                   for name, parameter in model.named_parameters() if parameter.grad is not None}
        return (dict(loss=float(loss.detach()), seconds=elapsed, **{k: float(v.detach()) for k, v in metrics.items()}),
                samples)

    result = dict(batch_index=37, rank=2, shape=list(rows[0].shape),
                  active_per_row=fixed_mask.sum(dim=1).tolist(), matrix={})
    baseline, samples = measure(capture, False)
    for handle in hooks:
        handle.remove()
    result["matrix"]["torch_separate"] = baseline
    print("fixed-route reference", baseline, flush=True)
    base = torch.cat(list(samples.values()))
    if args.hybrid:
        matrix = [("stock_warm", "all", "separate"), ("hybrid_warm", "student", "preserve_forward")]
        for pair in range(6):
            variants = [("torch", "all", "separate"), ("hybrid", "student", "preserve_forward")]
            if pair % 2:
                variants.reverse()
            matrix.extend((f"{name}_{pair}", group, variant) for name, group, variant in variants)
    elif args.localize:
        matrix = [(f"{group}_{variant}", group, variant) for group, variant in
                  (("student", "both"), ("student", "forward"), ("student", "backward"),
                   ("writer", "both"), ("middle", "both"), ("tail", "both"))]
    else:
        matrix = [("torch_joint", "all", "joint"),
                  ("fla_separate", "all", "separate"), ("fla_joint", "all", "joint")]
    for name, group, variant in matrix:
        if group == "all":
            conv = stock if name.startswith(("torch", "stock")) else fla_convolution
            handles = []
        else:
            conv, handles = conv_scope(model, stock, group, variant)
        try:
            record, actual = measure(conv, variant == "joint")
        finally:
            for handle in handles:
                handle.remove()
        record["gradient"] = differences(base, torch.cat([actual[key] for key in samples]))
        by_tensor = {key: float((actual[key] - value).norm()) for key, value in samples.items()}
        record["largest_gradient_errors"] = sorted(by_tensor.items(), key=lambda pair: pair[1], reverse=True)[:8]
        result["matrix"][name] = record
        print(name, record, flush=True)
        write_json(args.out, result)
    del model, teacher
    torch.cuda.empty_cache()
    result["operators"] = []
    for call in calls:
        x, w, dy = (call[key].cuda() for key in ("x", "w", "dy"))
        metadata = {key: value for key, value in call.items() if key not in ("x", "w", "dy")}
        result["operators"].append({**metadata, **compare_calls(stock, [x], w, [dy])})
    tail = [call for call in calls if call["layer"] == "L29"]
    result["tail_shared_weight"] = compare_calls(stock, [call["x"].cuda() for call in tail],
                                                tail[0]["w"].cuda(), [call["dy"].cuda() for call in tail])
    result["packed_edges"] = packed_edges()
    if args.hybrid:
        result["median_seconds"] = {name: statistics.median(result["matrix"][f"{name}_{pair}"]["seconds"]
                                                            for pair in range(6))
                                    for name in ("torch", "hybrid")}
    write_json(args.out, result)


if __name__ == "__main__":
    main()

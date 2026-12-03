"""Locate numerical variation in one real, compiled FineWeb backward pass."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import gate_up_paired_train_probe as gate_up
from native_reader_gpu_availability import check_timing_gpu
from native_reader_model import Block
from native_reader_web_train import PackedRows, WebReader, shape_for


def digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def compare(reference, other):
    if len(reference["ffn"]) != len(other["ffn"]):
        raise RuntimeError("The two runs exercised different forward paths")
    changed_ffn = []
    for index, (left, right) in enumerate(zip(reference["ffn"], other["ffn"], strict=True), start=1):
        fields = [key for key in left if left[key] != right[key]]
        if fields:
            changed_ffn.append({"call": index, "different_tensors": fields})
    changed_gradients = [name for name, value in reference["gradients"].items()
                         if value != other["gradients"][name]]
    left = np.asarray(reference["gradient_samples"], dtype=np.float64)
    right = np.asarray(other["gradient_samples"], dtype=np.float64)
    return {"different_ffn_calls": changed_ffn, "different_hidden_paths": [
        name for name, value in reference["hidden_paths"].items() if value != other["hidden_paths"][name]],
        "parameters_with_different_gradients": len(changed_gradients),
        "first_different_gradients": changed_gradients[:6],
        "gradient_sample_relative_l2": float(np.linalg.norm(right - left) / np.linalg.norm(left))}


def run(model, batch, feed_forward, index):
    model.zero_grad(set_to_none=True)
    records = []
    paths = {}
    original_paths = model.hidden_paths

    def observe(hidden, weight, packed, activation):
        records.append(dict(hidden=digest(hidden), weight=digest(weight), packed=digest(packed),
                            activation=digest(activation)))

    def observe_paths(*args, **kwargs):
        result = original_paths(*args, **kwargs)
        paths.update({name: digest(value) for name, value in zip(("deep", "short", "writer"), result, strict=True)})
        return result

    with (patch.object(Block, "feed_forward", feed_forward), patch.object(gate_up, "forward_observer", observe),
          patch.object(model, "hidden_paths", observe_paths), sdpa_kernel(SDPBackend.FLASH_ATTENTION)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, metrics = model.streamed_forward(batch[:, :-1].contiguous(), batch[:, 1:].contiguous(),
                                                   .25, .3, 1 / 32)
            loss = loss / 32
        loss.backward()

    if len(records) != model.s.layers + model.s.keep_tail:
        raise RuntimeError(f"Replay {index} unexpectedly exercised {len(records)} FFNs")
    grads = [(name, parameter.grad) for name, parameter in model.named_parameters()]
    if any(grad is None for _, grad in grads):
        raise RuntimeError("Every parameter should participate in the dual-path backward")
    gradients = {name: digest(grad) for name, grad in grads}
    samples = torch.cat([grad.flatten()[::32749].to(torch.float32) for _, grad in grads]).cpu().tolist()
    return {"ffn": records, "hidden_paths": paths, "metrics": metrics.detach().cpu().tolist(),
            "gradients": gradients, "gradient_samples": samples}


def attention_repeats():
    dtype = dict(device="cuda", dtype=torch.bfloat16)
    inputs = [torch.randn((16, 1024, heads, 64), **dtype).transpose(1, 2).requires_grad_()
              for heads in (12, 3, 3)]
    upstream = torch.randn_like(inputs[0])
    results = {}
    for deterministic in (False, True):
        torch.use_deterministic_algorithms(deterministic)
        replays = []
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for _ in range(4):
                output = F.scaled_dot_product_attention(*inputs, is_causal=True, enable_gqa=True)
                gradients = torch.autograd.grad(output, inputs, upstream)
                replays.append({name: digest(value) for name, value in zip(
                    ("output", "dQ", "dK", "dV"), (output, *gradients), strict=True)})
        results[str(deterministic).lower()] = {name: len({row[name] for row in replays}) for name in replays[0]}
    return {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "attention_backend": "flash",
            "replays_per_mode": 4, "batch": 16, "context": 1024, "query_heads": 12, "kv_heads": 3,
            "head_dim": 64, "distinct_hash_counts": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--attention-only", action="store_true",
                        help="Check four identical GQA backward calls under each deterministic setting")
    args = parser.parse_args()
    if torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one CUDA device for the FlashAttention reproducibility probe")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        parser.error("Set CUBLAS_WORKSPACE_CONFIG for both runs")
    check_timing_gpu()
    torch.manual_seed(379)
    if args.attention_only:
        result = attention_repeats()
        check_timing_gpu()
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return
    if args.data is None:
        parser.error("Provide --data for the FineWeb replay")
    torch.use_deterministic_algorithms(args.deterministic)
    data = PackedRows(args.data)
    if (data.vocab, data.meta["context"]) != (50257, 1024):
        parser.error("Use the packed FineWeb verification shard")
    model = WebReader(shape_for(36, data.vocab, 1024), dynamic=True, head_chunk=8192, compile_head=True,
                      compile_projections=True, router_group_rows=8)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(379)
        model.init_weights()
    model = model.to("cuda").train()
    batch = torch.from_numpy(data.rows(0, 16).astype(np.int64)).to("cuda")
    original = Block.feed_forward
    functions = {pairs: gate_up.make_feed_forward(original, pairs) for pairs in (0, 64)}
    measures = []
    for index, pairs in enumerate((0, 64, 64, 0), start=1):
        print(f"Replay {index} with {pairs} paired columns", flush=True)
        measures.append(run(model, batch, functions[pairs], index))
    comparisons = {name: compare(measures[left], measures[right]) for name, left, right in (
        ("opaque_repeat", 0, 3), ("paired_repeat", 1, 2), ("opaque_vs_paired", 0, 1),
        ("opaque_vs_paired_reverse", 3, 2))}
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  deterministic=args.deterministic, cublas_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                  data_sha256=data.fingerprint, seed=379, rows=16, gradient_scale=1 / 32,
                  mode_order=(0, 64, 64, 0), metrics=[row["metrics"] for row in measures],
                  parameter_count=len(measures[0]["gradients"]), comparisons=comparisons)
    check_timing_gpu()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

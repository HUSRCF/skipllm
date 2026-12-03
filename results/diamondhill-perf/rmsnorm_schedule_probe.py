"""Replay compiled gfx90a RMSNorm gradients with alternative launch schedules."""

import argparse
import ast
import importlib.util
import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor.runtime import triton_heuristics
import triton

from gemm_probe import time_operator


PREFIX = "triton_per_fused__fused_rms_norm__fused_rms_norm_backward__to_copy_add_view_"
WIDTH = 768
SPLIT_ROWS = 32
TARGETS = {
    "residual": (5, 1),
    "two_projections": (6, 0),
}


def discover(directory, rows):
    """Find the two mixed-order kernels with the compiled production signatures."""
    targets = {(m, variant) for m in rows for variant in TARGETS}
    found = {}
    for path in sorted(directory.glob("*/*.py")):
        text = path.read_text()
        if PREFIX not in text:
            continue
        for node in ast.parse(text).body:
            if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                    and len(node.value.args) >= 2 and isinstance(node.value.args[1], ast.Constant)):
                continue
            source = node.value.args[1].value
            if not isinstance(source, str) or not re.search(r"^def " + PREFIX, source, re.M):
                continue
            shape = re.search(r"^    xnumel = (\d+)\n    r0_numel = 768$", source, re.M)
            if shape is None or "'RSPLIT_SIZE': 32" not in source:
                continue
            signature = re.search(r"^def (\w+)\(([^\n]+)\):$", source, re.M)
            names = [param.strip() for param in signature[2].split(",")]
            shapes = {name: calls for name, calls in TARGETS.items()
                      if (sum(arg.startswith(("in_ptr", "in_out_ptr")) for arg in names),
                          sum(arg.startswith("out_ptr") for arg in names)) == calls}
            for variant in shapes:
                key = int(shape[1]), variant
                if key in targets and key not in found:
                    found[key] = (path, signature[1], source, names)
            if set(found) == targets:
                return found
    missing = sorted(targets - set(found))
    raise RuntimeError(f"Missing generated gfx90a RMSNorm kernels: {missing}")


def kernel_module(path, source, name, config=None):
    contents = re.sub(r"DeviceProperties\(type='hip', index=\d+", "DeviceProperties(type='hip', index=0", source)
    path.write_text(contents)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    original = triton_heuristics.cached_autotune

    def choose(size_hints, configs, *args, inductor_meta, **kwargs):
        # Do not read or write autotune records from the training run.
        inductor_meta = dict(inductor_meta, force_disable_caches=True)
        if config is not None:
            xblock, waves, stages = config
            base = configs[0]
            values = dict(base.kwargs, XBLOCK=xblock, NUM_STAGES=stages)
            configs = [triton.Config(values, num_warps=waves, num_stages=base.num_stages)]
        return original(size_hints, configs, *args, inductor_meta=inductor_meta, **kwargs)

    with patch.object(triton_heuristics, "cached_autotune", choose):
        spec.loader.exec_module(module)
    return getattr(module, name)


def measure(record, rows, variant, directory):
    cache, name, source, parameters = record
    signature = ast.literal_eval(re.search(r"'signature': (\{.*?\}), 'device':", source)[1])
    device = torch.device("cuda:0")
    tensors = {}
    for arg, kind in signature.items():
        if not kind.startswith("*"):
            continue
        dtype = torch.bfloat16 if kind == "*bf16" else torch.float32
        if arg == "ws_ptr":
            size = (rows // SPLIT_ROWS, WIDTH)
        elif dtype == torch.bfloat16:
            size = (rows, WIDTH)
        else:
            size = (rows,) if arg == "in_ptr1" else (WIDTH,)
        tensors[arg] = torch.randn(size, device=device, dtype=dtype)
        if size == (rows,):
            tensors[arg].add_(3).abs_()
    destination = "out_ptr1" if variant == "residual" else "in_out_ptr0"
    start = tensors[destination].clone()
    args = [tensors[arg] for arg in parameters if arg in tensors]
    stream = torch._C._cuda_getCurrentRawStream(0)

    def run(kernel):
        kernel.run(*args, rows, WIDTH, stream=stream)

    original = kernel_module(directory / "original.py", source, name)
    run(original)
    original_grad = tensors[destination].clone()
    original_parts = tensors["ws_ptr"].clone()
    original_dw = original_parts.sum(0)
    baseline = time_operator(lambda: run(original))
    initial_config = original.launchers[0].config
    results = []
    configs = [(x, waves, stages) for x, waves in
               ((1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (4, 4), (4, 8))
               for stages in (1, 2, 3)]
    print(json.dumps(dict(rows=rows, variant=variant, source=str(cache), baseline_us=baseline,
                          baseline_config=str(initial_config))), flush=True)
    for x, waves, stages in configs:
        try:
            suffix = f"x{x}_w{waves}_s{stages}"
            tuned = kernel_module(directory / f"{suffix}.py", source, name, (x, waves, stages))
            tensors[destination].copy_(start)
            run(tuned)
            parts = tensors["ws_ptr"]
            grad = tensors[destination]
            item = dict(xblock=x, waves=waves, pipeline_stages=stages,
                        grad_equal=torch.equal(grad, original_grad),
                        grad_mismatches=(grad != original_grad).count_nonzero().item(),
                        partials_equal=torch.equal(parts, original_parts),
                        norm_weight_equal=torch.equal(parts.sum(0), original_dw),
                        microseconds=time_operator(lambda: run(tuned)))
        except (triton.OutOfResources, RuntimeError) as error:
            item = dict(xblock=x, waves=waves, pipeline_stages=stages, error=str(error))
        results.append(item)
        print(json.dumps(dict(rows=rows, variant=variant, **item)), flush=True)
    return dict(rows=rows, variant=variant, source=str(cache), baseline_us=baseline,
                baseline_config=str(initial_config), candidates=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", nargs="+", type=int, default=(32768, 49152))
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select exactly one ROCm GCD")
    torch.manual_seed(379)
    records = discover(args.cache, args.rows)
    results = []
    with tempfile.TemporaryDirectory(prefix="rmsnorm-schedule-", dir=args.out.parent) as name:
        for (rows, variant), record in sorted(records.items()):
            directory = Path(name) / f"{rows}-{variant}"
            directory.mkdir()
            results.append(measure(record, rows, variant, directory))
            args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

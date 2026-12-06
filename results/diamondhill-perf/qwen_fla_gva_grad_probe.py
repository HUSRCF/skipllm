"""Measure native GVA with the replicated-head gradient rounding order."""

import argparse
import ast
from hashlib import sha256
import importlib
import inspect
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import patch

import torch

from gemm_probe import time_operator
from qwen_fla_retain_probe import make_variant, replace_once


# The upstream grouped wrappers reduce dQ, dK and dK2 before L2 normalization's
# pullback. Qwen replicates the inputs, so its backward instead reduces after it.
def preserve_head_gradients(original):
    implementation = inspect.unwrap(original)
    tree = ast.parse(dedent(inspect.getsource(implementation)))
    fn, = tree.body
    expected_name = implementation.__name__
    if not isinstance(fn, ast.FunctionDef) or fn.name != expected_name:
        raise ValueError("Unexpected FLA wrapper source")
    repeats = {"chunk_bwd_dqkwg": {"dq", "dk"}, "prepare_wy_repr_bwd": {"dk"}}[fn.name]
    matches = [node for node in fn.body if isinstance(node, ast.If) and ast.unparse(node.test) == "H != HV"]
    if len(matches) != 1 or matches[0].orelse:
        raise ValueError(f"Cannot identify the grouped gradient reduction in {fn.name}")
    assignments = matches[0].body
    if (not all(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 for stmt in assignments)
            or {ast.unparse(stmt.targets[0]) for stmt in assignments} != repeats
            or any(not ast.unparse(stmt.value).endswith(".sum(3)") for stmt in assignments)):
        raise ValueError(f"FLA changed the grouped gradient reduction in {fn.name}")
    fn.body.remove(matches[0])
    fn.decorator_list = []
    namespace = dict(implementation.__globals__)
    exec(compile(tree, inspect.getfile(implementation), "exec"), namespace)
    return namespace[expected_name]


def round_then_group(source, *, repeat_for_backward=False):
    before_backward = ("        group = v.size(2) // q.size(2)\n"
                       "        heads = q.size(2)\n")
    repeat_qk = ("        if group != 1:\n"
                 "            q = q.repeat_interleave(group, 2)\n"
                 "            k = k.repeat_interleave(group, 2)\n"
                 "            if ctx.use_qk_l2norm_in_kernel:\n"
                 "                q_rstd = q_rstd.repeat_interleave(group, 2)\n"
                 "                k_rstd = k_rstd.repeat_interleave(group, 2)\n")
    if repeat_for_backward:
        before_backward += repeat_qk
    dispatch = "        dq, dk, dv, db, dg, dh0, dA_log, ddt_bias = chunk_gated_delta_rule_bwd(\n"
    source = replace_once(source, dispatch, before_backward + dispatch)
    old = ("        if ctx.use_qk_l2norm_in_kernel:\n"
           "            dq = l2norm_bwd(q, q_rstd, dq)\n"
           "            dk = l2norm_bwd(k, k_rstd, dk)\n")
    new = ("        if group != 1:\n"
           "            dq = dq.reshape(*dq.shape[:2], heads, group, dq.size(-1)).sum(3)\n"
           "            dk = dk.reshape(*dk.shape[:2], heads, group, dk.size(-1)).sum(3)\n")
    return replace_once(source, old, ("" if repeat_for_backward else repeat_qk) + old + new)


def operations(folder):
    core = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    source = Path(core.__file__).read_text()
    baseline = make_variant(source, folder / "baseline.py")
    candidates = {name: make_grouped_op(core, source, folder / f"{name}.py", layout=name)
                  for name in ("grouped", "repeat_local", "repeat_backward")}
    return baseline, candidates, sha256(source.encode()).hexdigest()


def make_grouped_op(core, source, path, *, layout):
    repeat_backward = layout == "repeat_backward"
    candidate = make_variant(round_then_group(source, repeat_for_backward=repeat_backward), path)
    namespace = inspect.unwrap(candidate).__globals__
    if not repeat_backward:
        for operation in ("chunk_bwd_dqkwg", "prepare_wy_repr_bwd"):
            namespace[operation] = preserve_head_gradients(getattr(core, operation))
    if layout == "repeat_local":
        def local_dv(*, q, k, do, **kwargs):
            repeat = do.size(2) // q.size(2)
            return core.chunk_bwd_dv_local(q=q.repeat_interleave(repeat, 2),
                                          k=k.repeat_interleave(repeat, 2), do=do, **kwargs)

        namespace["chunk_bwd_dv_local"] = local_dv
    if layout == "matched_local":
        from fla.ops.common.chunk_o import chunk_bwd_kernel_dv_local
        import triton

        tuner = chunk_bwd_kernel_dv_local.fn
        config = triton.Config({}, num_warps=4, num_stages=3)
        cache = {}

        def local_dv(**kwargs):
            with patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", cache):
                return core.chunk_bwd_dv_local(**kwargs)

        namespace["chunk_bwd_dv_local"] = local_dv
    if layout == "paired_local":
        from qwen_fla_paired_local_probe import paired_chunk_bwd_dv_local

        namespace["chunk_bwd_dv_local"] = paired_chunk_bwd_dv_local
    return candidate


def comparison(actual, expected):
    checks = {}
    for tag, a, b in zip(("output", "dq", "dk", "dv", "dg", "dbeta"), actual, expected, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        checks[tag] = int(torch.count_nonzero(a.view(dtype) != b.view(dtype)))
    return checks


def stage_snapshot(op, run):
    namespace = inspect.unwrap(op).__globals__
    snapshots = {}

    def capture(name):
        operation = namespace[name]

        def traced(*args, **kwargs):
            result = operation(*args, **kwargs)
            components = result if isinstance(result, tuple) else (result,)
            outputs = tuple(v.detach().clone() if isinstance(v, torch.Tensor) else None for v in components)
            snapshots.setdefault(name, []).append(outputs)
            return result

        return traced

    names = ("l2norm_fwd", "chunk_gated_delta_rule_fwd_h", "chunk_bwd_dv_local",
             "chunk_gated_delta_rule_bwd_dhu", "chunk_bwd_dqkwg", "prepare_wy_repr_bwd", "l2norm_bwd")
    with patch.dict(namespace, {name: capture(name) for name in names}):
        run()
    return snapshots


def stage_mismatches(reference, trial):
    if reference.keys() != trial.keys():
        raise ValueError("Grouped and replicated DeltaNet executed different stages")
    results = {}
    for name in reference:
        checks = []
        for expected, actual in zip(reference[name], trial[name], strict=True):
            row = []
            for a, b in zip(expected, actual, strict=True):
                if a is None or b is None:
                    assert a is b
                    row.append(None)
                    continue
                if name == "l2norm_fwd":
                    b = b.repeat_interleave(2, 2)
                if a.shape != b.shape or a.dtype != b.dtype:
                    raise ValueError(f"Incomparable outputs from {name}: {a.shape}, {b.shape}")
                dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
                count = int(torch.count_nonzero(a.view(dtype) != b.view(dtype)))
                row.append(count)
            checks.append(row)
        results[name] = checks
    return results


def benchmark(batch, tokens, baseline, candidates):
    options = dict(dtype=torch.bfloat16, device="cuda", requires_grad=True)
    q, k = (torch.randn((batch, tokens, 16, 128), **options) for _ in range(2))
    v = torch.randn((batch, tokens, 32, 128), **options)
    beta = torch.rand(v.shape[:3], **options)
    g = -torch.rand(v.shape[:3], device="cuda", dtype=torch.float32, requires_grad=True) * .3
    upstream = torch.randn_like(v)
    inputs = q, k, v, g, beta

    def run(op):
        query, key = (q.repeat_interleave(2, 2), k.repeat_interleave(2, 2)) if op is baseline else (q, k)
        y, _ = op(query, key, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
        return y.detach(), *torch.autograd.grad(y, inputs, upstream)

    reference = run(baseline)
    stages = stage_snapshot(baseline, lambda: run(baseline))
    results = {}
    for name, candidate in candidates.items():
        results[name] = dict(normal=comparison(run(candidate), reference),
                             abba_microseconds=[time_operator(lambda: run(op))
                                                for op in (baseline, candidate, candidate, baseline)],
                             stages=stage_mismatches(stages, stage_snapshot(candidate, lambda: run(candidate))))
    from fla.ops.common.chunk_o import chunk_bwd_kernel_dv_local

    tuner = chunk_bwd_kernel_dv_local.fn
    run(baseline)
    config = tuner.best_config
    candidate = candidates["grouped"]
    with patch.object(tuner, "configs", [config]), patch.object(tuner, "cache", {}):
        grouped_matched_config = comparison(run(candidate), reference)
        if str(tuner.best_config) != str(config):
            raise RuntimeError("The grouped local-value kernel did not use the replicated-head configuration")
    with torch.no_grad():
        q[..., ::11] = 0
        k[..., ::7] = 0
        upstream[..., ::2].neg_()
    reference = run(baseline)
    for name, candidate in candidates.items():
        results[name]["stress"] = comparison(run(candidate), reference)
    return dict(batch=batch, tokens=tokens, candidates=results,
                grouped_matched_local_config=dict(config=str(config), mismatches=grouped_matched_config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Expose one ROCm GCD")
    torch.manual_seed(379)
    with TemporaryDirectory(prefix="skipllm-gva-head-order-") as directory:
        baseline, candidates, signature = operations(Path(directory))
        result = dict(source_sha256=signature, shapes=[])
        for batch, tokens in ((2, 192), (2, 256), (1, 1024)):
            result["shapes"].append(benchmark(batch, tokens, baseline, candidates))
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

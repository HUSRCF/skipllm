"""Test retaining the forward FLA WY representation and recurrent intermediates."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import textwrap
from unittest.mock import patch

import torch


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Could not identify one FLA source fragment for {old!r}")
    return source.replace(old, new, 1)


def load_variant(name, output):
    spec = importlib.util.spec_from_file_location(name, output)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_w_only(output):
    """Reuse the pinned library's BF16 W reduction without recomputing U."""
    stock = importlib.import_module("fla.ops.gated_delta_rule.wy_fast")
    source = Path(stock.__file__).read_text()
    kernel = source.index("def recompute_w_u_fwd_kernel(")
    kernel_end = source.index("\n\n@triton.heuristics(", kernel)
    wrapper = source.index("def recompute_w_u_fwd(\n", kernel_end)
    wrapper_end = source.index("\n\n@dispatch(", wrapper)
    kernel_source = source[:kernel_end]
    skip_start = kernel_source.index("    for i_v in range(tl.cdiv(V, BV)):\n", kernel)
    skip_end = kernel_source.index("    if USE_G:\n", skip_start)
    kernel_source = kernel_source[:skip_start] + kernel_source[skip_end:]
    wrapper_source = source[wrapper:wrapper_end]
    wrapper_source = replace_once(wrapper_source, "    u = torch.empty_like(v)\n", "")
    wrapper_source = replace_once(wrapper_source, "        u=u,\n", "        u=None,\n")
    wrapper_source = replace_once(wrapper_source, "    return w, u\n", "    return w\n")
    combined = kernel_source + "\n\n" + wrapper_source
    output.write_text(combined.replace("recompute_w_u_fwd", "recompute_w_only_fwd"))
    return load_variant("fla.ops.gated_delta_rule.wy_retained_w", output).recompute_w_only_fwd


def make_variant(source, output, *, retention="all"):
    if retention not in ("all", "state"):
        raise ValueError(f"Unknown DeltaNet retention mode {retention}")
    saved_w = "w" if retention == "all" else "None"
    source = replace_once(source, "    return g, o, A, final_state, initial_state, g_input\n",
                          f"    return g, o, A, final_state, initial_state, g_input, ({saved_w}, h, v_new)\n")
    signature = source.index("def chunk_gated_delta_rule_bwd(")
    body = source.index("    w, u = recompute_w_u_fwd(", signature)
    marker = source.rindex("):\n", signature, body)
    end = source.index("    dv = chunk_bwd_dv_local(", body)
    retained = "    else:\n        w, h, v_new = intermediates\n"
    if retention == "state":
        retained += "        w = recompute_w_only_fwd(k, v, beta, A, g, cu_seqlens, chunk_indices)\n"
    source = (source[:marker] + "    intermediates=None,\n):\n"
              + "    if intermediates is None:\n" + textwrap.indent(source[body:end], "    ")
              + retained + source[end:])
    source = replace_once(source, "g, o, A, final_state, initial_state, g_input = chunk_gated_delta_rule_fwd(",
                          "g, o, A, final_state, initial_state, g_input, intermediates = chunk_gated_delta_rule_fwd(")
    source = replace_once(source, "        ctx.save_for_backward(\n",
                          "        keep = cp_context is None and any(ctx.needs_input_grad)\n"
                          "        ctx.retained_intermediates = keep\n"
                          "        ctx.save_for_backward(\n"
                          "            *(intermediates if keep else (None, None, None)),\n")
    source = replace_once(source, "        (\n            q,\n",
                          "        (\n            w_fwd, h_fwd, v_new_fwd,\n            q,\n")
    source = replace_once(source, "            chunk_size=ctx.chunk_size,\n",
                          "            chunk_size=ctx.chunk_size,\n"
                          "            intermediates=(w_fwd, h_fwd, v_new_fwd) if ctx.retained_intermediates else None,\n")
    module_name = "fla.ops.gated_delta_rule.chunk_retained"
    if retention == "state":
        make_w_only(output.with_name("wy_retained_w.py"))
        source = "from fla.ops.gated_delta_rule.wy_retained_w import recompute_w_only_fwd\n" + source
        module_name += "_state"
    output.write_text(source)
    module = load_variant(module_name, output)
    return module.chunk_gated_delta_rule


@contextmanager
def retained_delta_scope(blocks, *, track=True, retention="all"):
    """Switch the fitted FLA kernels in this process and retain dispatch counts."""
    from native_reader_qwen35_pilot import qwen_kernels

    stock = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    source = Path(stock.__file__).read_bytes()
    owners = [(block, "chunk_gated_delta_rule") for block in blocks
              if hasattr(block, "in_proj_qkv") and hasattr(block, "chunk_gated_delta_rule")]
    if not owners:
        owners = [(qwen_kernels, "torch_chunk_gated_delta_rule")]
    if any(not getattr(owner, name).__module__.startswith("fla.") for owner, name in owners):
        raise RuntimeError("Retaining intermediates requires the native FLA baseline")
    calls = Counter()
    with tempfile.TemporaryDirectory(prefix="skipllm-fla-retention-") as folder, ExitStack() as stack:
        retained = make_variant(source.decode(), Path(folder) / "chunk_retained.py", retention=retention)

        def audited(q, *args, **kwargs):
            if torch.is_grad_enabled():
                calls[tuple(q.shape)] += 1
            return retained(q, *args, **kwargs)

        def select(enabled):
            for owner, name, original in originals:
                candidate = audited if track else retained
                setattr(owner, name, candidate if enabled else original)

        originals = [(owner, name, getattr(owner, name)) for owner, name in owners]
        for owner, name, original in originals:
            stack.enter_context(patch.object(owner, name, original))
        yield select, calls, hashlib.sha256(source).hexdigest()


def main():
    from gemm_probe import time_operator
    from qwen_fla_chunk_probe import call, compare, inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retention", choices=("all", "state"), default="all")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    original = Path(module.__file__).read_bytes()
    modified = make_variant(original.decode(), args.out.with_suffix(".py"), retention=args.retention)
    report = {"source_sha256": hashlib.sha256(original).hexdigest(), "retention": args.retention, "batches": []}
    for batch, length in ((8, 512), (4, 512)):
        source, gradient = inputs(batch, length, 379)
        def baseline():
            return call(source, gradient, 64, False, False)

        def retained():
            return call(source, gradient, 64, False, False, operation=modified)

        reference, replay = baseline(), retained()
        errors = compare(replay, reference)
        hashes_match = all(torch.equal(a, b) for a, b in zip(reference, replay, strict=True))
        times = [time_operator(baseline), time_operator(retained), time_operator(baseline)]
        report["batches"].append({"batch": batch, "length": length, "baseline_us": [times[0], times[2]],
                                  "retained_us": times[1], "values_exact": hashes_match, "relative_l2": errors})
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()

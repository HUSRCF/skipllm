"""Test retaining the forward FLA WY representation and recurrent intermediates."""

import argparse
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import textwrap

import torch

from gemm_probe import time_operator
from qwen_fla_chunk_probe import call, compare, inputs


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Could not identify one FLA source fragment for {old!r}")
    return source.replace(old, new, 1)


def make_variant(source, output):
    source = replace_once(source, "    return g, o, A, final_state, initial_state, g_input\n",
                          "    return g, o, A, final_state, initial_state, g_input, (w, h, v_new)\n")
    signature = source.index("def chunk_gated_delta_rule_bwd(")
    body = source.index("    w, u = recompute_w_u_fwd(", signature)
    marker = source.rindex("):\n", signature, body)
    end = source.index("    dv = chunk_bwd_dv_local(", body)
    source = (source[:marker] + "    intermediates=None,\n):\n"
              + "    if intermediates is None:\n" + textwrap.indent(source[body:end], "    ")
              + "    else:\n        w, h, v_new = intermediates\n" + source[end:])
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
    output.write_text(source)
    spec = importlib.util.spec_from_file_location("fla.ops.gated_delta_rule.chunk_retained", output)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.chunk_gated_delta_rule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    module = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    original = Path(module.__file__).read_bytes()
    modified = make_variant(original.decode(), args.out.with_suffix(".py"))
    report = {"source_sha256": hashlib.sha256(original).hexdigest(), "batches": []}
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

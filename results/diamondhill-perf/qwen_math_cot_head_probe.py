"""Replay the masked CoT vocabulary loss with the real Qwen3.5 head dimensions."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from gemm_probe import time_operator
from native_reader_qwen35_pilot import student_terms
from qwen_sparse_kl_train_probe import GroupedLoss


def sparse_terms(hidden, weight, ids, logp, gold):
    logits = F.linear(hidden, weight)
    ce, kl, student_logp = GroupedLoss.apply(logits, ids, logp, gold, True)
    expected = (logp.exp() * (logp - student_logp)).sum(-1)
    return ce, kl, expected


def baseline_terms(hidden, weight, ids, logp, gold):
    return student_terms(hidden, weight, ids, logp, gold, True, True)


def load_batch(path):
    with np.load(path, allow_pickle=False) as source:
        tokens, mask = source["tokens"], source["loss_mask"]
        indexes, ids, logp = source["target_indices"], source["teacher_ids"], source["teacher_logp"]
        if tokens.shape != (8, 513) or mask.shape != (8, 512) or not np.array_equal(indexes, np.flatnonzero(mask)):
            raise ValueError("The targets must match the supplied teacher row order")
        targets = tokens[:, 1:][mask]
    if ids.shape != (targets.size, 64) or logp.shape != (targets.size, 65):
        raise ValueError("Expected one teacher Top-64 plus tail for each gold token")
    return tuple(torch.as_tensor(value, device="cuda", dtype=dtype) for value, dtype in (
        (indexes, torch.long), (ids, torch.long), (logp, torch.float32), (targets, torch.long),
    ))


def evaluate(terms, joint, chunk, states, weight, indexes, teacher_ids, teacher_logp, targets, *, bucket=0):
    selected = [value.flatten(0, 1).index_select(0, indexes) for value in states]
    results = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, targets.numel(), chunk):
            sl = slice(start, start + chunk)
            data = teacher_ids[sl], teacher_logp[sl], targets[sl]
            hidden = tuple(value[sl] for value in selected)
            count = data[-1].numel()
            padding = (-count % bucket) if bucket else 0
            if padding:
                hidden = tuple(F.pad(value, (0, 0, 0, padding)) for value in hidden)
                data = tuple(torch.cat((value, value[:1].expand(padding, *value.shape[1:]))) for value in data)
            if joint:
                states_joint = torch.cat(hidden)
                terms_joint = terms(states_joint, weight, *(torch.cat((value, value)) for value in data))
                columns = tuple(tensor for value in terms_joint for tensor in value.chunk(2))
                # ce deep/short, KL deep/short, expected KL deep/short
            else:
                separate = (terms(value, weight, *data) for value in hidden)
                columns = tuple(tensor for pair in zip(*separate, strict=True) for tensor in pair)
            results.append(torch.stack([value[:count] for value in columns], dim=1))
    values = torch.cat(results)
    ce_deep, ce_short, kl_deep, kl_short, _, _ = values.unbind(1)
    loss = (.3 * ce_deep + .7 * kl_deep + .25 * (.3 * ce_short + .7 * kl_short)).mean()
    gradients = torch.autograd.grad(loss, (*states, weight))
    return loss.detach(), values.detach(), gradients


def gradient_error(expected, actual):
    norm = torch.zeros((), device=expected.device)
    difference = torch.zeros_like(norm)
    for before, after in zip(expected.flatten().split(2**22), actual.flatten().split(2**22), strict=True):
        baseline = before.float()
        norm += baseline.square().sum()
        difference += (after.float() - baseline).square().sum()
    return float((difference / norm).sqrt())


def run_window(name, batch, states, weight, compiled, mask):
    indexes, ids, logp, gold = batch
    configurations = [
        ("eager-separate-512", baseline_terms, False, 512),
        ("compiled-separate-512", compiled, False, 512),
        ("compiled-joint-512", compiled, True, 512),
        ("sparse-joint-512", sparse_terms, True, 512),
    ]
    if gold.numel() > 512:
        configurations.extend((("compiled-joint-all", compiled, True, gold.numel()),
                               ("sparse-joint-all", sparse_terms, True, gold.numel())))
    output = []
    reference = None
    for mode, terms, joint, chunk in configurations:
        def project():
            return evaluate(terms, joint, chunk, states, weight, indexes, ids, logp, gold)

        loss, values, gradients = project()
        if reference is None:
            reference = loss, values, gradients
        baseline_loss, baseline_values, baseline_gradients = reference
        errors = (values - baseline_values).abs().amax(0)
        if not torch.isfinite(values).all() or not all(torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError(f"Non-finite cost or gradient in {name} / {mode}")
        if any(torch.count_nonzero(g.flatten(0, 1)[~mask]) for g in gradients[:2]):
            raise ArithmeticError("An unselected hidden token received a vocabulary gradient")
        measured = {"window": name, "mode": mode, "tokens": gold.numel(), "head_chunk": chunk,
                    "loss": float(loss), "loss_delta": float(loss - baseline_loss),
                    "ce_max_delta": float(errors[:2].max()), "kl_max_delta": float(errors[2:4].max()),
                    "route_target_max_delta": float(((values[:, 5] - values[:, 4])
                                                      - (baseline_values[:, 5] - baseline_values[:, 4])).abs().max()),
                    "gradient_relative_l2": {
                        label: gradient_error(a, b) for label, a, b in
                        zip(("deep_hidden", "short_hidden", "shared_head"), baseline_gradients, gradients, strict=True)
                    }}
        del loss, values, gradients
        idle = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        measured["forward_backward_ms"] = time_operator(project) / 1000
        measured["extra_peak_allocated_gib"] = (torch.cuda.max_memory_allocated() - idle) / 2**30
        output.append(measured)
        print(json.dumps(measured, allow_nan=False), flush=True)
    return output


def run_ragged(batch, states, weight):
    from torch._dynamo.backends.registry import lookup_backend

    source = lookup_backend("inductor")
    report = {}
    for name, dynamic, bucket in (("static", False, 0), ("dynamic", True, 0), ("bucket128", False, 128)):
        torch._dynamo.reset()
        compiled_graphs = 0

        def compile_graph(graph, inputs):
            nonlocal compiled_graphs
            compiled_graphs += 1
            return source(graph, inputs)

        compiled = torch.compile(baseline_terms, backend=compile_graph, fullgraph=True, dynamic=dynamic)
        rows = []
        for count in (71, 117, 463, 512, 987, 1017, 1063, 1095):
            panel = tuple(value[:count] for value in batch)

            def apply():
                return evaluate(compiled, True, count, states, weight, *panel, bucket=bucket)

            control_loss, control_terms, control_grads = evaluate(
                baseline_terms, True, count, states, weight, *panel)
            torch.cuda.synchronize()
            graphs_before = compiled_graphs
            tick = time.monotonic()
            loss, terms, grads = apply()
            torch.cuda.synchronize()
            first_ms = (time.monotonic() - tick) * 1000
            row = {"tokens": count, "projected_rows": 2 * (count + (-count % bucket if bucket else 0)),
                   "new_graphs": compiled_graphs - graphs_before, "first_ms": first_ms,
                   "loss_delta": float(loss - control_loss),
                   "terms_max_delta": float((terms - control_terms).abs().max()),
                   "shared_head_relative_l2": gradient_error(control_grads[2], grads[2])}
            del loss, terms, grads, control_loss, control_terms, control_grads
            row["steady_ms"] = time_operator(apply) / 1000
            rows.append(row)
            print(json.dumps({"mode": name, **row}, allow_nan=False), flush=True)
        report[name] = {"compiled_graphs": compiled_graphs, "windows": rows}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ragged", action="store_true")
    args = parser.parse_args()
    if not torch.version.hip or torch.cuda.device_count() != 1:
        parser.error("Select one ROCm GCD")
    torch.manual_seed(379)
    torch.backends.cuda.preferred_blas_library("cublaslt")
    batch = load_batch(args.data)
    states = tuple(torch.randn((8, 512, 1024), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                   for _ in range(2))
    weight = torch.empty((248320, 1024), device="cuda", dtype=torch.float32).normal_(std=1024 ** -.5)
    weight.requires_grad_()
    compiled = torch.compile(baseline_terms, fullgraph=True, dynamic=False)
    report = {"data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "gold_outside_topk": int((batch[1] != batch[3][:, None]).all(1).sum())}
    if args.ragged:
        with torch._dynamo.config.patch(recompile_limit=32):
            report["ragged"] = run_ragged(batch, states, weight)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        return
    report["windows"] = {}
    for name, window in (("full-chunk", slice(0, 512)), ("tail", slice(1024, None)), ("all", slice(None))):
        selected = tuple(value[window] for value in batch)
        mask = torch.zeros(4096, device="cuda", dtype=torch.bool)
        mask[selected[0]] = True
        with torch._dynamo.config.patch(recompile_limit=24):
            report["windows"][name] = run_window(name, selected, states, weight, compiled, mask)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

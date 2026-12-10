"""Benchmark compact hard cross-entropy for the 9B SFT vocabulary."""

import argparse
import importlib
import json
import os
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from triton.language.extra import libdevice


VOCABULARY = 248320


@triton.jit
def hard_ce_gradient(logits, gold, maximum, log_sum, upstream, result, voc: tl.constexpr,
                     tile: tl.constexpr, explicit: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    ix = row * voc + col
    score = tl.load(logits + ix, col < voc, other=0).to(tl.float32)
    target = tl.load(gold + row).to(tl.int32)
    grad = tl.load(upstream + row)
    negative_upstream = tl.where(target == -100, 0.0, -grad)
    logp = (score - tl.load(maximum + row)) - tl.load(log_sum + row)
    incoming = tl.where(col == target, negative_upstream, 0.0)
    probability = libdevice.exp(logp)
    if explicit == "all-fma":
        output = tl.fma(-probability, negative_upstream, incoming)
    elif explicit == "asm":
        # Prevent reassociation of 0 - p * g into -p * g for signed zero.
        output = tl.inline_asm_elementwise(
            "v_mul_f32 $0, $1, $2\n\tv_sub_f32 $0, $3, $0",
            constraints="=&v,v,v,v", args=[probability, negative_upstream, incoming], dtype=tl.float32,
            is_pure=True, pack=1,
        )
    else:
        output = incoming - probability * negative_upstream
        output = tl.where(output == 0, 0.0, output)
        if explicit == "gold-fma":
            # Match ATen's single rounding when the two gold terms nearly cancel.
            gold_output = tl.fma(-probability, negative_upstream, negative_upstream)
            output = tl.where(col == target, gold_output, output)
    tl.store(result + ix, output, col < voc)


class CompactHardCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, gold, tile, explicit, targets=False):
        result, maximum, log_sum, auxiliary = loss_and_statistics(logits, gold, targets)
        ctx.save_for_backward(logits, gold, maximum, log_sum)
        ctx.tile = tile
        ctx.explicit = explicit
        if targets:
            ctx.mark_non_differentiable(*auxiliary)
            return result, *auxiliary
        return result

    @staticmethod
    def backward(ctx, upstream, *_):
        result = emit_gradient(*ctx.saved_tensors, upstream, ctx.tile, ctx.explicit)
        return (result,) + (None,) * (len(ctx.needs_input_grad) - 1)


def loss_and_statistics(logits, gold, targets):
    if logits.dim() != 2 or logits.dtype != torch.bfloat16 or not logits.is_contiguous():
        raise ValueError("Expected a contiguous two-dimensional BF16 projection")
    scores = logits.float()
    logp = F.log_softmax(scores, dim=-1)
    result = F.nll_loss(logp, gold, reduction="none")
    if targets:
        from native_reader_qwen35_pilot import grouped_log_probs

        top_values, top_ids = scores.topk(64, sorted=False)
        maximum, top_index = top_values.max(dim=-1, keepdim=True)
        indices = top_ids.gather(-1, top_index)
        teacher_logp, _ = grouped_log_probs(scores, top_ids)
        auxiliary = (top_ids, teacher_logp)
    else:
        maximum, indices = logits.max(dim=-1, keepdim=True)
        auxiliary = ()
    log_sum = -logp.gather(-1, indices).flatten()
    return result, maximum.float().flatten(), log_sum, auxiliary


def emit_gradient(logits, gold, maximum, log_sum, upstream, tile, explicit):
    result = torch.empty_like(logits)
    rows, columns = logits.shape
    if rows:
        hard_ce_gradient[(rows, triton.cdiv(columns, tile))](
            logits, gold.contiguous(), maximum, log_sum, upstream.contiguous(), result,
            columns, tile, explicit, num_warps=4, enable_fp_fusion=False,
        )
    return result


@triton.jit
def restore_logsoftmax_inputs(logits, gold, maximum, log_sum, upstream, logp, dl, voc: tl.constexpr,
                              tile: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    index = row * voc + col
    score = tl.load(logits + index, col < voc, other=0.0).to(tl.float32)
    value = (score - tl.load(maximum + row)) - tl.load(log_sum + row)
    incoming = tl.where(col == tl.load(gold + row), -tl.load(upstream + row), 0.0)
    tl.store(logp + index, value, col < voc)
    tl.store(dl + index, incoming, col < voc)


def restore_native_inputs(logits, gold, maximum, log_sum, upstream, tile):
    logp = torch.empty_like(logits, dtype=torch.float32)
    delta = torch.empty_like(logp)
    rows, columns = logits.shape
    if rows:
        restore_logsoftmax_inputs[(rows, triton.cdiv(columns, tile))](
            logits, gold.contiguous(), maximum, log_sum, upstream.contiguous(), logp, delta,
            columns, tile, num_warps=4, enable_fp_fusion=False,
        )
    return logp, delta


def diagnose_gradient(logits, gold, maximum, log_sum, upstream, actual, tile):
    native_logp, native_delta = restore_native_inputs(logits, gold, maximum, log_sum, upstream, tile)
    reference_logp = F.log_softmax(logits.float(), dim=-1)
    backward = torch.ops.aten._log_softmax_backward_data
    reference = backward(native_delta, reference_logp, -1, torch.float32).bfloat16()
    restored = backward(native_delta, native_logp, -1, torch.float32).bfloat16()
    different = actual != reference
    rows, cols = different.nonzero(as_tuple=True)
    original_p = reference_logp[rows, cols]
    reconstructed_p = native_logp[rows, cols]
    negate_upstream = -upstream[rows]
    incoming = torch.where(cols == gold[rows], negate_upstream, 0.0)
    with_prob = original_p.exp()
    expected = reference[rows, cols]
    gold_fma = torch.addcmul(incoming, -with_prob, negate_upstream).bfloat16()
    split = (incoming - with_prob * negate_upstream).bfloat16()
    sample = list(zip(*(tensor[:3].tolist()
                        for tensor in (logits[rows, cols].float(), maximum[rows], log_sum[rows],
                                       original_p, reconstructed_p, upstream[rows], cols == gold[rows],
                                       actual[rows, cols].float(), expected.float()))))
    return dict(
        rows=gold.numel(),
        elements=reference.numel(),
        bit_changes=int((actual.view(torch.int16) != reference.view(torch.int16)).sum()),
        value_changes=rows.numel(),
        gold_changes=int((cols == gold[rows]).sum()),
        rebuilt_logp_bit_changes=int((native_logp.view(torch.int32) != reference_logp.view(torch.int32)).sum()),
        rebuilt_logp_changes_on_bad_gradients=int((original_p != reconstructed_p).sum()),
        native_value_changes=int((restored != reference).sum()),
        native_bit_changes=int((restored.view(torch.int16) != reference.view(torch.int16)).sum()),
        torch_exp_split_matches=int((split == expected).sum()),
        torch_exp_fma_matches=int((gold_fma == expected).sum()),
        examples=sample,
    )


class RecomputedProjectionCE(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, hidden, weight, gold, tile, explicit, targets):
        result, maximum, log_sum, auxiliary = loss_and_statistics(F.linear(hidden, weight), gold, targets)
        ctx.save_for_backward(hidden, weight, gold, maximum, log_sum)
        ctx.tile = tile
        ctx.explicit = explicit
        if targets:
            ctx.mark_non_differentiable(*auxiliary)
            return result, *auxiliary
        return result

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, upstream, *_):
        hidden, weight, gold, maximum, log_sum = ctx.saved_tensors
        needs_hidden, needs_weight = ctx.needs_input_grad[:2]
        with torch.enable_grad():
            hidden = hidden.detach().requires_grad_(needs_hidden)
            weight = weight.detach().requires_grad_(needs_weight)
            logits = F.linear(hidden, weight)
        gradient = emit_gradient(logits, gold, maximum, log_sum, upstream, ctx.tile, ctx.explicit)
        inputs = [tensor for tensor in (hidden, weight) if tensor.requires_grad]
        gradients = iter(torch.autograd.grad(logits, inputs, gradient))
        return next(gradients) if needs_hidden else None, next(gradients) if needs_weight else None, None, None, None, None


def forward_backward(logits, labels, scale, mode, *, events=None):
    logits = logits.detach().requires_grad_()
    if events is not None:
        events[0].record()
    if mode == "eager":
        ce = F.cross_entropy(logits.float(), labels, reduction="none")
    elif mode == "checkpoint":
        from torch.utils.checkpoint import checkpoint

        ce = checkpoint(lambda value: F.cross_entropy(value.float(), labels, reduction="none"),
                        logits, use_reentrant=False)
    else:
        ce = CompactHardCE.apply(logits, labels, *mode)
    if events is not None:
        events[1].record()
    grad, = torch.autograd.grad(ce, logits, grad_outputs=scale)
    if events is not None:
        events[2].record()
    return ce.detach(), grad


def check(mode, rows, kind, *, seed):
    random = torch.Generator(device="cuda").manual_seed(seed)
    scores = (torch.randn((rows, VOCABULARY), generator=random, device="cuda") * 3).bfloat16()
    labels = torch.randint(VOCABULARY, size=(rows,), generator=random, device="cuda")
    scale = torch.randn(rows, generator=random, device="cuda") * 1e-5
    if kind == "near_cancellation":
        scores.fill_(-20)
        row = torch.arange(rows, device="cuda")
        scores[row, labels] = 31.0
        runner_up = (31.0 - torch.linspace(4, 19, rows, device="cuda")).bfloat16()
        scores[row, (labels + 1) % VOCABULARY] = runner_up
        scale.fill_(8.641975000500679e-05)
    elif kind == "stress":
        scores[::4, 0] = 95
        scores[1::4] = -20
        scores[2::4, -90:] = 16
        scores[3::4] = torch.linspace(-96, 96, VOCABULARY, device="cuda")
        labels[::6] = 0
        labels[1::6] = -100
        labels[2::6] = VOCABULARY - 1
        scale[3::7] = 0
    ce, gradient = forward_backward(scores, labels, scale, "eager")
    actual, actual_gradient = forward_backward(scores, labels, scale, mode)
    bits_expected, bits_actual = gradient.view(torch.int16), actual_gradient.view(torch.int16)
    return dict(
        rows=rows, input=kind, seed=seed, mode=mode,
        ce_bit_differences=int((actual.view(torch.int32) != ce.view(torch.int32)).sum()),
        gradient_bit_differences=int((bits_expected != bits_actual).sum()),
        gradient_value_differences=int((gradient != actual_gradient).sum()),
        gradient_values=gradient.numel(),
    )


def timed(case, mode):
    for _ in range(4):
        forward_backward(*case, mode)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    samples = []
    for _ in range(8):
        forward_backward(*case, mode, events=events)
        events[2].synchronize()
        samples.append([events[i].elapsed_time(events[i + 1]) for i in (0, 1)])
    return dict(mode=mode, forward_ms=median(row[0] for row in samples),
                backward_ms=median(row[1] for row in samples),
                total_ms=median(sum(row) for row in samples),
                peak_extra_bytes=torch.cuda.max_memory_allocated() - baseline)


def check_projection(rows, mode):
    from qwen_math_cot_sft import ce_only_terms, deep_ce_and_targets
    from torch.utils.checkpoint import checkpoint

    hidden = (torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    weight = (torch.randn(VOCABULARY, 4096, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_()
    labels = torch.randint(VOCABULARY, (rows,), device="cuda")
    upstream = torch.rand(rows, device="cuda") * 1e-5
    audits = []
    for targets, terms in ((False, ce_only_terms), (True, deep_ce_and_targets)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference = checkpoint(terms, hidden, weight, labels, use_reentrant=False)
            retain = CompactHardCE.apply(F.linear(hidden, weight), labels, *mode, targets)
            recompute = RecomputedProjectionCE.apply(hidden, weight, labels, *mode, targets)
        reference = reference if targets else (reference,)
        reference_gradients = torch.autograd.grad(reference[0], (hidden, weight), upstream)
        for arm, output in (("retain", retain), ("recompute", recompute)):
            output = output if targets else (output,)
            gradients = torch.autograd.grad(output[0], (hidden, weight), upstream)
            losses_equal = all(torch.equal(a, b) for a, b in zip(reference, output, strict=True))
            counts = [int((a.view(torch.int16) != b.view(torch.int16)).sum())
                      for a, b in zip(reference_gradients, gradients, strict=True)]
            audit = dict(rows=rows, targets=targets, arm=arm, losses_equal=losses_equal,
                         gradient_bit_differences=counts)
            audits.append(audit)
    return audits


def check_accumulation():
    from qwen_math_cot_sft import ce_only_terms, deep_ce_and_targets, short_kl_terms, short_kl_from_logits
    from torch.utils.checkpoint import checkpoint

    widths = (128, 71)
    weight = (torch.randn(VOCABULARY, 4096, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_()
    hidden = [(torch.randn(sum(widths), 4096, device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
              for _ in range(3)]
    gold = torch.randint(VOCABULARY, (sum(widths),), device="cuda")

    def evaluate(retains, oracle, use_compact):
        order = []
        pieces = {}

        def observed_weight(key):
            view = weight.view_as(weight)

            def receive(gradient):
                order.append(key)
                pieces[key] = gradient.reshape(-1)[::65537].clone()

            view.register_hook(receive)
            return view

        def chunk(branch, offset, part, *extra):
            x = hidden[branch][part]
            view = observed_weight((branch, offset))
            labels = gold[part]
            if branch == 1:
                term = lambda logits, ids, target: short_kl_from_logits(logits.float(), ids, target, labels)
                if retains:
                    return checkpoint(term, F.linear(x, view), *extra, use_reentrant=False)
                return checkpoint(short_kl_terms, x, view, *extra, labels, use_reentrant=False)
            teacher = branch == 0
            if use_compact:
                if retains:
                    return CompactHardCE.apply(F.linear(x, view), labels, 2048, False, teacher)
                return RecomputedProjectionCE.apply(x, view, labels, 2048, False, teacher)
            if retains:
                if teacher:
                    from qwen_math_cot_sft import deep_ce_targets_from_logits

                    loss = lambda x: deep_ce_targets_from_logits(x.float(), labels)
                else:
                    loss = lambda x: F.cross_entropy(x.float(), labels, reduction="none")
                return checkpoint(loss, F.linear(x, view), use_reentrant=False)
            return checkpoint(deep_ce_and_targets if teacher else ce_only_terms,
                              x, view, labels, use_reentrant=False)

        parts = [slice(0, widths[0]), slice(widths[0], sum(widths))]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            def deep_and_short(offset, part):
                ce, ids, logp = chunk(0, offset, part)
                short, kl = chunk(1, offset, part, ids, logp)
                return ce, short, kl

            prepared = [deep_and_short(i, part) for i, part in enumerate(parts)] if oracle else None
            losses = []
            for offset, part in enumerate(parts):
                d, s, k = prepared[offset] if prepared is not None else deep_and_short(offset, part)
                i = chunk(2, offset, part)
                losses.append(0.35 * d + 0.50 * i + 0.15 * (0.50 * s + 0.50 * k))
            loss = torch.cat(losses).sum() * 1e-5
        grad = torch.autograd.grad(loss, (weight, *hidden))
        return loss.detach(), grad, pieces, order

    result = []
    for retain in (True, False):
        for oracle in (False, True):
            a, b = (evaluate(retain, oracle, compact) for compact in (False, True))
            changes = [int((reference.view(torch.int16) != candidate.view(torch.int16)).sum())
                       for reference, candidate in zip(a[1], b[1], strict=True)]
            result.append(dict(retained_projection=retain, oracle_order=oracle,
                               loss_value_equal=torch.equal(a[0],b[0]), gradient_bit_differences=changes,
                               contribution_samples_equal=all(torch.equal(a[2][key], b[2][key]) for key in a[2]),
                               reference_accumulation_order=a[3], candidate_accumulation_order=b[3]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--full-projection", action="store_true")
    parser.add_argument("--accumulation-only", action="store_true")
    args = parser.parse_args()
    with importlib.import_module("run-diamondhill").lease_group((args.device,)):
        os.environ["ROCR_VISIBLE_DEVICES"] = str(args.device)
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected a single reserved DiamondHill GCD")
        if args.accumulation_only:
            torch.manual_seed(381)
            result = check_accumulation()
            args.out.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result), flush=True)
            return
        modes = [(tile, arithmetic) for tile in (1024, 2048, 4096)
                 for arithmetic in (False, "asm", "gold-fma", "all-fma")]
        results = dict(checks=[], timings={})
        for mode in modes:
            for rows in (1, 17, 71, 128):
                for kind in ("normal", "stress", "near_cancellation"):
                    results["checks"].append(check(mode, rows, kind, seed=637))
            args.out.write_text(json.dumps(results, indent=2) + "\n")
        survivors = [m for m in modes if all(
            r["ce_bit_differences"] == 0 and r["gradient_value_differences"] == 0
            for r in results["checks"] if r["mode"] == m
        )]
        torch.manual_seed(1159)
        for rows in (17, 71, 128):
            case = (torch.randn(rows, VOCABULARY, device="cuda", dtype=torch.bfloat16),
                    torch.randint(VOCABULARY, size=(rows,), device="cuda"),
                    torch.rand(rows, device="cuda") * 1e-5)
            options = ["checkpoint", *survivors, "eager", *survivors[::-1], "checkpoint"]
            results["timings"][rows] = [timed(case, mode) for mode in options]
        if args.full_projection:
            mode = (2048, "gold-fma")
            if mode not in survivors:
                raise RuntimeError("The 2048-element candidate failed the loss and gradient check")
            results["projection"] = [row for rows in (17, 71, 128) for row in check_projection(rows, mode)]
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(dict(passing=survivors, timings=results["timings"])), flush=True)


if __name__ == "__main__":
    main()

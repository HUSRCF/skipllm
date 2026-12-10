"""Combine the verified operators in a private copy of the DP4 SFT entry."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one match for {old!r}")
    source = source.replace(old, new)


replace_once(
    "            return checkpoint(PROJECTED_VOCAB_LOSSES[loss], logits, *args, use_reentrant=False)",
    """            compact = getattr(raw_model, "benchmark_compact_loss", None)
            if compact is not None:
                hard_ce, grouped_kl, counts = compact
                batch_type = "math" if is_math_batch else "replay"
                key = f"{batch_type}/{loss.__name__}"
                counts[key] = counts.get(key, 0) + 1
                if loss is short_kl_terms:
                    return grouped_kl.apply(logits, *(tensor.contiguous() for tensor in args))
                gold, = args
                return hard_ce.apply(logits, gold, 2048, "gold-fma", loss is deep_ce_and_targets)
            return checkpoint(PROJECTED_VOCAB_LOSSES[loss], logits, *args, use_reentrant=False)""",
)
replace_once(
    "    raw_model = raw_model.to(device=device, dtype=dtype).train()",
    """    raw_model = raw_model.to(device=device, dtype=dtype).train()
    combined = os.environ.get("BENCHMARK_COMBINED_OPERATORS") == "1"
    compact_loss = combined and os.environ.get("BENCHMARK_COMPACT_LOSS", "1") == "1"
    operator_counts = {}
    if combined:
        if not (torch.version.hip and dtype == torch.bfloat16 and a.benchmark_warmup is not None):
            raise ValueError("Combined operator probe requires a timed ROCm BF16 run")
        from rms_training import install_rms
        from swiglu_training import install_swiglu

        operator_counts["rms"] = install_rms(raw_model)
        operator_counts["swiglu"] = install_swiglu(raw_model, dtype)
    if compact_loss:
        from hard_ce_probe import CompactHardCE
        from qwen_sparse_kl_train_probe import ClampedGroupedLoss

        operator_counts["compact_loss"] = {}
        raw_model.benchmark_compact_loss = CompactHardCE, ClampedGroupedLoss, operator_counts["compact_loss"]""",
)
replace_once(
    '        design["paired_replay_vocab_forward"] = True',
    '''        design["paired_replay_vocab_forward"] = True
    if combined:
        design["benchmark_combined_operators"] = sorted(operator_counts)''',
)
replace_once("    replay_events = []", "    replay_events = []\n    math_events = []")
replace_once(
    "            timed_start = time.monotonic()",
    """            for counts in operator_counts.values():
                counts.clear()
            timed_start = time.monotonic()""",
)
replace_once(
    "        for group in groups:\n",
    """        if timed_start is not None:
            math_start = torch.cuda.Event(enable_timing=True)
            math_stop = torch.cuda.Event(enable_timing=True)
            math_start.record()
        for group in groups:
""",
)
replace_once(
    "        # Only the final replay microbatch synchronizes the DDP gradients.",
    """        if timed_start is not None:
            math_stop.record()
            math_events.append((step, math_start, math_stop))

        # Only the final replay microbatch synchronizes the DDP gradients.""",
)
replace_once(
    '        write_json(a.out / f"benchmark-forward-rank-{rank}.json", [',
    '''        if combined:
            write_json(a.out / f"benchmark-combined-calls-rank-{rank}.json", operator_counts)
        write_json(a.out / f"benchmark-math-rank-{rank}.json", [
            dict(step=step, elapsed_ms=start.elapsed_time(stop)) for step, start, stop in math_events
        ])
        write_json(a.out / f"benchmark-forward-rank-{rank}.json", [''',
)
compile(source, str(path), "exec")
path.write_text(source)

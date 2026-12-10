"""Add event timing and an isolated vocabulary backward candidate to a run copy."""

import instrument_replay_memory
from instrument import replace_once, trainer

replace_once(
    trainer,
    "from torch.utils.checkpoint import checkpoint\n",
    """from torch.utils.checkpoint import checkpoint

COMPACT_REPLAY_LOSS = os.environ.get("COMPACT_REPLAY_LOSS") == "1"
if COMPACT_REPLAY_LOSS:
    from hard_ce_probe import CompactHardCE
    from qwen_sparse_kl_train_probe import ClampedGroupedLoss
""",
)
replace_once(
    trainer,
    "        if retain_projection or offset + hidden.size(0) <= retain_replay_rows:\n",
    """        if (COMPACT_REPLAY_LOSS and not is_math_batch and raw_model.is_dynamic
                and offset + hidden.size(0) <= retain_replay_rows):
            logits = F.linear(hidden, weight)
            if loss is short_kl_terms:
                indices, target, gold = args
                return ClampedGroupedLoss.apply(logits, indices.contiguous(), target.contiguous(), gold.contiguous())
            gold, = args
            return CompactHardCE.apply(logits, gold, 2048, "gold-fma", loss is deep_ce_and_targets)
        if retain_projection or offset + hidden.size(0) <= retain_replay_rows:
""",
)
replace_once(
    trainer,
    "    timed_start = None\n\n    for step in range(start_step, total_steps + 1):\n",
    """    timed_start = None
    phase_events = []

    def mark(label, micro=None):
        if timed_start is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            phase_events.append((step, micro, label, event))

    for step in range(start_step, total_steps + 1):
""",
)
replace_once(trainer, "        opt.zero_grad(set_to_none=not a.retain_grad_buckets)\n",
             "        mark(\"start\")\n        opt.zero_grad(set_to_none=not a.retain_grad_buckets)\n")
replace_once(trainer, "        for group in groups:\n", "        mark(\"math-start\")\n        for group in groups:\n")
replace_once(trainer, "        # Only the final replay microbatch", "        mark(\"math-end\")\n        # Only the final replay microbatch")
replace_once(trainer, "                fw_arr = torch.as_tensor",
             "                mark(\"replay-start\", micro)\n                fw_arr = torch.as_tensor")
replace_once(trainer, "                (loss / replay_count if replay_count > 1 else loss).backward()\n",
             "                mark(\"replay-backward\", micro)\n"
             "                (loss / replay_count if replay_count > 1 else loss).backward()\n"
             "                mark(\"replay-end\", micro)\n")
replace_once(trainer, "        if a.zero_allgather:\n            grad_norm",
             "        mark(\"clip-start\")\n        if a.zero_allgather:\n            grad_norm")
replace_once(trainer, "        opt.step()\n", "        mark(\"optimizer-start\")\n        opt.step()\n        mark(\"optimizer-end\")\n")
replace_once(
    trainer,
    '        write_json(a.out / f"benchmark-replay-memory-rank-{rank}.json", replay_forward_memory)\n',
    '''        event_zero = phase_events[0][-1]
        write_json(a.out / f"benchmark-phases-rank-{rank}.json", [
            dict(step=s, microbatch=micro, label=label, offset_ms=event_zero.elapsed_time(event))
            for s, micro, label, event in phase_events
        ])
        write_json(a.out / f"benchmark-replay-memory-rank-{rank}.json", replay_forward_memory)
''',
)

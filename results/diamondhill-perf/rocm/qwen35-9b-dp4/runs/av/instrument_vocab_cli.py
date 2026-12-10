"""Add a counter to the production fused kernel and instrument normal training."""

import instrument_long_replay
from instrument import replace_once, trainer


replace_once(
    trainer,
    "    phase_events = []\n",
    """    phase_events = []
    fused_replay_counts = {}
    if a.fused_replay_vocab_gradient:
        import qwen_replay_vocab

        replay_accumulate = qwen_replay_vocab._accumulate_weight_gradient

        def count_accumulation(upstream, hidden, destination):
            key = (step, micro)
            fused_replay_counts[key] = fused_replay_counts.get(key, 0) + 1
            return replay_accumulate(upstream, hidden, destination)

        qwen_replay_vocab._accumulate_weight_gradient = count_accumulation
""",
)
replace_once(
    trainer,
    '        event_zero = phase_events[0][-1]\n',
    '''        if a.fused_replay_vocab_gradient:
            write_json(a.out / f"benchmark-fused-replay-rank-{rank}.json", [
                dict(step=k[0], microbatch=k[1], fused_calls=v)
                for k, v in sorted(fused_replay_counts.items())
            ])
        event_zero = phase_events[0][-1]
''',
)

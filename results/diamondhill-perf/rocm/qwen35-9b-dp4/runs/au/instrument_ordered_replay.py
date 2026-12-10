"""Enable ordered 9B vocabulary-gradient fusion for full-cache replay only."""

from pathlib import Path


def replace_once(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Expected one match in {path}: {old!r}")
    changed = source.replace(old, new, 1)
    compile(changed, str(path), "exec")
    path.write_text(changed)


trainer = Path("qwen_native_skip_sft.py")


replace_once(
    trainer,
    'COMPACT_REPLAY_LOSS = os.environ.get("COMPACT_REPLAY_LOSS") == "1"\n',
    '''COMPACT_REPLAY_LOSS = os.environ.get("COMPACT_REPLAY_LOSS") == "1"
FUSED_ORDERED_VOCAB = os.environ.get("FUSED_ORDERED_VOCAB") == "1"
if FUSED_ORDERED_VOCAB:
    from ordered_projection import OrderedProjection
    from vocab_accumulate import fused as accumulate_vocab_gradient

    ORDERED_VOCAB_TILE = (128, 256, 32, 8, 32, 1, True)
    if not COMPACT_REPLAY_LOSS:
        raise ValueError("Fused vocabulary gradient requires compact replay loss")
''',
)
replace_once(
    trainer,
    "    def select_decode(values):\n",
    '''    ordered_head = None
    if FUSED_ORDERED_VOCAB and training and not is_math_batch:
        if (not dual or weight is raw_model.embed_weight or weight.dtype != torch.bfloat16
                or not torch.version.hip or weight.shape != (248320, 4096)
                or chunk != 128 or n_valid != 4096 or retain_replay_rows < n_valid
                or not checkpoint_vocab or not use_router_for_interleave):
            raise ValueError("The ordered vocabulary probe requires the 9B full-cache 4096 replay setup")
        ordered_head = OrderedProjection(
            lambda dy, h, dest: accumulate_vocab_gradient(dy, h, dest, ORDERED_VOCAB_TILE)
        )
        proxy = ordered_head.attach(weight)
        raw_model._ordered_head_batch = ordered_head

    def select_decode(values):
''',
)
replace_once(
    trainer,
    "            logits = F.linear(hidden, weight)\n            if loss is short_kl_terms:\n",
    """            logits = (ordered_head.project(hidden, proxy) if ordered_head is not None
                      else F.linear(hidden, weight))
            if loss is short_kl_terms:
""",
)
replace_once(
    trainer,
    '        "gemm_table_sha256": gemm_table_sha256,\n',
    '''        "gemm_table_sha256": gemm_table_sha256,
        "ordered_vocab_gradient": list(ORDERED_VOCAB_TILE) if FUSED_ORDERED_VOCAB else None,
''',
)
replace_once(trainer, "    phase_events = []\n", "    phase_events = []\n    ordered_head_counts = []\n")
replace_once(
    trainer,
    '                mark("replay-end", micro)\n',
    '''                mark("replay-end", micro)
                if FUSED_ORDERED_VOCAB:
                    batch = raw_model._ordered_head_batch
                    expected_chunks = 3 * n_valid // a.chunk
                    if batch.parts != expected_chunks or batch.weight_gradient is not None:
                        raise RuntimeError("The ordered vocabulary gradient did not reach the leaf")
                    if timed_start is not None:
                        ordered_head_counts.append(dict(step=step, microbatch=micro, chunks=batch.parts))
                    raw_model._ordered_head_batch = None
''',
)
replace_once(
    trainer,
    '        event_zero = phase_events[0][-1]\n',
    '''        if FUSED_ORDERED_VOCAB:
            write_json(a.out / f"benchmark-ordered-head-rank-{rank}.json", ordered_head_counts)
        event_zero = phase_events[0][-1]
''',
)

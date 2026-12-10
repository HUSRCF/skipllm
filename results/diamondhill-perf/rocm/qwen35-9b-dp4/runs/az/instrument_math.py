"""Install the math vocabulary experiment into an isolated benchmark copy."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"Expected one match for {old!r}")
    source = source.replace(old, new)


replace_once(
    "    replay_project = None\n",
    """    math_project = None
    math_vocab_sizes = getattr(raw_model, "math_vocab_sizes", ())
    if checkpoint_vocab and retain_projection and dual and use_router_for_interleave and math_vocab_sizes:
        from math_vocab import math_vocabulary_projector

        math_project = math_vocabulary_projector(weight, math_vocab_sizes, raw_model.math_vocab_counts)
    replay_project = None
""",
)
replace_once(
    "            logits = replay_project(hidden) if replay_project is not None else F.linear(hidden, weight)",
    """            if math_project is not None:
                logits = math_project(hidden)
            elif replay_project is not None:
                logits = replay_project(hidden)
            else:
                logits = F.linear(hidden, weight)""",
)
replace_once(
    "    raw_model.fused_replay_vocab_gradient = a.fused_replay_vocab_gradient",
    """    raw_model.fused_replay_vocab_gradient = a.fused_replay_vocab_gradient
    if os.environ.get("FUSED_MATH_VOCAB") == "1":
        from math_vocab import verified_sizes

        assert a.fused_replay_vocab_gradient and a.retain_math_vocab_projection and a.chunk == 128
        raw_model.math_vocab_sizes = verified_sizes()
        raw_model.math_vocab_counts = {}""",
)
replace_once(
    '        design["fused_replay_vocab_gradient"] = True',
    """        design["fused_replay_vocab_gradient"] = True
    if getattr(raw_model, "math_vocab_sizes", ()):
        design["fused_math_vocab_chunk_sizes"] = sorted(raw_model.math_vocab_sizes)""",
)
replace_once(
    '        event_zero = phase_events[0][-1]',
    """        if getattr(raw_model, "math_vocab_sizes", ()):
            write_json(a.out / f"benchmark-fused-math-rank-{rank}.json", raw_model.math_vocab_counts)
        event_zero = phase_events[0][-1]""",
)

compile(source, str(path), "exec")
path.write_text(source)

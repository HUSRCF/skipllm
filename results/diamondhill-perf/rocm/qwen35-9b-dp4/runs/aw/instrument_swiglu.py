"""Add an isolated fused SwiGLU switch to an existing timed training snapshot."""

from pathlib import Path


source = Path("qwen_native_skip_sft.py")


def replace_once(old, new):
    text = source.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Expected one match for {old!r}")
    changed = text.replace(old, new, 1)
    compile(changed, str(source), "exec")
    source.write_text(changed)


replace_once(
    "    raw_model = raw_model.to(device=device, dtype=dtype).train()\n",
    """    raw_model = raw_model.to(device=device, dtype=dtype).train()
    fused_swiglu = os.environ.get("FUSED_EAGER_SWIGLU") == "1"
    if fused_swiglu:
        from swiglu_training import install_swiglu

        if not torch.version.hip or dtype != torch.bfloat16:
            raise ValueError("The training probe requires ROCm BF16")
        swiglu_counts = install_swiglu(raw_model, dtype)
""",
)
replace_once(
    "    if a.fused_replay_vocab_gradient:\n        design[\"fused_replay_vocab_gradient\"] = True\n",
    """    if a.fused_replay_vocab_gradient:
        design["fused_replay_vocab_gradient"] = True
    if fused_swiglu:
        design["fused_eager_swiglu"] = {"block": 4096, "waves": 8, "minimum_length": 1024}
""",
)
replace_once(
    "            timed_start = time.monotonic()\n",
    """            if fused_swiglu:
                swiglu_counts.clear()
            timed_start = time.monotonic()
""",
)
replace_once(
    '        event_zero = phase_events[0][-1]\n',
    '''        if fused_swiglu:
            write_json(a.out / f"benchmark-fused-swiglu-rank-{rank}.json", swiglu_counts)
        event_zero = phase_events[0][-1]
''',
)

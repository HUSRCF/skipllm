"""Add RMSNorm counters and a switch to an isolated training snapshot."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")


def replace_once(old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Expected one match for {old!r}")
    result = source.replace(old, new, 1)
    compile(result, str(path), "exec")
    path.write_text(result)


replace_once(
    "    raw_model = raw_model.to(device=device, dtype=dtype).train()\n",
    """    raw_model = raw_model.to(device=device, dtype=dtype).train()
    fused_rms = os.environ.get("FUSED_EAGER_RMS") == "1"
    if fused_rms:
        from rms_training import install_rms

        if not torch.version.hip or dtype != torch.bfloat16:
            raise ValueError("The training probe requires ROCm BF16")
        rms_counts = install_rms(raw_model)
""",
)
replace_once(
    '    if a.fused_replay_vocab_gradient:\n        design["fused_replay_vocab_gradient"] = True\n',
    '''    if a.fused_replay_vocab_gradient:
        design["fused_replay_vocab_gradient"] = True
    if fused_rms:
        design["fused_eager_rms"] = {"long": [512, 4], "mid": [2048, 8], "minimum_length": 1024}
''',
)
replace_once(
    "            timed_start = time.monotonic()\n",
    """            if fused_rms:
                rms_counts.clear()
            timed_start = time.monotonic()
""",
)
replace_once(
    '        event_zero = phase_events[0][-1]\n',
    '''        if fused_rms:
            write_json(a.out / f"benchmark-fused-rms-rank-{rank}.json", rms_counts)
        event_zero = phase_events[0][-1]
''',
)

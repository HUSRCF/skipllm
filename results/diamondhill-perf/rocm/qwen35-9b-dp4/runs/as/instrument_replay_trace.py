"""Trace actual BF16 GEMMs in the third update's 4096 replay microbatches."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def insert(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    source = source.replace(old, new, 1)


insert(
    "    phase_events = []\n",
    """    phase_events = []
    trace_replay = os.environ.get("TRACE_REPLAY_GEMMS") == "1"
    if trace_replay:
        from gemm_trace import GemmTrace

        replay_forward_trace = GemmTrace(lambda: True)
        replay_backward_trace = GemmTrace(lambda: True)
""",
)
begin = source.index("                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(")
end = source.index("                if timed_start is not None:\n", begin)
block = source[begin:end]
insert(
    block,
    ("                with replay_forward_trace if trace_replay and step == 3 else nullcontext():\n"
     + "".join("    " + line for line in block.splitlines(keepends=True))),
)
insert(
    "                (loss / replay_count if replay_count > 1 else loss).backward()\n",
    """                with replay_backward_trace if trace_replay and step == 3 else nullcontext():
                    (loss / replay_count if replay_count > 1 else loss).backward()
""",
)
insert(
    "        event_zero = phase_events[0][-1]\n",
    """        if trace_replay:
            forward = replay_forward_trace.summary()
            backward = replay_backward_trace.summary()
            write_json(a.out / f"sft-probe-rank{rank}.json", {
                "gemms": [dict(item, phase="forward") for item in forward]
                         + [dict(item, phase="backward") for item in backward],
            })
        event_zero = phase_events[0][-1]
""",
)
compile(source, str(path), "exec")
path.write_text(source)

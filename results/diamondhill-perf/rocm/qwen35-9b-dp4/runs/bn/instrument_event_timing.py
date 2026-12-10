"""Record selected replay operators without interposing on HIP or RCCL."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace(old, new):
    global source
    assert source.count(old) == 1, old
    source = source.replace(old, new)


replace(
    "    timed_start = None\n",
    """    timed_start = None
    timings = []
    active_replay = None

    def event_wrap(fn, name, shape=None):
        def wrapped(*args, **kwargs):
            if active_replay is None:
                return fn(*args, **kwargs)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            value = fn(*args, **kwargs)
            end.record()
            length = shape(args) if shape is not None else None
            timings.append((active_replay, name, length, begin, end))
            return value
        return wrapped

    if rank == 0:
        from native_reader_qwen35_pilot import StockForwardFlaBackward
        from fla.ops.gated_delta_rule.chunk import ChunkGatedDeltaRuleFunction

        for cls, name, axis in ((StockForwardFlaBackward, "conv", 2),
                                (ChunkGatedDeltaRuleFunction, "gdn", 1)):
            setattr(cls, "forward", staticmethod(event_wrap(
                cls.forward, f"{name}-forward", lambda args, axis=axis: args[1].size(axis),
            )))
            setattr(cls, "backward", staticmethod(event_wrap(cls.backward, f"{name}-backward")))
""",
)
replace(
    "                fw_loss_sum, fw_route, fw_st = forward_loss_native_skip(",
    """                if rank == 0 and step == 2:
                    active_replay = micro
                fw_loss_sum, fw_route, fw_st = event_wrap(forward_loss_native_skip, "replay-forward")(""",
)
replace(
    "                (loss / replay_count if replay_count > 1 else loss).backward()",
    """                event_wrap(torch.Tensor.backward, "replay-backward")(
                    loss / replay_count if replay_count > 1 else loss,
                )
                active_replay = None""",
)
replace(
    '            write_json(a.out / "benchmark.json", summary)',
    '''            write_json(a.out / "benchmark.json", summary)
            write_json(a.out / "replay-operator-events.json", [
                dict(microbatch=micro, name=name, length=length, ms=begin.elapsed_time(end))
                for micro, name, length, begin, end in timings
            ])''',
)
compile(source, str(path), "exec")
path.write_text(source)

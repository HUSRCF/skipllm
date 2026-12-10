"""Apply the Writer overlap experiment to an isolated 4096 SFT entry."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"Expected one match for {old!r}")
    source = source.replace(old, new)


replace_once(
    "    math_weight = 0.0 if replay_only else a.math_weight",
    """    overlap = None
    if os.environ.get("WRITER_OVERLAP") == "1":
        from writer_overlap import WriterOverlap

        assert (a.mode == "dyn20_32" and a.fused_replay_vocab_gradient and world == 4
                and a.retain_grad_buckets and not a.pair_equal_writer and not a.seam_only
                and a.replay_micro_per_step == 2 and a.math_micro_per_step == 16)
        overlap = WriterOverlap(raw_model, depth=4)
    audit_writer_gradient = os.environ.get("AUDIT_WRITER_GRADIENT") == "1"

    math_weight = 0.0 if replay_only else a.math_weight""",
)
replace_once(
    '        design["fused_replay_vocab_gradient"] = True',
    """        design["fused_replay_vocab_gradient"] = True
    if overlap is not None:
        design["writer_overlap"] = "math-and-first-replay" """.rstrip(),
)
replace_once(
    "            with student.no_sync() if world > 1 else nullcontext():\n                states = (None,)",
    """            with (student.no_sync() if world > 1 else nullcontext(),
                  overlap.unsynchronized() if overlap is not None else nullcontext()):
                states = (None,)""",
)
replace_once(
    '        mark("math-end")',
    """        if overlap is not None:
            overlap.queue.finish()
        mark("math-end")""",
)
replace_once(
    "            with student.no_sync() if world > 1 and micro + 1 < replay_count else nullcontext():",
    """            synchronize = micro + 1 == replay_count
            with (student.no_sync() if world > 1 and not synchronize else nullcontext(),
                  overlap.unsynchronized() if overlap is not None and not synchronize else nullcontext()):""",
)
replace_once(
    '                mark("replay-end", micro)',
    """                if overlap is not None and not synchronize:
                    overlap.queue.finish()
                mark("replay-end", micro)""",
)
replace_once(
    '        mark("clip-start")',
    """        if audit_writer_gradient and step == 1:
            from writer_overlap import writer_gradient_sha256

            write_json(a.out / f"benchmark-writer-gradient-rank-{rank}.json", writer_gradient_sha256(raw_model))
        mark("clip-start")""",
)
replace_once(
    '        event_zero = phase_events[0][-1]',
    """        if overlap is not None:
            write_json(a.out / f"benchmark-writer-overlap-rank-{rank}.json",
                       dict(calls=overlap.queue.calls, graphs=overlap.completed_graphs,
                            parameters=len(overlap.selected), queue_depth=len(overlap.queue.completed)))
        event_zero = phase_events[0][-1]""",
)
compile(source, str(path), "exec")
path.write_text(source)

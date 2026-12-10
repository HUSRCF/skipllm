"""Add the side-stream candidate to a private copy of the 4096 SFT entry."""

from pathlib import Path


def apply(path, replacements):
    path = Path(path)
    source = path.read_text()
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"{path}: Expected one match for {old!r}")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


apply("qwen_replay_vocab.py", (
    ("    def __init__(self, paired):",
     "    def __init__(self, paired, weight_stream):\n        self.weight_stream = weight_stream"),
    ("            _accumulate_weight_pair(*self.pending, upstream, hidden, self.gradient)",
     """            dispatch = _accumulate_weight_pair if self.weight_stream is None else self.weight_stream.enqueue
            dispatch(*self.pending, upstream, hidden, self.gradient)"""),
    ("    def finish(self):\n        if self.pending",
     """    def finish(self):
        if self.weight_stream is not None:
            self.weight_stream.finish()
        if self.pending"""),
    ("def replay_vocabulary_projector(weight, *, paired=False):",
     "def replay_vocabulary_projector(weight, *, paired=False, weight_stream=None):"),
    ("    gradients = _ChunkGradients(paired)",
     "    gradients = _ChunkGradients(paired, weight_stream)"),
))

apply("qwen_native_skip_sft.py", (
    ('            weight, paired=getattr(raw_model, "paired_replay_vocab_gradient", False),',
     '''            weight, paired=getattr(raw_model, "paired_replay_vocab_gradient", False),
            weight_stream=getattr(raw_model, "replay_weight_stream", None),'''),
    ('    raw_model.paired_replay_vocab_gradient = a.paired_replay_vocab_gradient',
     '''    raw_model.paired_replay_vocab_gradient = a.paired_replay_vocab_gradient
    replay_weight_depth = int(os.environ.get("REPLAY_WEIGHT_DEPTH", "0"))
    if replay_weight_depth:
        from replay_weight_stream import ReplayWeightStream

        assert a.paired_replay_vocab_gradient and replay_weight_depth in (1, 2, 4)
        raw_model.replay_weight_stream = ReplayWeightStream(device, replay_weight_depth)'''),
    ('        design["paired_replay_vocab_gradient"] = True',
     '''        design["paired_replay_vocab_gradient"] = True
    if replay_weight_depth:
        design["replay_weight_stream_depth"] = replay_weight_depth'''),
    ('        write_json(a.out / f"benchmark-replay-rank-{rank}.json", [',
     '''        if replay_weight_depth:
            write_json(a.out / f"benchmark-side-stream-rank-{rank}.json",
                       dict(calls=raw_model.replay_weight_stream.calls, depth=replay_weight_depth))
        write_json(a.out / f"benchmark-replay-rank-{rank}.json", ['''),
))

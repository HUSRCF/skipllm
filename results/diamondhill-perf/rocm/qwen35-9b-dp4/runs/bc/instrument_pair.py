"""Add the paired vocabulary experiment to the isolated SFT copy."""

from pathlib import Path


def apply(path, replacements):
    path = Path(path)
    source = path.read_text()
    for original, replacement in replacements:
        if source.count(original) != 1:
            raise ValueError(f"{path}: Expected one copy of {original!r}")
        source = source.replace(original, replacement)
    compile(source, str(path), "exec")
    path.write_text(source)


apply("qwen_replay_vocab.py", (
    ("import torch\n", "import os\n\nimport torch\n"),
    ("WIDTH = 4096\n", """WIDTH = 4096
PAIR_REPLAY_VOCAB = os.environ.get("PAIR_REPLAY_VOCAB") == "1"


def _accumulate_weight_pair(*args):
    from replay_pair import accumulate

    accumulate(*args)
"""),
    ("        self.gradient = None\n", """        self.gradient = None
        self.pending = None

    def add(self, upstream, hidden):
        if self.gradient is None:
            self.gradient = upstream.T @ hidden
        elif not PAIR_REPLAY_VOCAB:
            _accumulate_weight_gradient(upstream, hidden, self.gradient)
        elif self.pending is None:
            self.pending = (upstream, hidden)
        else:
            _accumulate_weight_pair(*self.pending, upstream, hidden, self.gradient)
            self.pending = None

    def finish(self):
        if self.pending is not None:
            _accumulate_weight_gradient(*self.pending, self.gradient)
            self.pending = None
"""),
    ("        gradient, projection.gradient = projection.gradient, None",
     "        projection.finish()\n        gradient, projection.gradient = projection.gradient, None"),
    ("""        if projection.gradient is None:
            projection.gradient = upstream.T @ hidden
        else:
            _accumulate_weight_gradient(upstream, hidden, projection.gradient)""",
     """        projection.add(upstream, hidden)"""),
))

apply("qwen_native_skip_sft.py", (
    ('        design["fused_replay_vocab_gradient"] = True',
     """        design["fused_replay_vocab_gradient"] = True
    if os.environ.get("PAIR_REPLAY_VOCAB") == "1":
        from replay_pair import selected_tile

        assert a.fused_replay_vocab_gradient
        design["paired_replay_vocab_tile"] = list(selected_tile())"""),
    ("        qwen_replay_vocab._accumulate_weight_gradient = count_accumulation",
     """        qwen_replay_vocab._accumulate_weight_gradient = count_accumulation
        fused_replay_pair_counts = {}
        if qwen_replay_vocab.PAIR_REPLAY_VOCAB:
            replay_pair_accumulate = qwen_replay_vocab._accumulate_weight_pair

            def count_pair(*args):
                key = (step, micro)
                fused_replay_pair_counts[key] = fused_replay_pair_counts.get(key, 0) + 1
                return replay_pair_accumulate(*args)

            qwen_replay_vocab._accumulate_weight_pair = count_pair"""),
    ('        event_zero = phase_events[0][-1]',
     """        if a.fused_replay_vocab_gradient and fused_replay_pair_counts:
            write_json(a.out / f"benchmark-replay-pair-rank-{rank}.json", [
                dict(step=k[0], microbatch=k[1], pairs=v)
                for k, v in sorted(fused_replay_pair_counts.items())
            ])
        event_zero = phase_events[0][-1]"""),
))

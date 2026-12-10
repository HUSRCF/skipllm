"""Count Writer retentions in benchmark copies of the model and trainer."""

import instrument_replay_memory
from instrument import model, replace_once, trainer


replace_once(
    model,
    "        if use_ckpt and retain_writer_layers and hidden.requires_grad:\n",
    """        if self.training and hasattr(self, "_bench_writer_counts"):
            kept = retain_writer_layers if use_ckpt and hidden.requires_grad else 0
            key = (hidden.size(1), kept)
            counts = self._bench_writer_counts
            counts[key] = counts.get(key, 0) + 1
        if use_ckpt and retain_writer_layers and hidden.requires_grad:
""",
)
replace_once(
    trainer,
    "    raw_model._bench_middle_counts = {}\n",
    "    raw_model._bench_middle_counts = {}\n"
    "    raw_model._bench_writer_counts = {}\n",
)
replace_once(
    trainer,
    "            raw_model._bench_middle_counts.clear()\n",
    "            raw_model._bench_middle_counts.clear()\n"
    "            raw_model._bench_writer_counts.clear()\n",
)
replace_once(
    trainer,
    '        write_json(a.out / f"benchmark-middle-rank-{rank}.json", [\n',
    '''        write_json(a.out / f"benchmark-writer-rank-{rank}.json", [
            dict(sequence=length, retained_layers=kept, calls=calls)
            for (length, kept), calls in sorted(raw_model._bench_writer_counts.items())
        ])
        write_json(a.out / f"benchmark-middle-rank-{rank}.json", [
''',
)

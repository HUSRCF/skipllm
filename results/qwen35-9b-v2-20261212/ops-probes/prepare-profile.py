"""Add GPU-event timings to an isolated copy of the registered trainer."""

import hashlib
from pathlib import Path
import shutil
import sys


source, destination = (Path(name) for name in sys.argv[1:])
shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__"))
worker = destination / "qwen_native_skip_sft.py"
text = worker.read_text()


def add_before(marker, addition):
    global text
    if text.count(marker) != 1:
        raise ValueError(f"Ambiguous profiling location {marker!r}")
    text = text.replace(marker, addition + marker)


add_before("    for step in range(start_step, total_steps + 1):\n", "    phase_events = []\n\n")
add_before("        lr_now = cosine_lr(step,", """        events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(6))
        events[0].record()
""")
add_before("        # Only the final replay microbatch", "        events[1].record()\n\n")
add_before("                (loss / replay_count", "                events[2].record()\n")
add_before("        cum_fw_supervised += fw_local_valid", "        events[3].record()\n")
add_before("        opt.step()\n", "        events[4].record()\n")
add_before("        if step == 1 or step % a.log_every", """        events[5].record()
        phase_events.append((step, events))

""")
add_before("        duration = torch.tensor(time.monotonic() - timed_start,", """        names = ("math", "replay_forward", "replay_backward", "clip", "optimizer")
        phase_rows = [dict(step=step, **{
            name: round(first.elapsed_time(second), 3)
            for name, first, second in zip(names, events[:-1], events[1:], strict=True)
        }) for step, events in phase_events]
        write_json(a.out / f"phases-rank-{rank}.json", phase_rows)
""")
compile(text, str(worker), "exec")
worker.write_text(text)
manifest = destination / "SHA256SUMS"
lines = [(f"{hashlib.sha256(worker.read_bytes()).hexdigest()}  {worker.name}"
          if line.split()[-1] == worker.name else line) for line in manifest.read_text().splitlines()]
manifest.write_text("\n".join(lines) + "\n")

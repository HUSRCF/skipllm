"""Count paired forwards in a benchmark copy of the production trainer."""

from pathlib import Path

import instrument_benchmark


path = Path("qwen_native_skip_sft.py")
source = path.read_text()
marker = '            head._paired_input_gradient = count("input-pair", head._paired_input_gradient)'
assert source.count(marker) == 1
source = source.replace(marker, marker + '''
        if a.fused_9b_sft:
            head._paired_forward_logits = count("forward-pair", head._paired_forward_logits)''')
compile(source, str(path), "exec")
path.write_text(source)

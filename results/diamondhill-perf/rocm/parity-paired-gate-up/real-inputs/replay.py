import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from native_reader_gpu_availability import check_timing_gpu
from native_reader_model import Block
from native_reader_wave64_swiglu import activate
from native_reader_web_train import WebReader, shape_for
from gate_up_paired_train_probe import paired_gate_up

root = Path(os.environ["SKIPLLM_GATE_UP_OUT"])
data = Path("/tmp/skipllm-4090-timeline.mrIUpG/data/train-000000.u16")
ids = np.memmap(data, dtype="<u2", mode="r", shape=(8192, 1025))
check_timing_gpu()
torch.manual_seed(379)
model = WebReader(shape_for(36, 50257, 1024), dynamic=True)
with torch.random.fork_rng(devices=[]):
    torch.random.default_generator.manual_seed(379)
    model.init_weights()
model = model.to("cuda").train()
tokens = torch.from_numpy(np.asarray(ids[:16, :-1], dtype=np.int64)).to("cuda")
rows = []
names = {id(block): index + 1 for index, block in enumerate(model.blocks)}


def probe(block, x):
    layer = block.gate_up
    hidden = block.ffn_norm(x).to(torch.bfloat16).contiguous()
    weight = layer.weight.detach().bfloat16()
    selected, packed = paired_gate_up(hidden, layer.weight, weight, weight, 64)
    ref_packed = torch.mm(hidden.flatten(0, 1), weight.T).view(16, 1024, 4096)
    ref_activated = activate(ref_packed)
    n_diff = int((packed.view(torch.int16) != ref_packed.view(torch.int16)).sum())
    a_diff = int((selected.view(torch.int16) != ref_activated.view(torch.int16)).sum())
    rows.append({"layer": names[id(block)], "projection_different_bf16_values": n_diff,
                 "activation_different_bf16_values": a_diff, "projection_elements": packed.numel(),
                 "activation_elements": selected.numel()})
    return block.down(ref_activated)


with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), patch.object(Block, "feed_forward", probe):
    model.hidden_paths(tokens, dual=True)
check_timing_gpu()
assert len(rows) == 39
report = {"gpu": torch.cuda.get_device_name(), "seed": 379, "micro_rows": 16, "context": 1024,
          "source": str(data), "execution": "eager forward, fixed dense activations for subsequent layers",
          "comparisons": rows}
root.joinpath("real-inputs.json").write_text(json.dumps(report, indent=2))

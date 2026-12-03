"""Single-field recall split by entity group: report pool (e % 10 != 9) vs held-out (e % 10 == 9).

Closed-book report batches in the mixed streams use only report-pool subjects, so they add recall practice
for 90% of the entities. This script measures, per checkpoint, DRILL-query recall (the pre-training format,
no values in context) on 8,192 random (entity, attribute) cells from each group, with the recovered bits
scaled to the group's share of the table. Positional arguments: output json, then seed:arm:path specs.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch.nn import functional as F

import native_reader_capacity as cap
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_multiformat import held_out
from native_reader_pointer import write_json


@torch.inference_mode()
def group_recall(net, skip, db, cells):
    entity, attr = cells//cap.ATTRIBUTES, cells % cap.ATTRIBUTES
    high, low = cap.entities_as_tokens(entity)
    inputs = np.column_stack((np.full(len(cells), cap.BOS), np.full(len(cells), cap.DRILL), high, low, cap.ATTR+attr))
    values = db[entity, attr].astype(np.int64)
    correct, nll = 0, 0.
    for sl in (slice(i, i+256) for i in range(0, len(cells), 256)):
        logits = net(torch.as_tensor(inputs[sl], device="cuda"), skip, last=True, last_reader_only=True)[:, 0].float()
        relative = logits[:, cap.VALUE:cap.VALUE+cap.VALUES]
        gold = torch.as_tensor(values[sl], device="cuda")-cap.VALUE
        correct += int((relative.argmax(-1) == gold).sum())
        nll += F.cross_entropy(relative, gold, reduction="sum").item()
    bits_per_cell = np.log2(cap.VALUES)-nll/len(cells)/np.log(2)
    return dict(correct=correct, count=len(cells), value_nll_bits=float(nll/len(cells)/np.log(2)),
                recovered_bits_per_cell=float(bits_per_cell))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("specs", nargs="+", help="seed:arm:path to eXXXX.safetensors")
    a = p.parse_args()
    results = {}
    for spec in a.specs:
        seed, arm, path = spec.split(":", 2)
        seed = int(seed)
        db = cap.fact_table(40000, seed)
        every = np.arange(len(db))
        rng = np.random.default_rng([31337, seed])
        groups = {}
        for name, mask in (("pool", ~held_out(every)), ("heldout", held_out(every))):
            ents = every[mask]
            flat = (ents[:, None]*cap.ATTRIBUTES+np.arange(cap.ATTRIBUTES)).ravel()
            groups[name] = (rng.choice(flat, 8192, replace=False), mask.sum()*cap.ATTRIBUTES)
        net = narrow_factory(1.)(arm, seed)
        net.load_state_dict(load_file(path))
        net = net.to(device="cuda", dtype=torch.bfloat16).eval()
        skip = cap.SHAPE.middle(10) if arm == "static26" else ()
        row = dict(path=path)
        for name, (cells, total) in groups.items():
            row[name] = group_recall(net, skip, db, cells)
            row[name]["recovered_mbit_scaled"] = row[name]["recovered_bits_per_cell"]*float(total)/1e6
        row["total_mbit"] = row["pool"]["recovered_mbit_scaled"]+row["heldout"]["recovered_mbit_scaled"]
        key = f"s{seed}/{arm}/{Path(path).parent.parent.name}/{Path(path).stem}"
        results[key] = row
        print(key, "pool %d/8192 heldout %d/8192 total %.2f Mbit" % (row["pool"]["correct"], row["heldout"]["correct"],
                                                                     row["total_mbit"]), flush=True)
        del net
    write_json(a.out, dict(protocol=__doc__, results=results))


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()

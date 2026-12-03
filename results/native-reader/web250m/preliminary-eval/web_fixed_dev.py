"""Score the completed 26-layer baseline on FineWeb dev and ARC-Easy validation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from native_reader_web_eval import eval_rows, load_losses, panel, score_requests
from native_reader_web_train import PackedRows, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    data = PackedRows(root / "data")
    checkpoint = root / "static26-model-only.pt"
    details = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if details["step"] != 9536 or details["design"]["compatible"]["data"] != data.fingerprint:
        raise ValueError("The final 5B checkpoint or development data differs from the registered run")
    model = load_losses(checkpoint, data, 26)
    dev = eval_rows(data, "dev")
    values = panel(model, dev)
    bytes_per_token = torch.from_numpy(np.fromfile(data.directory / "token_bytes.u16", dtype="<u2").astype(np.int32))
    sizes = bytes_per_token[values["labels"]]
    valid = sizes > 0
    loss = float(values["deep"][valid].double().sum())
    n = int(valid.sum())
    total_bytes = int(sizes.sum())
    fineweb = dict(split="dev", rows=len(dev), bytes=total_bytes, tokens=n,
                   ce=loss/n, ppl=math.exp(loss/n), bpb=loss / (total_bytes * math.log(2)))
    print(json.dumps(fineweb), flush=True)

    questions = json.loads((root / "arc-easy-validation-tokenized.json").read_text())
    estimates = score_requests(model, questions["records"])
    predictions = []
    offset = 0
    for correct, lengths, byte_lengths in zip(questions["truth"], questions["lengths"], questions["byte_lengths"], strict=True):
        nlls = [sample["nll"] for sample in estimates[offset:offset + len(lengths)]]
        prediction = min(range(len(lengths)), key=nlls.__getitem__)
        normalized = min(range(len(lengths)), key=lambda index: nlls[index] / lengths[index])
        byte_normalized = min(range(len(lengths)), key=lambda index: nlls[index] / byte_lengths[index])
        predictions.append(dict(correct=correct, raw=prediction, normalized=normalized, byte_normalized=byte_normalized))
        offset += len(lengths)
    if len(predictions) != 570 or offset != len(estimates):
        raise ValueError("Unexpected ARC-Easy validation panel")
    raw = sum(row["correct"] == row["raw"] for row in predictions)
    normalized = sum(row["correct"] == row["normalized"] for row in predictions)
    byte_normalized = sum(row["correct"] == row["byte_normalized"] for row in predictions)
    arc = dict(split="ARC-Easy validation", count=len(predictions), raw_correct=raw, norm_correct=normalized,
               raw_accuracy=raw/len(predictions), norm_accuracy=normalized/len(predictions),
               byte_correct=byte_normalized, byte_accuracy=byte_normalized/len(predictions),
               random_accuracy=float(np.mean([1/len(row) for row in questions["lengths"]])),
               source=questions["source"], samples=predictions)
    write_json(args.out, dict(checkpoint_step=details["step"], training_tokens=details["step"]*details["design"]["batch_tokens"],
                             torch=str(torch.__version__), device=torch.cuda.get_device_name(0),
                             fineweb=fineweb, arc_easy=arc))
    print(json.dumps({k: v for k, v in arc.items() if k != "samples"}), flush=True)


if __name__ == "__main__":
    main()

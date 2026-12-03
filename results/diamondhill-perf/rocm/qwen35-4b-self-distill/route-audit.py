"""Isolate a hard-route change from a convolution gradient difference."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from native_reader_qwen35_pilot import configure_delta_kernel, configure_fla_convolution, loss_batch, write_json
from native_reader_qwen35_pilot_speed import MathProbeBatches, load_text_teacher
from qwen_native_skip import NativeSkipLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "fixture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(3417)
    device = torch.device("cuda", 0)
    teacher = load_text_teacher(args.model)
    configure_delta_kernel(teacher, "native")
    model = NativeSkipLM(deepcopy(teacher), "dyn20_32").to(device=device, dtype=torch.bfloat16).train()
    model.requires_grad_(True)
    teacher.to(device)
    fixture = np.load(args.fixture, allow_pickle=False)
    rows = MathProbeBatches(fixture, "train").train(37, 2, 4, 2, device)
    route_cfg = dict(labels=rows[1], deep_rate=.30, use_router=True, noise_std=0.)
    cfg = SimpleNamespace(native_triplet=True, route_deep_rate=.30, topk=64, chunk=512, joint_vocab=True,
                          compiled_terms=None)

    def predict_mask():
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, _, _, scores = model.forward_writer(rows[0])
        return model.build_auto_active_mask(None, None, scores, rows[2], route_cfg)

    def measure(mask, joint_vocab):
        model.zero_grad(set_to_none=True)
        cfg.joint_vocab = joint_vocab
        with patch.object(model, "forward", partial(model.forward, active_mask=mask)):
            loss, metrics, _, _ = loss_batch(model, model, teacher, rows, cfg, .25, training=True, dual=True)
        loss.backward()
        sample = torch.cat([p.grad.flatten()[::4093].float()
                            for p in model.parameters() if p.grad is not None])
        record = {"loss": float(loss.detach()), **{k: float(v.detach()) for k, v in metrics.items()}}
        return record, sample

    base_mask = predict_mask()
    before, reference = measure(base_mask, False)
    configure_fla_convolution(teacher, model)
    candidate_mask = predict_mask()
    result = dict(teacher="text-only Qwen3.5-4B", batch_index=37, rank=2, torch=before,
                  route_changes=int((base_mask != candidate_mask).sum()), active=int(base_mask.sum()))
    for name, mask in (("fla_online_routes", candidate_mask), ("fla_fixed_routes", base_mask)):
        metrics, actual = measure(mask, True)
        result[name] = dict(**metrics, sample_gradient_relative_l2=float((actual - reference).norm() / reference.norm()))
    write_json(args.out, result)


if __name__ == "__main__":
    main()

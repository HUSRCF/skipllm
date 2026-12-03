"""Compare original and training-KL routes on identical real BF16 features."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from native_reader_qwen35_pilot import configure_delta_kernel, load_text_teacher, write_json
from qwen_math_cot_sft import build_epoch_schedule, build_replay_schedule
from qwen_native_skip import NativeSkipLM
from qwen_native_skip_sft import collate_math_with_prompt_mask, forward_loss_native_skip


@torch.inference_mode()
def audit_batches(model_path, data, device, seed):
    torch.manual_seed(seed)
    text_model = load_text_teacher(model_path)
    configure_delta_kernel(text_model, "native")
    model = NativeSkipLM(text_model, "dyn20_32").to(device, dtype=torch.bfloat16).eval()
    model.reuse_oracle_kl = True
    world, batch_math, math_micros = 4, 2, 8
    manifest = json.loads((data / "sft-data-manifest.json").read_text())
    context = manifest["context"]
    train_groups = torch.load(data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    batches = build_epoch_schedule(train_groups, 2, world * batch_math, math_micros, seed)
    replay = np.memmap(data / "fineweb-train-1024.u32", dtype="<u4", mode="r",
                       shape=(manifest["fineweb_train_rows"], manifest["row_width"]))
    replay_ids = build_replay_schedule(manifest, 1, world, seed)[0]
    build_mask = model.build_auto_active_mask
    records = []

    def measure(inputs, labels, prompt, *, rank, micro, is_math):
        def compare(deep, short, scores, prompt_mask, cfg, *, oracle_kl):
            baseline = build_mask(deep, short, scores, prompt_mask, cfg)
            actual = build_mask(deep, short, scores, prompt_mask, cfg, oracle_kl=oracle_kl)
            decode = (labels != -100) & ~prompt_mask
            records.append({
                "rank": rank, "math_micro": micro, "shape": list(inputs.shape),
                "decode_tokens": int(decode.sum()),
                "original_deep": int((baseline & decode).sum()),
                "reused_deep": int((actual & decode).sum()),
                "changed_tokens": int((baseline != actual).sum()),
                "changed_prompt_tokens": int(((baseline != actual) & prompt_mask).sum()),
            })
            return actual

        with patch.object(model, "build_auto_active_mask", compare):
            forward_loss_native_skip(
                model, model, inputs, labels, prompt, inter_weight=.5, deep_weight=.35, short_weight=.15,
                route_deep_rate=.30, use_router_for_interleave=False, chunk=512, training=False,
                is_math_batch=is_math, world=1, device=device)

    for rank in range(world):
        for micro, global_batch in enumerate(batches[:math_micros]):
            rows = global_batch[rank * batch_math : (rank + 1) * batch_math]
            measure(*collate_math_with_prompt_mask(rows, context, device), rank=rank, micro=micro, is_math=True)
        replay_row = torch.as_tensor(replay[replay_ids[rank:rank + 1]].astype(np.int64), device=device)
        tokens, labels = replay_row[:, :-1], replay_row[:, 1:]
        prompt = torch.zeros_like(tokens, dtype=torch.bool)
        prompt[:, :128] = True
        measure(tokens, labels, prompt, rank=rank, micro=None, is_math=False)

    return {
        "seed": seed,
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "device": torch.cuda.get_device_name(device),
        "data": str(data),
        "model": str(model_path),
        "decode_tokens": sum(row["decode_tokens"] for row in records),
        "changed_tokens": sum(row["changed_tokens"] for row in records),
        "records": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3417)
    args = parser.parse_args()
    torch.set_num_threads(1)
    write_json(args.out, audit_batches(args.model, args.data, torch.device("cuda", 0), args.seed))

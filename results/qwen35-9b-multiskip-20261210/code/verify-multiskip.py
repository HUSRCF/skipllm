"""Check the four-tier cache, nesting and recomputation on a small FP32 Qwen model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from qwen_native_multiskip import DEPTHS, NativeMultiSkipLM, calibrate_thresholds, multiskip_loss
from qwen_native_multiskip import quota_masks, threshold_masks
from native_reader_qwen35_pilot import configure_delta_kernel
from qwen_native_skip import NativeSkipLM, load_native_skip_parts


def compare_cache(model, tokens, *, prefix=4, binary=False):
    prompts = torch.zeros_like(tokens, dtype=torch.bool)
    prompts[:, :prefix] = True
    levels = torch.tensor([
        [0] * 13, [3] * 13, [0, 1, 2, 3, 0, 1, 3, 2, 3, 2, 1, 0, 3],
        [0, 0, 0, 0, 0, 3, 0, 1, 0, 0, 2, 0, 3],
    ], device=tokens.device)
    levels = levels.repeat((tokens.size(0) + 3) // 4, 1)[:tokens.size(0)]
    if binary:
        levels = (levels >= 2).long() * 3
    masks = tuple(torch.cat((prompts[:, :prefix], levels >= gate), dim=1) for gate in (1, 2, 3))
    with torch.inference_mode():
        h, rotary, positions, _ = model.forward_writer(tokens)
        merged = (model.interleaved_middle_features(h, rotary, positions, masks[0]) if binary else
                  model.nested_middle(h, rotary, positions, masks))
        par = model.logits(model.tail_features(merged, rotary, positions))
        cached = []
        for row, depth_row in zip(tokens, levels, strict=True):
            cache = model.make_cache()
            out = [model.prefill_and_first_token(row[:prefix].unsqueeze(0), cache)]
            for pos, depth_index in enumerate(depth_row.tolist(), prefix):
                if binary:
                    logits, deep, _ = NativeSkipLM.decode_step(model, row[pos].view(1, 1), cache, pos,
                                                              force_deep=bool(depth_index))
                    assert deep == bool(depth_index)
                else:
                    logits, depth, _ = model.decode_step(row[pos].view(1, 1), cache, pos, force_depth=DEPTHS[depth_index])
                    assert depth == DEPTHS[depth_index]
                out.append(logits)
            cached.append(torch.cat(out, dim=1))
        cached = torch.cat(cached)
        expected = par[:, prefix - 1:]
        cache_diff = (cached - expected).abs()
    return prompts, cached, expected, cache_diff


def production(path, data):
    torch.cuda.set_device(0)
    backbone, head = load_native_skip_parts(path, text_only=True)
    if head is None:
        raise ValueError("The 9B production parity check expects an independent output head")
    kernel = configure_delta_kernel(backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Unexpected production GDN kernel {kernel}")
    model = NativeMultiSkipLM(backbone, lm_head=head).eval().requires_grad_(False).to("cuda", torch.bfloat16)
    rows = torch.load(data, map_location="cpu", weights_only=True)
    prefix = 64
    picked = [row["full_ids"][:prefix + 13] for row in rows
              if row["full_ids"].numel() >= prefix + 13][:16]
    if len(picked) != 16:
        raise ValueError("The BF16 parity check needs 16 development traces")
    tokens = torch.stack(picked).to(device="cuda", dtype=torch.long)
    stats = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for label in ("binary", "multi"):
            _, cached, expected, diff = compare_cache(model, tokens, prefix=prefix, binary=label == "binary")
            count = int(cached.argmax(-1).eq(expected.argmax(-1)).sum())
            total = expected.shape[0] * expected.shape[1]
            if not torch.isfinite(diff).all():
                raise RuntimeError("Non-finite BF16 cache outputs")
            stats[label] = {"positions": total, "matching_argmax": count, "top1_rate": count / total,
                            "mean_abs_diff": float(diff.float().mean()), "max_abs_diff": float(diff.max())}
    if stats["multi"]["mean_abs_diff"] > 0.08 or stats["multi"]["top1_rate"] < max(0.95, stats["binary"]["top1_rate"] - 0.02):
        raise RuntimeError(f"BF16 nested cache parity failed: {stats}")
    print(json.dumps({"kernel": kernel, "torch": torch.__version__, "hip": torch.version.hip, **stats}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(3417)
    if args.model is not None:
        if args.data is None:
            parser.error("--model requires --data")
        production(args.model, args.data)
        return
    config = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=32,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "mrope_section": [1, 1, 2], "partial_rotary_factor": 1.0},
    )
    model = NativeMultiSkipLM(Qwen3_5TextModel(config), lm_head=torch.nn.Linear(32, 128, bias=False)).eval()
    assert model.output_weight is model.lm_head.weight and model.output_weight is not model.embed_weight
    tokens = torch.randint(0, 128, (4, 17))
    prompts, cached, expected, cache_diff = compare_cache(model, tokens)
    torch.testing.assert_close(cached, expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(cached.argmax(-1), expected.argmax(-1))

    scores = torch.randn(100, 3)
    masks = quota_masks(torch.zeros(1, 100, dtype=torch.bool), torch.arange(100), scores)
    assert [int(mask.sum()) for mask in masks] == [48, 30, 12]
    taus, counts = calibrate_thresholds(scores.numpy())
    assert counts == [48, 30, 12]
    thresholded = threshold_masks(torch.zeros_like(masks[0]), torch.ones_like(masks[0]), scores[None], taus)
    assert all(torch.equal(x, y) for x, y in zip(masks, thresholded, strict=True))
    assert sum(quota_masks(torch.zeros(1, 3, dtype=torch.bool), torch.tensor([], dtype=torch.long),
                           torch.empty(0, 3))).sum() == 0
    tie_taus, tie_counts = calibrate_thresholds(np.zeros((11, 3), dtype=np.float32))
    assert np.isfinite(tie_taus).all() and all(a >= b for a, b in zip(tie_counts, tie_counts[1:]))

    model.train()
    labels = torch.randint(0, 128, tokens.shape)
    labels[prompts] = -100

    def gradients(recompute):
        model.zero_grad(set_to_none=True)
        model.checkpoint_multi_tail = recompute
        model.checkpoint_vocab = recompute
        loss, route, _ = multiskip_loss(
            model, model, tokens, labels, prompts, inter_weight=0.5, deep_weight=0.35, short_weight=0.15,
            use_router=False, chunk=16, training=True, is_math_batch=True, inter_kl_weight=0.20,
        )
        objective = loss / labels.ne(-100).sum() + 0.05 * route
        objective.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        return objective.detach(), [p.grad.clone() for p in model.parameters()]

    plain, grads_a = gradients(False)
    recomputed, grads_b = gradients(True)
    torch.testing.assert_close(plain, recomputed)
    for first, second in zip(grads_a, grads_b, strict=True):
        torch.testing.assert_close(first, second, atol=1e-6, rtol=1e-5)

    model.zero_grad(set_to_none=True)
    model.freeze_for_seam()
    loss, route, _ = multiskip_loss(
        model, model, tokens, labels, prompts, inter_weight=0.45, deep_weight=0.4, short_weight=0.15,
        use_router=True, chunk=16, training=True, is_math_batch=False,
    )
    (loss / labels.ne(-100).sum() + 0.05 * route).backward()
    assert all(p.grad is None for p in model.writer.parameters())
    assert all(p.grad is None for p in model.middle.parameters())
    assert model.embed_weight.grad is None
    assert model.output_weight.grad is None
    assert all(p.grad is not None for p in model.tail.parameters())
    assert all(p.grad is not None for p in model.route.parameters())
    receipt = {
        "cache_comparison_positions": expected.shape[0] * expected.shape[1],
        "cache_mean_abs_diff": float(cache_diff.mean()), "cache_max_abs_diff": float(cache_diff.max()),
        "all_cached_argmax_equal": True, "nested_counts": counts,
        "checkpoint_gradient_tensors": len(grads_a), "seam_frozen_gradients_absent": True,
    }
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()

"""Reference SFT head and routing loss from before the reuse change."""
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from native_reader_qwen35_pilot import teacher_terms
from qwen_math_cot_sft import ce_only_terms, short_kl_terms
import qwen_native_skip_sft as sft


def gather_1d_float(vec, world, device):
    if world == 1:
        return vec
    local_n = torch.tensor([vec.numel()], device=device, dtype=torch.int64)
    counts = [torch.zeros_like(local_n) for _ in range(world)]
    dist.all_gather(counts, local_n)
    sizes = [int(c.item()) for c in counts]
    max_n = max(sizes)
    padded = torch.zeros((max_n,), device=device, dtype=torch.float32)
    padded[: vec.numel()] = vec
    gathered = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(gathered, padded)
    return torch.cat([g[:sz] for g, sz in zip(gathered, sizes, strict=True)], dim=0)

def soft_route_loss(scores_valid, delta_kl, deep_rate, world, device):
    scores_f = scores_valid.flatten().float()
    delta_f = delta_kl.detach().flatten().float()
    with torch.no_grad():
        global_delta = gather_1d_float(delta_f, world, device)
        tau = torch.quantile(global_delta, 1.0 - deep_rate)
        weights = (delta_f - tau).abs()
        global_weights = gather_1d_float(weights, world, device)
        mean_w = global_weights.mean().clamp_min(1e-6)
        labels = (delta_f > tau).float()
    bce = F.binary_cross_entropy_with_logits(scores_f, labels, reduction="none")
    return (bce * weights).mean() / mean_w

def forward_loss_native_skip(
    student,
    raw_model,
    inputs,
    labels,
    prompt_mask,
    *,
    inter_weight,
    deep_weight,
    short_weight,
    route_deep_rate,
    use_router_for_interleave,
    chunk,
    training,
    is_math_batch,
    world,
    device,
):
    valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
    gold_valid = labels.reshape(-1).index_select(0, valid_idx)
    n_valid = int(gold_valid.numel())
    weight = raw_model.embed_weight
    dual = raw_model.is_dynamic

    auto_cfg = (
        {
            "labels": labels,
            "deep_rate": route_deep_rate,
            "use_router": use_router_for_interleave,
            "noise_std": 0.15,
            "chunk": chunk,
        }
        if dual
        else None
    )

    with torch.autocast("cuda", dtype=torch.bfloat16):
        deep, short, inter, scores = student(
            inputs,
            dual=dual,
            prompt_mask=prompt_mask,
            auto_interleave_cfg=auto_cfg,
        )
        deep_valid = deep.reshape(-1, deep.shape[-1]).index_select(0, valid_idx)

        if dual:
            short_valid = short.reshape(-1, short.shape[-1]).index_select(0, valid_idx)
            inter_valid = inter.reshape(-1, inter.shape[-1]).index_select(0, valid_idx)
            ce_deep_parts = []
            ce_short_parts = []
            kl_short_parts = []
            ce_inter_parts = []

            for offset in range(0, n_valid, chunk):
                sl = slice(offset, offset + chunk)
                with torch.no_grad():
                    top_ids, target_logp, _ = teacher_terms(deep_valid[sl].detach(), weight, gold_valid[sl], topk=64)
                if training:
                    ce_d = checkpoint(ce_only_terms, deep_valid[sl], weight, gold_valid[sl], use_reentrant=False)
                    ce_i = checkpoint(ce_only_terms, inter_valid[sl], weight, gold_valid[sl], use_reentrant=False)
                    ce_s, kl_s = checkpoint(
                        short_kl_terms,
                        short_valid[sl],
                        weight,
                        top_ids,
                        target_logp,
                        gold_valid[sl],
                        use_reentrant=False,
                    )
                else:
                    ce_d = ce_only_terms(deep_valid[sl], weight, gold_valid[sl])
                    ce_i = ce_only_terms(inter_valid[sl], weight, gold_valid[sl])
                    ce_s, kl_s = short_kl_terms(short_valid[sl], weight, top_ids, target_logp, gold_valid[sl])
                ce_deep_parts.append(ce_d)
                ce_inter_parts.append(ce_i)
                ce_short_parts.append(ce_s)
                kl_short_parts.append(kl_s)

            ce_deep_vec = torch.cat(ce_deep_parts, dim=0)
            ce_inter_vec = torch.cat(ce_inter_parts, dim=0)
            ce_short_vec = torch.cat(ce_short_parts, dim=0)
            kl_short_vec = torch.cat(kl_short_parts, dim=0)

            token_loss_vec = (
                inter_weight * ce_inter_vec
                + deep_weight * ce_deep_vec
                + short_weight * (0.5 * ce_short_vec + 0.5 * kl_short_vec)
            )

            scores_valid = scores.reshape(-1).index_select(0, valid_idx)
            decode_in_valid = ~prompt_mask.reshape(-1).index_select(0, valid_idx)
            scores_dec = scores_valid.masked_select(decode_in_valid)
            kl_dec = kl_short_vec.masked_select(decode_in_valid)
            ce_diff_dec = (ce_short_vec - ce_deep_vec).masked_select(decode_in_valid)

            if is_math_batch and scores_dec.numel() > 0:
                r_loss = soft_route_loss(
                    scores_dec,
                    kl_dec,
                    route_deep_rate,
                    world if training else 1,
                    device,
                )
            else:
                r_loss = 0.0 * scores_valid.sum()

            stats = {
                "deep_ce_sum": ce_deep_vec.detach().sum(),
                "inter_ce_sum": ce_inter_vec.detach().sum(),
                "short_ce_sum": ce_short_vec.detach().sum(),
                "short_kl_sum": kl_short_vec.detach().sum(),
                "route_loss": r_loss.detach(),
                "n_valid": n_valid,
                "scores_dec": scores_dec.detach(),
                "delta_kl_dec": kl_dec.detach(),
                "delta_ce_dec": ce_diff_dec.detach(),
            }
            return token_loss_vec.sum(), r_loss, stats

        ce_deep_parts = []
        for offset in range(0, n_valid, chunk):
            sl = slice(offset, offset + chunk)
            if training:
                ce_d = checkpoint(ce_only_terms, deep_valid[sl], weight, gold_valid[sl], use_reentrant=False)
            else:
                ce_d = ce_only_terms(deep_valid[sl], weight, gold_valid[sl])
            ce_deep_parts.append(ce_d)
        ce_deep_vec = torch.cat(ce_deep_parts, dim=0)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        stats = {
            "deep_ce_sum": ce_deep_vec.detach().sum(),
            "n_valid": n_valid,
        }
        return ce_deep_vec.sum() + zero, zero, stats

if __name__ == "__main__":
    sft.forward_loss_native_skip = forward_loss_native_skip
    sft.main()

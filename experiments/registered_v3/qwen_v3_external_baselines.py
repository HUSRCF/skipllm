"""Train prefix truncation, random depth and shared-head early exits on Registered-v3.

The comparison uses 64 supervised examples and four full-context replay rows
per update. Trainable branches and losses differ across model families.
These are local implementations of baseline strategies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO)]
FLA_RUNTIME = REPO / "results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0"
if FLA_RUNTIME.is_dir() and str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache

from native_reader_qwen35_pilot import (
    FP32MasterAdamW,
    adamw_decay_groups,
    clip_bf16_grad_norm,
    configure_delta_kernel,
    configure_fla_convolution,
    grouped_log_probs,
    load_text_teacher,
    stock_forward_fla_backward,
    teacher_terms,
    write_json,
)
from qwen_math_cot_rollout import reserve_cards
from qwen_math_cot_sft import (
    build_epoch_schedule,
    build_replay_schedule,
    ce_only_terms,
    cosine_lr,
    save_checkpoint,
    soft_route_loss,
)
from qwen_native_skip import (
    build_gather_scatter_indices,
    load_native_skip_parts,
    route_slot_count,
    run_layer_range,
)
from qwen_native_skip_sft import collate_math_with_prompt_mask
from qwen_tiled_adamw import PipelinedTiledGPUAdamW
from teacher_rollouts import digest

HARDTRUNC_PRESETS = {
    "hardtrunc18": (18, 24),
    "hardtrunc24": (24, 32),
}

RANDDEPTH_PRESETS = {
    # (writer_end, tail_start, total_layers)
    "randdepth15_24": (12, 21, 24),
    "randdepth20_32": (16, 28, 32),
}

LAYERSKIP_PRESETS = {
    # (exit_depths_tuple, total_layers, drop_start_layer, p_drop_max)
    "layerskip15_18_24": ((15, 18, 24), 24, 12, 0.20),
}

ALL_BASELINE_MODES = (
    *HARDTRUNC_PRESETS.keys(),
    *RANDDEPTH_PRESETS.keys(),
    *LAYERSKIP_PRESETS.keys(),
)

# Exact E[q] = (0.0 + 0.0 + 0.10 + 0.20 + 0.30*4 + 0.50 + 1.00) / 10 = 3.00 / 10 = 0.3000.
RANDOM_BUDGET_POOL = (0.0, 0.0, 0.10, 0.20, 0.30, 0.30, 0.30, 0.30, 0.50, 1.00)


def chunked_ce_sum(
    hidden: torch.Tensor,
    output_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    valid_indices: torch.Tensor | None = None,
    chunk: int = 256,
    recompute_vocab: bool = True,
) -> tuple[torch.Tensor, int]:
    """Memory-bounded exact FP32 token cross-entropy sum over supervised positions."""
    flat_labels = labels.reshape(-1)
    if valid_indices is None:
        valid_indices = (flat_labels != -100).nonzero(as_tuple=True)[0]
    n_tok = int(valid_indices.numel())
    if n_tok == 0:
        return hidden.sum() * 0.0, 0
    flat_h = hidden.reshape(-1, hidden.shape[-1]).index_select(0, valid_indices)
    gold = flat_labels.index_select(0, valid_indices)
    parts = []
    for off in range(0, n_tok, chunk):
        sl = slice(off, off + chunk)
        if recompute_vocab and hidden.requires_grad:
            terms = checkpoint(ce_only_terms, flat_h[sl], output_weight, gold[sl], use_reentrant=False)
        else:
            terms = ce_only_terms(flat_h[sl], output_weight, gold[sl])
        parts.append(terms.sum())
    return torch.stack(parts).sum(), n_tok


class HardTruncLM(nn.Module):
    """Contiguous top-layer truncated Qwen3.5 (`L1..LK -> RMSNorm -> LM Head`)."""

    def __init__(self, text_backbone: nn.Module, *, mode: str, lm_head: nn.Module | None = None, grad_ckpt: bool = True):
        super().__init__()
        keep_k, expected_total = HARDTRUNC_PRESETS[mode]
        all_layers = list(text_backbone.layers)
        if len(all_layers) != expected_total:
            raise ValueError(f"{mode} expects {expected_total} backbone layers, got {len(all_layers)}")
        self.mode = mode
        self.family = "hardtrunc"
        self.is_dynamic = False
        self.keep_depth = keep_k
        self.short_depth = keep_k
        self.full_depth = keep_k
        self.grad_ckpt = grad_ckpt

        self.config = copy.deepcopy(text_backbone.config)
        self.config.num_hidden_layers = keep_k
        if hasattr(self.config, "layer_types") and self.config.layer_types is not None:
            self.config.layer_types = list(self.config.layer_types[:keep_k])

        self.embed_tokens = text_backbone.embed_tokens
        self.rotary_emb = text_backbone.rotary_emb
        self.norm = text_backbone.norm
        self.lm_head = (
            None
            if getattr(self.config, "tie_word_embeddings", True) and lm_head is None
            else lm_head
        )
        kept = all_layers[:keep_k]
        for new_idx, layer in enumerate(kept):
            if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
                layer.self_attn.layer_idx = new_idx
            if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "layer_idx"):
                layer.linear_attn.layer_idx = new_idx
        self.layers = nn.ModuleList(kept)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.output_weight)

    def make_cache(self) -> DynamicCache:
        return DynamicCache(config=self.config)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = ids.shape
        pos_ids = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.embed_tokens(ids)
        pos_emb = self.rotary_emb(h, pos_ids)
        use_ckpt = self.training and self.grad_ckpt
        h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt)
        return self.norm(h)

    @torch.inference_mode()
    def prefill_and_first_token(self, prompt_ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        seq_len = prompt_ids.shape[1]
        h = self.embed_tokens(prompt_ids)
        pos_ids = torch.arange(seq_len, device=prompt_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)
        h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        return self.logits(self.norm(h[:, -1:]))

    @torch.inference_mode()
    def decode_step(self, token_tensor: torch.Tensor, cache: DynamicCache, global_pos: int) -> tuple[torch.Tensor, int, float]:
        h = self.embed_tokens(token_tensor)
        pos_ids = torch.tensor([[global_pos]], device=token_tensor.device, dtype=torch.int64)
        pos_emb = self.rotary_emb(h, pos_ids)
        h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        return self.logits(self.norm(h)), self.keep_depth, 0.0


class RandomDepthSkipLM(nn.Module):
    """LooM / LayerDrop-style random-depth robustness model on Writer-Middle-Tail split."""

    def __init__(self, text_backbone: nn.Module, *, mode: str, lm_head: nn.Module | None = None, grad_ckpt: bool = True):
        super().__init__()
        w_end, t_start, expected_total = RANDDEPTH_PRESETS[mode]
        all_layers = list(text_backbone.layers)
        if len(all_layers) != expected_total:
            raise ValueError(f"{mode} expects {expected_total} backbone layers, got {len(all_layers)}")
        self.mode = mode
        self.family = "randdepth"
        self.is_dynamic = True
        self.writer_end = w_end
        self.tail_start = t_start
        self.short_depth = w_end + (expected_total - t_start)
        self.full_depth = expected_total
        self.grad_ckpt = grad_ckpt
        self.seam_only = False

        self.config = text_backbone.config
        self.embed_tokens = text_backbone.embed_tokens
        self.rotary_emb = text_backbone.rotary_emb
        self.norm = text_backbone.norm
        self.lm_head = (
            None
            if getattr(self.config, "tie_word_embeddings", True) and lm_head is None
            else lm_head
        )
        self.writer = nn.ModuleList(all_layers[:w_end])
        self.middle = nn.ModuleList(all_layers[w_end:t_start])
        self.tail = nn.ModuleList(all_layers[t_start:])
        width = self.config.hidden_size
        # Kept frozen during Random-Depth backbone SFT; trained only in isolated post-hoc router stage.
        self.route = nn.Sequential(
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        self.route.requires_grad_(False)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.output_weight)

    def make_cache(self) -> DynamicCache:
        return DynamicCache(config=self.config)

    def set_seam_warmup(self, enabled: bool) -> None:
        self.seam_only = enabled
        if enabled:
            self.requires_grad_(False)
            self.tail.requires_grad_(True)
            self.norm.requires_grad_(True)
        else:
            self.requires_grad_(True)
            self.route.requires_grad_(False)

    def set_posthoc_router_only(self) -> None:
        self.seam_only = False
        self.requires_grad_(False)
        self.route.requires_grad_(True)

    @staticmethod
    def sample_random_active_mask(
        labels: torch.Tensor,
        prompt_mask: torch.Tensor,
        rng: np.random.Generator,
        *,
        budget_pool: tuple[float, ...] = RANDOM_BUDGET_POOL,
    ) -> torch.Tensor:
        """Sample per-sequence decode depth budgets (100% full-depth prefill, sample-isolated)."""
        bsz, seq_len = labels.shape
        mask_cpu = prompt_mask.detach().cpu().numpy().copy()
        labels_cpu = labels.detach().cpu().numpy()
        for row_idx in range(bsz):
            dec_positions = np.flatnonzero((labels_cpu[row_idx] != -100) & (~mask_cpu[row_idx]))
            n_dec = len(dec_positions)
            if n_dec == 0:
                continue
            rate = float(budget_pool[int(rng.integers(0, len(budget_pool)))])
            if rate <= 0.0:
                continue
            if rate >= 1.0:
                mask_cpu[row_idx, dec_positions] = True
                continue
            k_keep = max(1, min(n_dec, int(round(rate * n_dec))))
            chosen = rng.choice(dec_positions, size=k_keep, replace=False)
            mask_cpu[row_idx, chosen] = True
        return torch.from_numpy(mask_cpu).to(device=prompt_mask.device, dtype=torch.bool)

    def forward_writer_only(self, ids: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        bsz, seq_len = ids.shape
        pos_ids = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        use_ckpt = self.training and self.grad_ckpt and not self.seam_only
        with torch.no_grad() if self.seam_only else nullcontext():
            h = self.embed_tokens(ids)
            pos_emb = self.rotary_emb(h, pos_ids)
            h_w = run_layer_range(self.writer, h, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt)
        return h_w, pos_emb, pos_ids

    def run_rectangular_middle(
        self,
        h_w: torch.Tensor,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Sample-isolated Gather -> Middle -> Sentinel Scatter (zero cross-sample conv1d bleed)."""
        if not bool(active_mask.any().item()):
            # Touch middle parameters with 0 weight if active_mask were ever all-False so DDP never stalls.
            if self.training and not self.seam_only:
                zero_anchor = sum(p.reshape(-1)[0] for p in self.middle.parameters()) * 0.0
                return h_w + zero_anchor.to(h_w.dtype)
            return h_w
        bsz, seq_len, dim = h_w.shape
        cos_full, sin_full = pos_emb
        rot_dim = cos_full.shape[-1]
        gather_pos, scatter_pos, valid_k = build_gather_scatter_indices(active_mask)
        h_mid_in = h_w.gather(1, gather_pos.unsqueeze(-1).expand(-1, -1, dim))
        cos_mid = cos_full.gather(1, gather_pos.unsqueeze(-1).expand(-1, -1, rot_dim))
        sin_mid = sin_full.gather(1, gather_pos.unsqueeze(-1).expand(-1, -1, rot_dim))
        use_ckpt = self.training and self.grad_ckpt and not self.seam_only
        with torch.no_grad() if self.seam_only else nullcontext():
            h_mid_out = run_layer_range(
                self.middle,
                h_mid_in,
                (cos_mid, sin_mid),
                gather_pos,
                cache=None,
                grad_ckpt=use_ckpt,
            )
        h_mid_clean = h_mid_out * valid_k.unsqueeze(-1).to(h_mid_out.dtype)
        canvas = torch.cat([h_w, h_w[:, :1].detach() * 0.0], dim=1)
        return canvas.scatter(1, scatter_pos.unsqueeze(-1).expand(-1, -1, dim), h_mid_clean)[:, :seq_len, :]

    def forward_path(
        self,
        ids: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        force_mode: str | None = None,
        prompt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-path memory-efficient forward pass (`full`, `short`, or `active_mask`)."""
        h_w, pos_emb, pos_ids = self.forward_writer_only(ids)
        use_ckpt_tail = self.training and self.grad_ckpt
        if force_mode == "full" or (force_mode is None and active_mask is None):
            use_ckpt_mid = self.training and self.grad_ckpt and not self.seam_only
            with torch.no_grad() if self.seam_only else nullcontext():
                merged = run_layer_range(self.middle, h_w, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt_mid)
        elif force_mode == "short":
            if prompt_mask is not None:
                merged = self.run_rectangular_middle(h_w, pos_emb, prompt_mask)
            else:
                merged = h_w
        else:
            if active_mask is None:
                raise ValueError("active_mask required when force_mode is not 'full' or 'short'")
            merged = self.run_rectangular_middle(h_w, pos_emb, active_mask)
        h_out = run_layer_range(self.tail, merged, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt_tail)
        return self.norm(h_out)

    def forward(self, ids: torch.Tensor, *, active_mask: torch.Tensor | None = None, force_mode: str | None = None, prompt_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_path(ids, active_mask=active_mask, force_mode=force_mode, prompt_mask=prompt_mask)

    @torch.no_grad()
    def compute_kl_deficits_and_writer_feats(
        self,
        ids: torch.Tensor,
        labels: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        chunk: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute frozen-backbone (h_w_decode, kl(p_deep || p_short)) for post-hoc router or sub-val."""
        decode_mask = (labels != -100) & (~prompt_mask)
        dec_idx = decode_mask.reshape(-1).nonzero(as_tuple=True)[0]
        if dec_idx.numel() == 0:
            return ids.new_empty((0, self.config.hidden_size), dtype=self.output_weight.dtype), ids.new_empty((0,), dtype=torch.float32)
        h_w, pos_emb, pos_ids = self.forward_writer_only(ids)
        h_mid = run_layer_range(self.middle, h_w, pos_emb, pos_ids, cache=None, grad_ckpt=False)
        h_deep = self.norm(run_layer_range(self.tail, h_mid, pos_emb, pos_ids, cache=None, grad_ckpt=False))
        h_short_in = torch.where(prompt_mask.unsqueeze(-1), h_mid, h_w)
        h_short = self.norm(run_layer_range(self.tail, h_short_in, pos_emb, pos_ids, cache=None, grad_ckpt=False))

        gold_dec = labels.reshape(-1).index_select(0, dec_idx)
        d_dec = h_deep.reshape(-1, h_deep.shape[-1]).index_select(0, dec_idx)
        s_dec = h_short.reshape(-1, h_short.shape[-1]).index_select(0, dec_idx)
        w_dec = h_w.reshape(-1, h_w.shape[-1]).index_select(0, dec_idx)
        weight = self.output_weight
        kl_parts = []
        for off in range(0, int(dec_idx.numel()), chunk):
            sl = slice(off, off + chunk)
            top_ids, target_logp, _ = teacher_terms(d_dec[sl], weight, gold_dec[sl], topk=64)
            logits_s = F.linear(s_dec[sl], weight).float()
            logp_s, _ = grouped_log_probs(logits_s, top_ids)
            kl_s = (target_logp.exp() * (target_logp - logp_s)).sum(-1).clamp_min(0.0)
            kl_parts.append(kl_s)
        return w_dec, torch.cat(kl_parts, dim=0)

    @staticmethod
    def _snapshot_tail_cache(cache: DynamicCache, tail_start: int, full_depth: int) -> list:
        return [copy.deepcopy(cache.layers[idx]) for idx in range(tail_start, full_depth)]

    @staticmethod
    def _restore_tail_cache(cache: DynamicCache, tail_start: int, saved_layers: list) -> None:
        for offset, layer_state in enumerate(saved_layers):
            cache.layers[tail_start + offset] = layer_state

    @torch.inference_mode()
    def prefill_and_first_token(self, prompt_ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        seq_len = prompt_ids.shape[1]
        h = self.embed_tokens(prompt_ids)
        pos_ids = torch.arange(seq_len, device=prompt_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)
        h = run_layer_range(self.writer, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        h = run_layer_range(self.middle, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        h = run_layer_range(self.tail, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        return self.logits(self.norm(h[:, -1:]))

    @torch.inference_mode()
    def decode_step(
        self,
        token_tensor: torch.Tensor,
        cache: DynamicCache,
        global_pos: int,
        *,
        policy: str = "full",
        threshold: float | None = None,
        rng: np.random.Generator | None = None,
        deep_prob: float = 0.30,
    ) -> tuple[torch.Tensor, int, float]:
        """Autoregressive cached decode supporting `full`, `short`, `random`, `entropy`, `postrouter`."""
        h = self.embed_tokens(token_tensor)
        pos_ids = torch.tensor([[global_pos]], device=token_tensor.device, dtype=torch.int64)
        pos_emb = self.rotary_emb(h, pos_ids)
        h_w = run_layer_range(self.writer, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)

        if policy == "entropy":
            if threshold is None:
                raise ValueError("threshold required for policy='entropy'")
            saved_tail = self._snapshot_tail_cache(cache, self.tail_start, self.full_depth)
            h_short = run_layer_range(self.tail, h_w, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            logits_short = self.logits(self.norm(h_short))
            logp = F.log_softmax(logits_short.float()[0, -1], dim=-1)
            score = float(-(logp.exp() * logp).sum().item())
            if score <= threshold:
                # Shallow exit accepted: Tail cache and output logits are already up-to-date!
                return logits_short, self.short_depth, score
            # Roll back Tail cache to pre-step state, then execute Middle + Tail cleanly
            self._restore_tail_cache(cache, self.tail_start, saved_tail)
            h_mid = run_layer_range(self.middle, h_w, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            h_deep = run_layer_range(self.tail, h_mid, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            return self.logits(self.norm(h_deep)), self.full_depth, score

        score = 0.0
        if policy == "full":
            go_deep = True
        elif policy == "short":
            go_deep = False
        elif policy == "random":
            if rng is None:
                raise ValueError("rng required for policy='random'")
            score = float(rng.random())
            go_deep = score < deep_prob
        elif policy == "postrouter":
            if threshold is None:
                raise ValueError("threshold required for policy='postrouter'")
            score = float(self.route(h_w[:, -1]).item())
            go_deep = score > threshold
        else:
            raise ValueError(f"Unknown RandomDepthSkipLM decode policy: {policy}")

        h_cur = run_layer_range(self.middle, h_w, pos_emb, pos_ids, cache=cache, grad_ckpt=False) if go_deep else h_w
        h_out = run_layer_range(self.tail, h_cur, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        used_layers = self.full_depth if go_deep else self.short_depth
        return self.logits(self.norm(h_out)), used_layers, score


class LayerSkipMultiExitLM(nn.Module):
    """LayerSkip-style Multi-Exit + Progressive LayerDrop LM (no persistent Tail on early exit)."""

    def __init__(self, text_backbone: nn.Module, *, mode: str = "layerskip15_18_24", lm_head: nn.Module | None = None, grad_ckpt: bool = True):
        super().__init__()
        exits, expected_total, drop_start, p_drop_max = LAYERSKIP_PRESETS[mode]
        all_layers = list(text_backbone.layers)
        if len(all_layers) != expected_total:
            raise ValueError(f"{mode} expects {expected_total} backbone layers, got {len(all_layers)}")
        self.mode = mode
        self.family = "layerskip"
        self.is_dynamic = True
        self.exits = exits
        self.short_depth = exits[0]
        self.mid_depth = exits[1]
        self.full_depth = exits[-1]
        self.drop_start = drop_start
        self.p_drop_max = p_drop_max
        self.grad_ckpt = grad_ckpt

        self.config = text_backbone.config
        self.embed_tokens = text_backbone.embed_tokens
        self.rotary_emb = text_backbone.rotary_emb
        self.norm = text_backbone.norm
        self.lm_head = (
            None
            if getattr(self.config, "tie_word_embeddings", True) and lm_head is None
            else lm_head
        )
        self.layers = nn.ModuleList(all_layers)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.output_weight)

    def make_cache(self) -> DynamicCache:
        return DynamicCache(config=self.config)

    def forward_multi_exit(
        self,
        ids: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        layer_keep_mask: list[bool] | None = None,
    ) -> dict[int, torch.Tensor]:
        """Forward returning normalized hidden representations at all configured exits (e.g. 15, 18, 24).

        When `layer_keep_mask` drops an upper layer during training, prompt tokens still execute
        the full layer (preserving 100% full-depth prefill semantics), while decode tokens skip
        it (and a zero-weight parameter touch keeps DDP/ZeRO gradient buckets synchronized).
        """
        bsz, seq_len = ids.shape
        pos_ids = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        h = self.embed_tokens(ids)
        pos_emb = self.rotary_emb(h, pos_ids)
        use_ckpt = self.training and self.grad_ckpt
        outputs: dict[int, torch.Tensor] = {}
        exit_set = set(self.exits)

        for idx, layer in enumerate(self.layers):
            depth_1based = idx + 1
            keep = True if layer_keep_mask is None else bool(layer_keep_mask[idx])
            if keep:
                h = run_layer_range([layer], h, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt)
            elif prompt_mask is not None and bool(prompt_mask.any().item()):
                # Execute layer on sequence so prompt KV/GDN states stay intact, but bypass decode tokens.
                h_layer = run_layer_range([layer], h, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt)
                h = torch.where(prompt_mask.unsqueeze(-1), h_layer, h)
            else:
                zero_anchor = sum(p.reshape(-1)[0] for p in layer.parameters()) * 0.0
                h = h + zero_anchor.to(h.dtype)

            if depth_1based in exit_set:
                outputs[depth_1based] = self.norm(h)
        return outputs

    def forward(
        self,
        ids: torch.Tensor,
        *,
        prompt_mask: torch.Tensor | None = None,
        layer_keep_mask: list[bool] | None = None,
    ) -> dict[int, torch.Tensor]:
        return self.forward_multi_exit(ids, prompt_mask=prompt_mask, layer_keep_mask=layer_keep_mask)

    def sample_layer_keep_mask(self, rng: np.random.Generator) -> list[bool]:
        total = len(self.layers)
        span = max(1, total - self.drop_start)
        mask = []
        for idx in range(total):
            if idx < self.drop_start:
                mask.append(True)
            else:
                p_drop = self.p_drop_max * float(idx - self.drop_start + 1) / float(span)
                mask.append(bool(rng.random() >= p_drop))
        return mask

    @torch.inference_mode()
    def prefill_and_first_token(self, prompt_ids: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        seq_len = prompt_ids.shape[1]
        h = self.embed_tokens(prompt_ids)
        pos_ids = torch.arange(seq_len, device=prompt_ids.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)
        h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        return self.logits(self.norm(h[:, -1:]))

    @torch.inference_mode()
    def decode_step(
        self,
        token_tensor: torch.Tensor,
        cache: DynamicCache,
        global_pos: int,
        *,
        policy: str = "full",
        decode_step_idx: int = 0,
        monotonic_cutoffs: tuple[int, int] | None = None,
        conf_thresholds: tuple[float, float] | None = None,
    ) -> tuple[torch.Tensor, int, float]:
        """Autoregressive early-exit decode (`full`, `exit18`, `exit15`, `monotonic`, `confidence`)."""
        e0, e1, e2 = self.exits  # (15, 18, 24)
        h = self.embed_tokens(token_tensor)
        pos_ids = torch.tensor([[global_pos]], device=token_tensor.device, dtype=torch.int64)
        pos_emb = self.rotary_emb(h, pos_ids)

        if policy == "full":
            h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            return self.logits(self.norm(h)), e2, 1.0
        if policy == "exit18":
            h = run_layer_range(self.layers[:e1], h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            return self.logits(self.norm(h)), e1, 1.0
        if policy == "exit15":
            h = run_layer_range(self.layers[:e0], h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            return self.logits(self.norm(h)), e0, 1.0
        if policy == "monotonic":
            if monotonic_cutoffs is None:
                raise ValueError("monotonic_cutoffs=(step_to_18, step_to_15) required for policy='monotonic'")
            c24_to_18, c18_to_15 = monotonic_cutoffs
            target_exit = e2 if decode_step_idx < c24_to_18 else (e1 if decode_step_idx < c18_to_15 else e0)
            h = run_layer_range(self.layers[:target_exit], h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            return self.logits(self.norm(h)), target_exit, float(target_exit)
        if policy == "confidence":
            if conf_thresholds is None:
                raise ValueError("conf_thresholds=(tau_15, tau_18) required for policy='confidence'")
            tau_15, tau_18 = conf_thresholds
            h = run_layer_range(self.layers[:e0], h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            logits_15 = self.logits(self.norm(h))
            conf_15 = float(F.softmax(logits_15.float()[0, -1], dim=-1).max().item())
            if conf_15 >= tau_15:
                return logits_15, e0, conf_15
            h = run_layer_range(self.layers[e0:e1], h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            logits_18 = self.logits(self.norm(h))
            conf_18 = float(F.softmax(logits_18.float()[0, -1], dim=-1).max().item())
            if conf_18 >= tau_18:
                return logits_18, e1, conf_18
            h = run_layer_range(self.layers[e1:e2], h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            logits_24 = self.logits(self.norm(h))
            conf_24 = float(F.softmax(logits_24.float()[0, -1], dim=-1).max().item())
            return logits_24, e2, conf_24
        raise ValueError(f"Unknown LayerSkipMultiExitLM decode policy: {policy}")


def build_baseline_model(
    text_backbone: nn.Module,
    *,
    mode: str,
    lm_head: nn.Module | None = None,
    grad_ckpt: bool = True,
) -> nn.Module:
    if mode in HARDTRUNC_PRESETS:
        return HardTruncLM(text_backbone, mode=mode, lm_head=lm_head, grad_ckpt=grad_ckpt)
    if mode in RANDDEPTH_PRESETS:
        return RandomDepthSkipLM(text_backbone, mode=mode, lm_head=lm_head, grad_ckpt=grad_ckpt)
    if mode in LAYERSKIP_PRESETS:
        return LayerSkipMultiExitLM(text_backbone, mode=mode, lm_head=lm_head, grad_ckpt=grad_ckpt)
    raise ValueError(f"Unsupported baseline mode: {mode}")


def load_baseline_ckpt(base_model_path: Path, ckpt_path: Path, device: torch.device) -> tuple[nn.Module, str, dict]:
    text_backbone, head = load_native_skip_parts(base_model_path, text_only=True)
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk kernel, got {kernel}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    design = ckpt["design"]
    mode = design["mode"]
    sd = ckpt["model"]
    if "lm_head.weight" not in sd and not design.get("independent_lm_head"):
        head = None
    model = build_baseline_model(text_backbone, mode=mode, lm_head=head, grad_ckpt=False)
    model.load_state_dict(sd, strict=True)
    param_dtype = torch.bfloat16 if sum(p.numel() for p in model.parameters()) > 2_000_000_000 else torch.float32
    return model.eval().requires_grad_(False).to(device=device, dtype=param_dtype), mode, design


@torch.no_grad()
def evaluate_subval_baseline(
    raw_model: nn.Module,
    subval_examples: list[dict],
    fw_dev_rows: np.ndarray,
    context: int,
    eval_batch: int,
    device: torch.device,
) -> dict:
    was_training = raw_model.training
    raw_model.eval()
    total_tok = 0
    ce_sums: dict[str, float] = {}
    eval_rng = np.random.default_rng(341799)

    for off in range(0, len(subval_examples), eval_batch):
        batch_ex = subval_examples[off : off + eval_batch]
        ids, labels, prompt_mask, (valid_idx, _) = collate_math_with_prompt_mask(
            batch_ex, context, device, pad_to_multiple=64, with_token_indices=True
        )
        n_tok = int(valid_idx.numel())
        total_tok += n_tok
        if raw_model.family == "hardtrunc":
            h = raw_model(ids)
            ce, _ = chunked_ce_sum(h, raw_model.output_weight, labels, valid_indices=valid_idx, recompute_vocab=False)
            ce_sums["deep_ce"] = ce_sums.get("deep_ce", 0.0) + float(ce.item())
        elif raw_model.family == "randdepth":
            h_full = raw_model.forward_path(ids, force_mode="full")
            h_short = raw_model.forward_path(ids, force_mode="short", prompt_mask=prompt_mask)
            rand_mask = raw_model.sample_random_active_mask(
                labels, prompt_mask, eval_rng, budget_pool=(0.30,)
            )
            h_rand30 = raw_model.forward_path(ids, active_mask=rand_mask)
            for key, h_cur in (("deep_ce", h_full), ("short_ce", h_short), ("rand30_ce", h_rand30)):
                ce, _ = chunked_ce_sum(h_cur, raw_model.output_weight, labels, valid_indices=valid_idx, recompute_vocab=False)
                ce_sums[key] = ce_sums.get(key, 0.0) + float(ce.item())
        elif raw_model.family == "layerskip":
            outs = raw_model.forward_multi_exit(ids, prompt_mask=prompt_mask, layer_keep_mask=None)
            for depth, h_cur in outs.items():
                key = f"exit{depth}_ce"
                ce, _ = chunked_ce_sum(h_cur, raw_model.output_weight, labels, valid_indices=valid_idx, recompute_vocab=False)
                ce_sums[key] = ce_sums.get(key, 0.0) + float(ce.item())

    fw_sum = 0.0
    fw_tok = 0
    for off in range(0, len(fw_dev_rows), eval_batch):
        arr = torch.from_numpy(np.array(fw_dev_rows[off : off + eval_batch], dtype=np.int64)).to(device)
        fw_ids, fw_labels = arr[:, :-1], arr[:, 1:]
        if raw_model.family == "hardtrunc":
            h_fw = raw_model(fw_ids)
        elif raw_model.family == "randdepth":
            h_fw = raw_model.forward_path(fw_ids, force_mode="full")
        else:
            h_fw = raw_model.forward_multi_exit(fw_ids)[raw_model.full_depth]
        ce, n = chunked_ce_sum(h_fw, raw_model.output_weight, fw_labels, recompute_vocab=False)
        fw_sum += float(ce.item())
        fw_tok += n

    if was_training:
        raw_model.train()

    result = {
        "subval_math_tokens": total_tok,
        f"fineweb_{context}_ce": round(fw_sum / max(1, fw_tok), 6),
    }
    for k, v in sorted(ce_sums.items()):
        result[f"subval_{k}"] = round(v / max(1, total_tok), 6)
    return result


def make_optimizer(
    raw_model: nn.Module,
    *,
    lr: float,
    weight_decay: float,
    world: int,
    bf16_zero: bool,
    tiled_resident_gib: float | None,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    trainable = [p for p in raw_model.parameters() if p.requires_grad]
    groups = adamw_decay_groups(trainable, weight_decay)
    opts = dict(lr=lr, betas=(0.9, 0.95))
    if bf16_zero and world > 1:
        from torch.distributed.optim import ZeroRedundancyOptimizer

        opt_cls = FP32MasterAdamW
        if tiled_resident_gib is not None:
            opt_cls = PipelinedTiledGPUAdamW
            opts.update(resident_gib=tiled_resident_gib, pinned_state=True)
        return ZeroRedundancyOptimizer(groups, optimizer_class=opt_cls, parameters_as_bucket_view=True, **opts), trainable
    if bf16_zero:
        if tiled_resident_gib is not None:
            return PipelinedTiledGPUAdamW(groups, resident_gib=tiled_resident_gib, pinned_state=True, **opts), trainable
        return FP32MasterAdamW(groups, **opts), trainable
    return torch.optim.AdamW(groups, fused=True, **opts), trainable


def replay_rank_slice(
    fw_train_rows: np.ndarray,
    step_row_indices: list[int] | np.ndarray,
    rank: int,
    world: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Distribute exact 4 global 1024-token replay rows across `world` ranks (4 or 8) without changing tokens."""
    n_global = len(step_row_indices)
    arr = np.array(fw_train_rows[step_row_indices], dtype=np.int64)  # [4, 1025]
    global_tokens = n_global * (arr.shape[1] - 1)
    if world == n_global:
        row = torch.from_numpy(arr[rank : rank + 1]).to(device, non_blocking=True)
        return row[:, :-1], row[:, 1:], global_tokens
    if world == 2 * n_global:
        # Partition the labels only. The second rank needs the prefix for
        # attention, convolution and GDN and for gradients through those states.
        row_idx = rank // 2
        half = rank % 2
        full_row = torch.from_numpy(arr[row_idx : row_idx + 1]).to(device, non_blocking=True)
        mid = (full_row.shape[1] - 1) // 2  # 512
        if half == 0:
            return full_row[:, :mid], full_row[:, 1 : mid + 1], global_tokens
        targets = full_row[:, 1:].clone()
        targets[:, :mid] = -100
        return full_row[:, :-1], targets, global_tokens
    raise ValueError(f"Unsupported world={world} for global_replay_rows={n_global}")


def run_worker(a: argparse.Namespace) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)

    manifest = json.loads((a.data / "sft-data-manifest.json").read_text())
    train_groups = torch.load(a.data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    subval_examples = torch.load(a.data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    row_width = manifest["row_width"]
    fw_train_rows = np.memmap(
        a.data / "fineweb-train-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_train_rows"], row_width),
    )
    fw_dev_rows = np.memmap(
        a.data / "fineweb-dev-1024.u32",
        dtype="<u4",
        mode="r",
        shape=(manifest["fineweb_dev_rows"], row_width),
    )

    global_math_micro = world * a.batch_math
    if global_math_micro * a.math_micro_per_step != 64:
        raise ValueError(f"Expected 64 math questions/step, got {global_math_micro * a.math_micro_per_step}")

    math_microbatches = build_epoch_schedule(
        train_groups,
        a.epochs,
        global_math_micro,
        a.math_micro_per_step,
        a.seed,
    )
    total_steps = len(math_microbatches) // a.math_micro_per_step
    if a.max_steps is not None:
        total_steps = min(total_steps, a.max_steps)
    math_microbatches = math_microbatches[: total_steps * a.math_micro_per_step]
    # Always lock global replay rows per step to 4 (4,096 tokens/step), identical to 0.8B/4B v3!
    replay_schedule = build_replay_schedule(manifest, total_steps, 4, a.seed)

    text_backbone, head = load_native_skip_parts(a.model, text_only=True)
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk Gated DeltaNet kernel, got {kernel}")

    raw_model = build_baseline_model(text_backbone, mode=a.mode, lm_head=head, grad_ckpt=not a.no_grad_ckpt)
    dtype = torch.bfloat16 if a.bf16_zero else torch.float32
    # The native loader returns frozen teacher parameters. Restore training
    # before building DDP and ZeRO, including in the no-warmup 4B smoke.
    if raw_model.family == "randdepth":
        raw_model.set_seam_warmup(False)
    else:
        raw_model.requires_grad_(True)
    if not any(p.requires_grad for p in raw_model.parameters()):
        raise RuntimeError("No trainable backbone parameters")
    raw_model = raw_model.to(device=device, dtype=dtype).train()
    original_convs = (
        configure_fla_convolution(raw_model, implementation=stock_forward_fla_backward)
        if a.fla_conv_backward
        else ()
    )

    design = {
        "scheme": "v3_external_baseline",
        "mode": a.mode,
        "family": raw_model.family,
        "is_dynamic": raw_model.is_dynamic,
        "short_depth": raw_model.short_depth,
        "full_depth": raw_model.full_depth,
        "base_model": str(a.model.resolve()),
        "sft_data": str(a.data.resolve()),
        "data_manifest_sha256": digest(a.data / "sft-data-manifest.json"),
        "context": a.context,
        "epochs": a.epochs,
        "total_steps": total_steps,
        "warmup_steps": a.warmup_steps,
        "seam_warmup_steps": a.seam_warmup_steps if raw_model.family == "randdepth" else 0,
        "posthoc_router_steps": a.posthoc_router_steps if raw_model.family == "randdepth" else 0,
        "world": world,
        "batch_math": a.batch_math,
        "math_micro_per_step": a.math_micro_per_step,
        "math_questions_per_step": 64,
        "fineweb_rows_per_step": 4,
        "replay_context": "full causal prefix, targets partitioned across pairs of ranks",
        "math_loss_weight": a.math_weight,
        "fineweb_loss_weight": round(1.0 - a.math_weight, 6),
        "lr_max": a.lr,
        "lr_min": a.lr_min,
        "weight_decay": a.weight_decay,
        "bf16_zero": a.bf16_zero,
        "tiled_resident_gib": a.tiled_resident_gib,
        "fla_conv_backward": a.fla_conv_backward,
        "grad_ckpt": not a.no_grad_ckpt,
        "independent_lm_head": raw_model.lm_head is not None,
        "gdn_kernel": kernel,
        "device": torch.cuda.get_device_name(device),
        "seed": a.seed,
    }

    if rank == 0:
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "design.json", design)
        val0 = evaluate_subval_baseline(raw_model, subval_examples, fw_dev_rows, a.context, a.eval_batch, device)
        write_json(a.out / "subval-step-0.json", val0)
        print(f"[{a.mode}] step 0 subval: {json.dumps(val0)}", flush=True)
    if world > 1:
        dist.barrier()

    def collate_rank_micro(micro_list: list[list[dict]], idx: int):
        g_micro = micro_list[idx]
        rank_slice = g_micro[rank * a.batch_math : (rank + 1) * a.batch_math]
        return collate_math_with_prompt_mask(
            rank_slice, a.context, device, pad_to_multiple=64, with_token_indices=True
        )

    # ==================== OPTIONAL STAGE 1: 300-step Frozen Seam Warmup (RandomDepth) ====================
    if raw_model.family == "randdepth" and a.seam_warmup_steps > 0:
        s1_steps = a.seam_warmup_steps
        s1_micros = build_epoch_schedule(
            train_groups, 1, global_math_micro, a.math_micro_per_step, a.seed + 500
        )[: s1_steps * a.math_micro_per_step]
        s1_replay = build_replay_schedule(manifest, s1_steps, 4, a.seed + 500)
        raw_model.set_seam_warmup(True)
        s1_opt, s1_trainable = make_optimizer(
            raw_model, lr=a.seam_lr, weight_decay=a.weight_decay, world=world, bf16_zero=a.bf16_zero, tiled_resident_gib=None
        )
        s1_student = (
            DistributedDataParallel(raw_model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
            if world > 1
            else raw_model
        )
        s1_rng = np.random.default_rng([a.seed, 501, rank])
        t_s1 = time.monotonic()
        for s1_step in range(1, s1_steps + 1):
            lr_s1 = cosine_lr(s1_step, s1_steps, min(30, max(1, s1_steps // 10)), a.seam_lr, a.lr_min)
            for pg in s1_opt.param_groups:
                pg["lr"] = lr_s1
            s1_opt.zero_grad(set_to_none=True)
            base_idx = (s1_step - 1) * a.math_micro_per_step
            local_tok = 0
            local_batches = []
            for m in range(a.math_micro_per_step):
                b = collate_rank_micro(s1_micros, base_idx + m)
                local_tok += int(b[3][0].numel())
                local_batches.append(b)
            tok_t = torch.tensor([local_tok], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(tok_t)
            global_tok = max(1, int(tok_t.item()))

            for ids, labels, prompt_mask, (valid_idx, _) in local_batches:
                with s1_student.no_sync() if world > 1 else nullcontext():
                    rand_mask = raw_model.sample_random_active_mask(labels, prompt_mask, s1_rng)
                    h_rand = s1_student(ids, active_mask=rand_mask)
                    ce_r, _ = chunked_ce_sum(h_rand, raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                    (a.math_weight * 0.65 * ce_r * (world / global_tok)).backward()

                    h_short = s1_student(ids, force_mode="short", prompt_mask=prompt_mask)
                    ce_s, _ = chunked_ce_sum(h_short, raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                    (a.math_weight * 0.35 * ce_s * (world / global_tok)).backward()

            fw_ids, fw_labels, fw_global_tok = replay_rank_slice(
                fw_train_rows, s1_replay[s1_step - 1], rank, world, device
            )
            h_fw = s1_student(fw_ids, force_mode="full")
            ce_fw, _ = chunked_ce_sum(h_fw, raw_model.output_weight, fw_labels, chunk=a.chunk)
            ((1.0 - a.math_weight) * ce_fw * (world / fw_global_tok)).backward()
            clip_bf16_grad_norm(s1_trainable, 1.0)
            s1_opt.step()
            if rank == 0 and (s1_step % 100 == 0 or s1_step == s1_steps):
                print(
                    f"[{a.mode} stage1-seam] step={s1_step}/{s1_steps} wall={time.monotonic()-t_s1:.1f}s "
                    f"mem={torch.cuda.max_memory_reserved(device)/(2**30):.2f}GiB",
                    flush=True,
                )
        del s1_student, s1_opt
        raw_model.set_seam_warmup(False)
        torch.cuda.empty_cache()
        if rank == 0:
            val_s1 = evaluate_subval_baseline(raw_model, subval_examples, fw_dev_rows, a.context, a.eval_batch, device)
            write_json(a.out / "subval-after-seam-warmup.json", val_s1)
            print(f"[{a.mode} stage1-seam] done: {json.dumps(val_s1)}", flush=True)
        if world > 1:
            dist.barrier()

    # ==================== MAIN STAGE 2: 2-Epoch Matched Full-Backbone SFT ====================
    opt, trainable = make_optimizer(
        raw_model,
        lr=a.lr,
        weight_decay=a.weight_decay,
        world=world,
        bf16_zero=a.bf16_zero,
        tiled_resident_gib=a.tiled_resident_gib,
    )
    student = (
        DistributedDataParallel(raw_model, device_ids=[local], broadcast_buffers=False, gradient_as_bucket_view=True)
        if world > 1
        else raw_model
    )

    mask_rng = np.random.default_rng([a.seed, 1777, rank])
    tick = time.monotonic()
    best_score = math.inf
    best_step = 0
    cum_math_tok = 0
    cum_fw_tok = 0

    for step in range(1, total_steps + 1):
        lr_now = cosine_lr(step, total_steps, a.warmup_steps, a.lr, a.lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        base_idx = (step - 1) * a.math_micro_per_step
        local_tok = 0
        local_batches = []
        for m in range(a.math_micro_per_step):
            b = collate_rank_micro(math_microbatches, base_idx + m)
            local_tok += int(b[3][0].numel())
            local_batches.append(b)
        tok_t = torch.tensor([local_tok], device=device, dtype=torch.float64)
        if world > 1:
            dist.all_reduce(tok_t)
        global_math_tok = max(1, int(tok_t.item()))
        cum_math_tok += global_math_tok

        step_math_ce_sum = 0.0
        step_fw_ce_sum = 0.0
        fw_global_tok = 4 * a.context

        for m, (ids, labels, prompt_mask, (valid_idx, _)) in enumerate(local_batches):
            with student.no_sync() if world > 1 else nullcontext():
                if raw_model.family == "hardtrunc":
                    h = student(ids)
                    ce_m, _ = chunked_ce_sum(h, raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                elif raw_model.family == "randdepth":
                    rand_mask = raw_model.sample_random_active_mask(labels, prompt_mask, mask_rng)
                    h = student(ids, active_mask=rand_mask)
                    ce_m, _ = chunked_ce_sum(h, raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                elif raw_model.family == "layerskip":
                    step_layer_rng = np.random.default_rng([a.seed, 991, step, m])
                    keep_mask = raw_model.sample_layer_keep_mask(step_layer_rng)
                    outs = student(ids, prompt_mask=prompt_mask, layer_keep_mask=keep_mask)
                    e0, e1, e2 = raw_model.exits
                    ce0, _ = chunked_ce_sum(outs[e0], raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                    ce1, _ = chunked_ce_sum(outs[e1], raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                    ce2, _ = chunked_ce_sum(outs[e2], raw_model.output_weight, labels, valid_indices=valid_idx, chunk=a.chunk)
                    ce_m = 0.25 * ce0 + 0.25 * ce1 + 0.50 * ce2
                else:
                    raise ValueError(raw_model.family)

                step_math_ce_sum += float(ce_m.detach().item())
                loss_math = a.math_weight * ce_m * (world / global_math_tok)
                loss_math.backward()

        # Final replay forward-backward outside no_sync() triggers single DDP bucket reduction
        fw_ids, fw_labels, fw_global_tok = replay_rank_slice(
            fw_train_rows, replay_schedule[step - 1], rank, world, device
        )
        if raw_model.family == "hardtrunc":
            h_fw = student(fw_ids)
        elif raw_model.family == "randdepth":
            h_fw = student(fw_ids, force_mode="full")
        else:
            outs_fw = student(fw_ids)
            h_fw = outs_fw[raw_model.full_depth]
        ce_fw, _ = chunked_ce_sum(h_fw, raw_model.output_weight, fw_labels, chunk=a.chunk)
        step_fw_ce_sum = float(ce_fw.detach().item())
        loss_fw = (1.0 - a.math_weight) * ce_fw * (world / fw_global_tok)
        loss_fw.backward()

        cum_fw_tok += fw_global_tok
        grad_norm = clip_bf16_grad_norm(trainable, 1.0)
        opt.step()

        if step == 1 or step % a.log_every == 0 or step == total_steps:
            m_vec = torch.tensor([step_math_ce_sum, step_fw_ce_sum], device=device, dtype=torch.float64)
            if world > 1:
                dist.all_reduce(m_vec)
            if rank == 0:
                row = {
                    "step": step,
                    "total_steps": total_steps,
                    "wall_sec": round(time.monotonic() - tick, 2),
                    "lr": round(lr_now, 8),
                    "grad_norm": round(float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm), 4),
                    "math_ce": round(float(m_vec[0].item()) / global_math_tok, 5),
                    f"fineweb_{a.context}_ce": round(float(m_vec[1].item()) / fw_global_tok, 5),
                    "memory_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (2**30), 2),
                    "memory_allocated_gib": round(torch.cuda.max_memory_allocated(device) / (2**30), 2),
                }
                with (a.out / "curve.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(f"[{a.mode}] {json.dumps(row)}", flush=True)

        if step % a.eval_every == 0 or step == total_steps:
            if rank == 0:
                val = evaluate_subval_baseline(raw_model, subval_examples, fw_dev_rows, a.context, a.eval_batch, device)
                write_json(a.out / f"subval-step-{step}.json", val)
                print(f"[{a.mode}] step {step} subval: {json.dumps(val)}", flush=True)
                if raw_model.family == "hardtrunc":
                    sel_score = val["subval_deep_ce"]
                elif raw_model.family == "randdepth":
                    sel_score = 0.5 * val["subval_rand30_ce"] + 0.5 * val["subval_deep_ce"]
                else:
                    e0, e1, e2 = raw_model.exits
                    sel_score = 0.25 * val[f"subval_exit{e0}_ce"] + 0.25 * val[f"subval_exit{e1}_ce"] + 0.50 * val[f"subval_exit{e2}_ce"]
                if sel_score <= best_score:
                    best_score = sel_score
                    best_step = step
                    save_checkpoint(a.out / "best.pt", raw_model, step, val, design)
                if step == total_steps:
                    save_checkpoint(a.out / "sft_final.pt", raw_model, step, val, design)
                    if raw_model.family != "randdepth" or a.posthoc_router_steps <= 0:
                        save_checkpoint(a.out / "final.pt", raw_model, step, val, design)
            if world > 1:
                dist.barrier()

    del student, opt
    torch.cuda.empty_cache()

    # ==================== STAGE 3: Isolated Post-Hoc Frozen-Backbone KL Router (RandomDepth) ====================
    posthoc_info = None
    if raw_model.family == "randdepth" and a.posthoc_router_steps > 0:
        # Load `best.pt` backbone weights so post-hoc router attaches to the selected best SFT checkpoint
        if world > 1:
            dist.barrier()
        best_ckpt = torch.load(a.out / "best.pt", map_location="cpu", weights_only=True)
        raw_model.load_state_dict(best_ckpt["model"], strict=True)
        raw_model.set_posthoc_router_only()
        r_steps = a.posthoc_router_steps
        r_micros = build_epoch_schedule(
            train_groups, 1, global_math_micro, a.math_micro_per_step, a.seed + 700
        )[: r_steps * a.math_micro_per_step]
        r_trainable = [p for p in raw_model.route.parameters() if p.requires_grad]
        r_opt = torch.optim.AdamW(r_trainable, lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
        t_r = time.monotonic()

        for r_step in range(1, r_steps + 1):
            lr_r = cosine_lr(r_step, r_steps, min(30, max(1, r_steps // 10)), 2e-4, 2e-5)
            for pg in r_opt.param_groups:
                pg["lr"] = lr_r
            r_opt.zero_grad(set_to_none=True)
            base_idx = (r_step - 1) * a.math_micro_per_step
            r_loss_acc = 0.0
            for m in range(a.math_micro_per_step):
                ids, labels, prompt_mask, _ = collate_rank_micro(r_micros, base_idx + m)
                w_dec, kl_def = raw_model.compute_kl_deficits_and_writer_feats(ids, labels, prompt_mask, chunk=a.chunk)
                scores = raw_model.route(w_dec.detach()).reshape(-1).float()
                loss_r = soft_route_loss(scores, kl_def, 0.30, world, device) / a.math_micro_per_step
                if w_dec.numel() == 0:
                    loss_r = loss_r + sum(p.sum() for p in r_trainable) * 0.0
                loss_r.backward()
                r_loss_acc += float(loss_r.detach().item())
            if world > 1:
                for p in r_trainable:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(r_trainable, 1.0)
            r_opt.step()
            if rank == 0 and (r_step % 50 == 0 or r_step == r_steps):
                print(
                    f"[{a.mode} posthoc-router] step={r_step}/{r_steps} loss={r_loss_acc:.5f} wall={time.monotonic()-t_r:.1f}s",
                    flush=True,
                )

        if rank == 0:
            # Evaluate Spearman correlation of post-hoc router vs true KL deficit on sub-val-300
            all_sc, all_kl = [], []
            raw_model.eval()
            for off in range(0, len(subval_examples), a.eval_batch):
                ids, labels, prompt_mask, _ = collate_math_with_prompt_mask(
                    subval_examples[off : off + a.eval_batch], a.context, device, pad_to_multiple=64, with_token_indices=True
                )
                w_dec, kl_def = raw_model.compute_kl_deficits_and_writer_feats(ids, labels, prompt_mask, chunk=a.chunk)
                if w_dec.numel() > 0:
                    with torch.no_grad():
                        sc = raw_model.route(w_dec).squeeze(-1).float()
                        all_sc.append(sc.detach().cpu().numpy())
                        all_kl.append(kl_def.detach().cpu().numpy())
            sc_np = np.concatenate(all_sc)
            kl_np = np.concatenate(all_kl)
            tau_70 = float(np.quantile(sc_np, 0.70))
            realized = float((sc_np > tau_70).mean())
            # Rank correlation without scipy dependency
            rx = np.argsort(np.argsort(sc_np)).astype(np.float64)
            ry = np.argsort(np.argsort(kl_np)).astype(np.float64)
            rx -= rx.mean()
            ry -= ry.mean()
            spearman = float((rx * ry).sum() / max(1e-12, math.sqrt((rx * rx).sum() * (ry * ry).sum())))
            posthoc_info = {
                "posthoc_router_steps": r_steps,
                "subval_decode_tokens": int(len(sc_np)),
                "subval_postrouter_tau_p70": round(tau_70, 6),
                "subval_postrouter_realized_deep_rate": round(realized, 5),
                "subval_postrouter_spearman_kl": round(spearman, 5),
            }
            val_final = best_ckpt["subval"]
            val_final["posthoc_router"] = posthoc_info
            save_checkpoint(a.out / "best.pt", raw_model, best_ckpt["step"], val_final, design)
            save_checkpoint(a.out / "final.pt", raw_model, best_ckpt["step"], val_final, design)
            write_json(a.out / "posthoc-router-subval.json", posthoc_info)
            print(f"[{a.mode} posthoc-router] subval: {json.dumps(posthoc_info)}", flush=True)
        if world > 1:
            dist.barrier()

    if rank == 0:
        final_val = json.loads((a.out / f"subval-step-{total_steps}.json").read_text())
        if posthoc_info is not None:
            final_val["posthoc_router"] = posthoc_info
        write_json(
            a.out / "done.json",
            {
                "mode": a.mode,
                "family": raw_model.family,
                "total_steps": total_steps,
                "best_step": best_step,
                "best_selection_score": round(best_score, 6),
                "final_subval": final_val,
                "wall_seconds": round(time.monotonic() - tick, 2),
                "max_memory_reserved_gib": round(torch.cuda.max_memory_reserved(device) / (2**30), 3),
                "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated(device) / (2**30), 3),
                "math_supervised_tokens": cum_math_tok,
                "fineweb_supervised_tokens": cum_fw_tok,
                "best_sha256": digest(a.out / "best.pt"),
                "final_sha256": digest(a.out / "final.pt"),
            },
        )

    for owner, name, original in reversed(original_convs):
        setattr(owner, name, original)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_launch(a: argparse.Namespace) -> None:
    if len(a.devices) not in (4, 8):
        raise ValueError(f"Expected 4 or 8 GPUs for exact v3 schedule parity, got {len(a.devices)}")
    indices, uuids, leases = reserve_cards(len(a.devices), a.devices, rocm=False)
    try:
        prev_pp = os.environ.get("PYTHONPATH", "")
        pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=",".join(uuids),
            OMP_NUM_THREADS="1",
            PYTHONPATH=pp,
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        )
        torchrun_bin = Path(sys.executable).with_name("torchrun")
        cmd = [
            str(torchrun_bin),
            "--standalone",
            f"--nproc_per_node={len(indices)}",
            str(Path(__file__).resolve()),
            "worker",
            "--mode",
            a.mode,
            "--model",
            str(a.model),
            "--data",
            str(a.data),
            "--out",
            str(a.out),
            "--context",
            str(a.context),
            "--epochs",
            str(a.epochs),
            "--batch-math",
            str(a.batch_math),
            "--math-micro-per-step",
            str(a.math_micro_per_step),
            "--math-weight",
            str(a.math_weight),
            "--lr",
            str(a.lr),
            "--lr-min",
            str(a.lr_min),
            "--seam-lr",
            str(a.seam_lr),
            "--weight-decay",
            str(a.weight_decay),
            "--warmup-steps",
            str(a.warmup_steps),
            "--seam-warmup-steps",
            str(a.seam_warmup_steps),
            "--posthoc-router-steps",
            str(a.posthoc_router_steps),
            "--chunk",
            str(a.chunk),
            "--eval-every",
            str(a.eval_every),
            "--eval-batch",
            str(a.eval_batch),
            "--log-every",
            str(a.log_every),
            "--seed",
            str(a.seed),
        ]
        if a.max_steps is not None:
            cmd.extend(["--max-steps", str(a.max_steps)])
        if a.bf16_zero:
            cmd.append("--bf16-zero")
        if a.tiled_resident_gib is not None:
            cmd.extend(["--tiled-resident-gib", str(a.tiled_resident_gib)])
        if a.fla_conv_backward:
            cmd.append("--fla-conv-backward")
        if a.no_grad_ckpt:
            cmd.append("--no-grad-ckpt")
        print(f"[launch {a.mode}] GPUs={indices} UUIDs={uuids}", flush=True)
        subprocess.run(cmd, env=env, check=True)
    finally:
        for lease in leases:
            lease.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("launch", "worker"):
        sp = sub.add_parser(name)
        sp.add_argument("--mode", choices=ALL_BASELINE_MODES, required=True)
        sp.add_argument("--model", type=Path, required=True)
        sp.add_argument("--data", type=Path, required=True)
        sp.add_argument("--out", type=Path, required=True)
        sp.add_argument("--context", type=int, default=1024)
        sp.add_argument("--epochs", type=int, default=2)
        sp.add_argument("--max-steps", type=int, default=None)
        sp.add_argument("--batch-math", type=int, default=2)
        sp.add_argument("--math-micro-per-step", type=int, default=4)
        sp.add_argument("--math-weight", type=float, default=0.8)
        sp.add_argument("--lr", type=float, default=6e-5)
        sp.add_argument("--lr-min", type=float, default=5e-6)
        sp.add_argument("--seam-lr", type=float, default=1.2e-4)
        sp.add_argument("--weight-decay", type=float, default=0.01)
        sp.add_argument("--warmup-steps", type=int, default=98)
        sp.add_argument("--seam-warmup-steps", type=int, default=300)
        sp.add_argument("--posthoc-router-steps", type=int, default=300)
        sp.add_argument("--chunk", type=int, default=256)
        sp.add_argument("--eval-every", type=int, default=400)
        sp.add_argument("--eval-batch", type=int, default=4)
        sp.add_argument("--log-every", type=int, default=25)
        sp.add_argument("--seed", type=int, default=3417)
        sp.add_argument("--bf16-zero", action="store_true")
        sp.add_argument("--tiled-resident-gib", type=float, default=None)
        sp.add_argument("--fla-conv-backward", action="store_true")
        sp.add_argument("--no-grad-ckpt", action="store_true")
        if name == "launch":
            sp.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "launch":
        run_launch(args)
    else:
        run_worker(args)


if __name__ == "__main__":
    main()

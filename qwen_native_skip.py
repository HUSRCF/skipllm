"""Scheme A: Native Qwen3.5-0.8B middle-skip dual-path + Gather-Scatter interleaved training & cached decode."""

import argparse
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace

FLA_RUNTIME = Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0")
if FLA_RUNTIME.is_dir() and str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))

from native_reader_gpu_availability import gpu_uuids, reserve_idle


def _ensure_isolated_gpu_for_cli():
    if (
        __name__ != "__main__"
        or len(sys.argv) < 2
        or sys.argv[1] not in ("verify-parity", "probe-cutpoints")
        or os.environ.get("_QWEN_SKIP_ISOLATED") == "1"
        or "-h" in sys.argv
        or "--help" in sys.argv
    ):
        return
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    known, _ = pre.parse_known_args(sys.argv[2:])
    uuids = gpu_uuids(known.devices)
    chosen_idx, chosen_uuid, lease = None, None, None
    for idx, uuid in zip(known.devices, uuids, strict=True):
        res = reserve_idle((uuid,))
        if res is not None:
            chosen_idx = str(idx)
            chosen_uuid, lease = res
            break
    if lease is None:
        raise RuntimeError(f"No idle RTX 4090 available among {known.devices}")
    try:
        prev_pp = os.environ.get("PYTHONPATH", "")
        pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=chosen_idx,
            OMP_NUM_THREADS="1",
            PYTHONPATH=pp,
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            _QWEN_SKIP_ISOLATED="1",
        )
        print(f"[{sys.argv[1]}] Isolated on GPU index={chosen_idx} uuid={chosen_uuid}", flush=True)
        subprocess.run([sys.executable, "-u", *sys.argv], env=env, check=True)
    finally:
        lease.close()
    sys.exit(0)


_ensure_isolated_gpu_for_cli()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5Config, Qwen3_5ForConditionalGeneration
from transformers.cache_utils import DynamicCache

from native_reader_qwen35_pilot import (
    configure_delta_kernel,
    grouped_log_probs,
    load_text_teacher,
    supports_packed_delta,
    teacher_terms,
    write_json,
)
from native_reader_qwen35 import gated_attention, project_bank


STATIC18_PRESETS = {
    # Cutpoint 1: L1-L12 + L19-L24 (drops L13-L18 = 6 layers; retains both L20 & L24 FullAttn)
    "static18_l1_12_l19_24": tuple(list(range(0, 12)) + list(range(18, 24))),
    # Cutpoint 2: L1-L14 + L21-L24 (drops L15-L20 = 6 layers; retains full final 4-layer period L21-L24)
    "static18_l1_14_l21_24": tuple(list(range(0, 14)) + list(range(20, 24))),
}
STATIC_PRESETS = {**STATIC18_PRESETS, "static24_l1_16_l25_32": tuple(range(16)) + tuple(range(24, 32))}

DYNAMIC_PRESETS = {
    # 15<->24L: Writer L1-L12 (0..11), optional Middle L13-L21 (12..20, 9 layers), Tail L22-L24 (21..23, 3 layers)
    "dyn15_24": (12, 21),
    # 16<->24L: Writer L1-L12 (0..11), optional Middle L13-L20 (12..19, 8 layers), Tail L21-L24 (20..23, 4 layers)
    "dyn16_24": (12, 20),
}
NATIVE_DYNAMIC_PRESETS = {**DYNAMIC_PRESETS, "dyn20_32": (16, 28)}


def run_layer_range(layers, h, pos_emb, position_ids, *, cache=None, grad_ckpt=False):
    for layer in layers:
        if grad_ckpt and h.requires_grad:
            h = checkpoint(
                layer,
                h,
                pos_emb,
                None,
                position_ids,
                None,
                use_reentrant=False,
            )
        else:
            h = layer(
                h,
                position_embeddings=pos_emb,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=cache,
            )
    return h


def route_slot_count(decode_tokens, deep_rate):
    if not decode_tokens:
        return 0
    return max(1, min(decode_tokens, int(round(deep_rate * decode_tokens))))


def build_gather_scatter_indices(active_mask, *, active_width=None):
    """Build right-padded gather indices and sentinel-guarded scatter indices from boolean [B, T] active_mask.

    If supplied, active_width is the known maximum active count, clamped to at least one.

    Returns:
      gather_pos: [B, K_max] int64 in [0, T-1]
      scatter_pos: [B, K_max] int64 in [0, T], where padded slots map to sentinel index T
      valid_k: [B, K_max] bool mask of true active slots
    """
    bsz, seq_len = active_mask.shape
    device = active_mask.device
    counts = active_mask.sum(dim=1)
    k_max = max(int(counts.max().item()), 1) if active_width is None else active_width

    # Sort ~active_mask stably so active_mask==True positions come first in exact chronological order!
    order = torch.argsort((~active_mask).to(torch.int32), dim=1, stable=True)
    gather_pos = order[:, :k_max]  # [B, K_max], values in [0, T-1]
    k_idx = torch.arange(k_max, device=device).unsqueeze(0)
    valid_k = k_idx < counts.unsqueeze(1)  # [B, K_max]
    scatter_pos = torch.where(valid_k, gather_pos, torch.full_like(gather_pos, seq_len))
    return gather_pos, scatter_pos, valid_k


class NativeSkipLM(nn.Module):
    """Native Qwen3.5 backbone supporting static pruned 18L, 24L, or middle-skip dynamic 15/16<->24L."""

    def __init__(
        self,
        text_model,
        mode="dyn15_24",
        *,
        lm_head=None,
        route_writer_grad=True,
        long_seq_ckpt_threshold=640,
    ):
        super().__init__()
        self.mode = mode
        self.config = text_model.config
        self.embed_tokens = text_model.embed_tokens
        if lm_head is not None and lm_head.weight.shape != self.embed_tokens.weight.shape:
            raise ValueError("The output head must match the embedding vocabulary and hidden width")
        self.lm_head = lm_head if lm_head is not None and lm_head.weight is not self.embed_tokens.weight else None
        self.rotary_emb = text_model.rotary_emb
        self.norm = text_model.norm
        self.route_writer_grad = route_writer_grad
        self.seam_only = False
        self.long_seq_ckpt_threshold = long_seq_ckpt_threshold
        self.pack_middle = False
        self.prefetch_route_width = False
        self.prefetched_route_widths = 0
        self.online_tail_mode = "separate"
        self.online_tail_batches = 0
        self.online_tail_split_projections = 0
        self.checkpoint_middle = False
        self.checkpoint_middle_threshold = float("inf")
        self.checkpoint_interleaved_middle = True
        self.checkpoint_interleaved_by_width = False
        self.checkpoint_interleaved_threshold = None

        all_layers = list(text_model.layers)
        if mode in ("native24", "native32"):
            if mode == "native32" and len(all_layers) != 32:
                raise ValueError(f"{mode} requires a 32-layer text backbone")
            self.is_dynamic = False
            self.keep_indices = tuple(range(len(all_layers)))
            self.layers = nn.ModuleList(all_layers)
            self.short_depth = len(self.layers)
            self.full_depth = len(self.layers)
            self.route = None
        elif mode in STATIC_PRESETS:
            self.is_dynamic = False
            self.keep_indices = STATIC_PRESETS[mode]
            if len(all_layers) != self.keep_indices[-1] + 1:
                raise ValueError(f"{mode} is incompatible with this text backbone depth")
            self.layers = nn.ModuleList([all_layers[i] for i in self.keep_indices])
            self.short_depth = len(self.layers)
            self.full_depth = len(self.layers)
            self.route = None
        elif mode in NATIVE_DYNAMIC_PRESETS:
            if len(all_layers) != int(mode.rsplit("_", 1)[1]):
                raise ValueError(f"{mode} is incompatible with this text backbone depth")
            self.is_dynamic = True
            w_end, t_start = NATIVE_DYNAMIC_PRESETS[mode]
            self.writer_end = w_end
            self.tail_start = t_start
            self.short_depth = w_end + (len(all_layers) - t_start)
            self.full_depth = len(all_layers)
            self.writer = nn.ModuleList(all_layers[:w_end])
            self.middle = nn.ModuleList(all_layers[w_end:t_start])
            self.tail = nn.ModuleList(all_layers[t_start:])
            width = self.config.hidden_size
            self.route = nn.Sequential(
                nn.Linear(width, width // 2),
                nn.SiLU(),
                nn.Linear(width // 2, 1),
            )
        else:
            raise ValueError(f"Unknown NativeSkipLM mode: {mode}")

    @property
    def embed_weight(self):
        return self.embed_tokens.weight

    @property
    def output_weight(self):
        return self.embed_weight if self.lm_head is None else self.lm_head.weight

    def logits(self, hidden):
        return F.linear(hidden, self.output_weight)

    def make_cache(self):
        return DynamicCache(config=self.config)

    def freeze_for_seam(self):
        """Train only the layers that consume the pruned residual stream."""
        if not self.is_dynamic and self.mode != "static24_l1_16_l25_32":
            raise ValueError(f"No seam-only boundary for {self.mode}")
        self.seam_only = True
        self.requires_grad_(False)
        self.norm.requires_grad_(True)
        if self.is_dynamic:
            self.tail.requires_grad_(True)
            self.route.requires_grad_(True)
            self.route_writer_grad = False
        else:
            self.layers[16:].requires_grad_(True)

    def forward_static(self, ids):
        bsz, seq_len = ids.shape
        pos_ids = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        with torch.no_grad() if self.seam_only else nullcontext():
            h = self.embed_tokens(ids)
            pos_emb = self.rotary_emb(h, pos_ids)
            if self.seam_only:
                h = run_layer_range(self.layers[:16], h, pos_emb, pos_ids)
        use_ckpt = self.training and seq_len > self.long_seq_ckpt_threshold
        layers = self.layers[16:] if self.seam_only else self.layers
        h = run_layer_range(layers, h, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt)
        return self.norm(h)

    def writer_inputs(self, ids):
        bsz, seq_len = ids.shape
        h = self.embed_tokens(ids)
        pos_ids = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        pos_emb = self.rotary_emb(h, pos_ids)
        return h, pos_emb, pos_ids

    def writer_blocks(self, hidden, pos_emb, pos_ids):
        use_ckpt = self.training and hidden.size(1) > self.long_seq_ckpt_threshold
        return run_layer_range(self.writer, hidden, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt)

    def writer_features(self, ids):
        with torch.no_grad() if self.seam_only else nullcontext():
            hidden, pos_emb, pos_ids = self.writer_inputs(ids)
            return self.writer_blocks(hidden, pos_emb, pos_ids), pos_emb, pos_ids

    def forward_writer(self, ids):
        h_w, pos_emb, pos_ids = self.writer_features(ids)
        feat = h_w if self.route_writer_grad else h_w.detach()
        scores = self.route(feat).squeeze(-1)
        return h_w, pos_emb, pos_ids, scores

    def paired_writer_features(self, first, second):
        if first.shape != second.shape or first.size(1) > self.long_seq_ckpt_threshold:
            raise ValueError("Paired Writer inputs must be equal in shape and run without Writer checkpointing")
        rows, width = first.shape

        def split_projection(forward):
            def run(input):
                if ((input.ndim == 3 and input.size(0) == 2 * rows)
                        or (input.ndim == 2 and input.size(0) == 2 * rows * width)):
                    return torch.cat([forward(part) for part in input.chunk(2)], dim=0)
                return forward(input)
            return run

        with ExitStack() as stack:
            for module in self.writer.modules():
                if isinstance(module, nn.Linear):
                    forward = module.forward
                    if "forward" in module.__dict__:
                        stack.callback(setattr, module, "forward", forward)
                    else:
                        stack.callback(delattr, module, "forward")
                    module.forward = split_projection(forward)
            return self.writer_features(torch.cat((first, second)))

    def full_middle_features(self, h_w, pos_emb, pos_ids):
        seq_len = h_w.shape[1]
        use_ckpt = self.training and seq_len > self.long_seq_ckpt_threshold
        with torch.no_grad() if self.seam_only else nullcontext():
            return run_layer_range(self.middle, h_w, pos_emb, pos_ids, cache=None,
                                   grad_ckpt=use_ckpt or self.should_checkpoint_middle(seq_len))

    def forward_from_writer(self, h_w, pos_emb, pos_ids, *, dual=True, prompt_mask=None):
        use_ckpt = self.training and h_w.size(1) > self.long_seq_ckpt_threshold
        h_mid_full = self.full_middle_features(h_w, pos_emb, pos_ids)
        h_deep = self.norm(run_layer_range(self.tail, h_mid_full, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt))
        if not dual:
            return h_deep, None
        h_short_in = torch.where(prompt_mask.unsqueeze(-1), h_mid_full, h_w) if prompt_mask is not None else h_w
        h_short = self.norm(run_layer_range(self.tail, h_short_in, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt))
        return h_deep, h_short

    def should_checkpoint_middle(self, sequence_length, *, interleaved=False):
        return (
            self.training
            and (not interleaved or self.checkpoint_interleaved_middle)
            and (self.checkpoint_middle or sequence_length > self.checkpoint_middle_threshold)
        )

    def forward_interleaved_from_writer(self, h_w, pos_emb, pos_ids, active_mask, *, active_width=None):
        """Exact Gather -> Parallel Middle -> Sentinel Scatter -> Parallel Tail."""
        merged = self.interleaved_middle_features(h_w, pos_emb, pos_ids, active_mask, active_width=active_width)
        use_ckpt = not self.pack_middle and self.training and h_w.size(1) > self.long_seq_ckpt_threshold
        return self.norm(run_layer_range(self.tail, merged, pos_emb, pos_ids, cache=None, grad_ckpt=use_ckpt))

    def interleaved_middle_features(self, h_w, pos_emb, pos_ids, active_mask, *, active_width=None):
        if self.pack_middle:
            return self.run_packed_middle(h_w, pos_emb, pos_ids, active_mask, active_width=active_width)
        return self.run_rectangular_middle(h_w, pos_emb, pos_ids, active_mask, active_width=active_width)

    def run_rectangular_middle(self, h_w, pos_emb, pos_ids, active_mask, *, active_width=None):
        bsz, seq_len, dim = h_w.shape
        cos_full, sin_full = pos_emb
        rot_dim = cos_full.shape[-1]

        gather_pos, scatter_pos, valid_k = build_gather_scatter_indices(active_mask, active_width=active_width)
        h_mid_in = h_w.gather(1, gather_pos.unsqueeze(-1).expand(-1, -1, dim))
        cos_mid = cos_full.gather(1, gather_pos.unsqueeze(-1).expand(-1, -1, rot_dim))
        sin_mid = sin_full.gather(1, gather_pos.unsqueeze(-1).expand(-1, -1, rot_dim))

        if self.checkpoint_interleaved_threshold is None:
            checkpoint_width = h_mid_in.size(1) if self.checkpoint_interleaved_by_width else seq_len
            use_ckpt = (
                (self.training and checkpoint_width > self.long_seq_ckpt_threshold)
                or self.should_checkpoint_middle(checkpoint_width, interleaved=True)
            )
        else:
            use_ckpt = (
                self.training and self.checkpoint_interleaved_middle
                and (self.checkpoint_middle or h_mid_in.size(1) > self.checkpoint_interleaved_threshold)
            )
        with torch.no_grad() if self.seam_only else nullcontext():
            h_mid_out = run_layer_range(
                self.middle,
                h_mid_in,
                (cos_mid, sin_mid),
                gather_pos,
                cache=None,
                grad_ckpt=use_ckpt,
            )
        # Zero out padded slots and scatter them into sentinel index `seq_len` so real slots are never overwritten
        h_mid_clean = h_mid_out * valid_k.unsqueeze(-1).to(h_mid_out.dtype)
        canvas = torch.cat([h_w, h_w[:, :1].detach() * 0.0], dim=1)
        return canvas.scatter(1, scatter_pos.unsqueeze(-1).expand(-1, -1, dim), h_mid_clean)[:, :seq_len, :]

    def forward_packed_tails(self, h_w, deep, pos_emb, pos_ids, active_mask, prompt_mask, *, active_width=None):
        short = torch.where(prompt_mask.unsqueeze(-1), deep, h_w) if prompt_mask is not None else h_w
        inter = self.interleaved_middle_features(h_w, pos_emb, pos_ids, active_mask, active_width=active_width)
        rows, length = h_w.shape[:2]

        def split_projection(forward):
            def run(hidden, *args, **kwargs):
                if ((hidden.ndim == 3 and hidden.shape[:2] == (3 * rows, length))
                        or (hidden.ndim == 2 and hidden.size(0) == 3 * rows * length)):
                    self.online_tail_split_projections += 1
                    return torch.cat([forward(part, *args, **kwargs) for part in hidden.chunk(3)])
                return forward(hidden, *args, **kwargs)

            return run

        with ExitStack() as stack:
            if self.online_tail_mode == "split-projections":
                for module in self.tail.modules():
                    if isinstance(module, nn.Linear):
                        forward = module.forward
                        if "forward" in module.__dict__:
                            stack.callback(setattr, module, "forward", forward)
                        else:
                            stack.callback(delattr, module, "forward")
                        module.forward = split_projection(forward)
            checkpoint_tail = (self.training and length > self.long_seq_ckpt_threshold
                               and self.online_tail_mode != "split-projections")
            packed = run_layer_range(self.tail, torch.cat((deep, short, inter)),
                                     tuple(torch.cat((part,) * 3) for part in pos_emb),
                                     torch.cat((pos_ids,) * 3), cache=None,
                                     grad_ckpt=checkpoint_tail)
        self.online_tail_batches += 1
        return self.norm(packed).chunk(3)

    def run_packed_middle(self, h_w, position, pos_ids, active_mask, *, active_width=None):
        _, length, width = h_w.shape
        indices = active_mask.flatten().nonzero(as_tuple=True)[0]
        if not indices.numel():
            return h_w
        # Only the known FLA adapter interprets the cumulative offsets
        # passed through seq_idx. Rectangular batches reset the stock
        # convolution and the recurrence at each sample boundary.
        for layer in self.middle:
            delta = getattr(layer, "linear_attn", None)
            if delta is not None and not supports_packed_delta(delta):
                return self.run_rectangular_middle(h_w, position, pos_ids, active_mask, active_width=active_width)
        lengths = active_mask.sum(1, dtype=torch.int32).cpu()
        offsets_cpu = F.pad(lengths[lengths > 0].cumsum(0, dtype=torch.int32), (1, 0))
        offsets = offsets_cpu.to(h_w.device)
        maximum = int(lengths.max())
        packed = SimpleNamespace(query_offsets=offsets, key_offsets=offsets, max_queries=maximum,
                                 max_keys=maximum, query_bank_indices=None)
        packed_position = tuple(x.flatten(0, 1).index_select(0, indices)[None] for x in position)
        packed_ids = pos_ids.flatten().index_select(0, indices)[None]

        def apply_layer(layer, hidden):
            if hasattr(layer, "linear_attn"):
                return layer(hidden, position_embeddings=packed_position, position_ids=packed_ids,
                             cu_seq_lens_q=offsets, cu_seqlens_cpu=offsets_cpu, seq_idx=(offsets, offsets_cpu))
            normed = layer.input_layernorm(hidden)
            bank = tuple(value[0].transpose(0, 1).contiguous()
                         for value in project_bank(layer.self_attn, normed, packed_position))
            hidden = hidden + gated_attention(layer.self_attn, normed, bank, packed_position, None, packed)
            return hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        with torch.no_grad() if self.seam_only else nullcontext():
            hidden = h_w.reshape(-1, width).index_select(0, indices)[None]
            for layer in self.middle:
                if not self.seam_only and self.should_checkpoint_middle(length, interleaved=True):
                    hidden = checkpoint(apply_layer, layer, hidden, use_reentrant=False)
                else:
                    hidden = apply_layer(layer, hidden)
        return h_w.reshape(-1, width).index_copy(0, indices, hidden[0]).view_as(h_w)

    @torch.no_grad()
    def build_auto_active_mask(self, h_deep, h_short, scores, prompt_mask, cfg, *, oracle_kl=None):
        labels = cfg["labels"]
        deep_rate = float(cfg["deep_rate"])
        use_router = bool(cfg.get("use_router", False))
        noise_std = float(cfg.get("noise_std", 0.15)) if self.training else 0.0
        chunk = int(cfg.get("chunk", 256))

        active_mask = prompt_mask.clone()
        dec_idx = cfg.get("decode_indices")
        if dec_idx is None:
            decode_mask = (labels != -100) & (~prompt_mask)
            dec_idx = decode_mask.reshape(-1).nonzero(as_tuple=True)[0]
        n_dec = int(dec_idx.numel())
        if n_dec == 0:
            return active_mask

        if use_router:
            sc_dec = scores.detach().reshape(-1).index_select(0, dec_idx).float()
            metric = sc_dec
            if noise_std > 0.0:
                std = sc_dec.std(correction=0).clamp_min(1e-4)
                noise = cfg.get("router_noise")
                if noise is None:
                    noise = torch.randn_like(sc_dec)
                elif noise.shape != sc_dec.shape:
                    raise ValueError("Supplied router noise must match the selected decode positions")
                metric = sc_dec + noise_std * std * noise
        elif oracle_kl is not None:
            metric = oracle_kl.detach()
        else:
            gold_dec = labels.reshape(-1).index_select(0, dec_idx)
            d_dec = h_deep.detach().reshape(-1, h_deep.shape[-1]).index_select(0, dec_idx)
            s_dec = h_short.detach().reshape(-1, h_short.shape[-1]).index_select(0, dec_idx)
            weight = self.output_weight
            kl_parts = []
            for off in range(0, n_dec, chunk):
                sl = slice(off, off + chunk)
                top_ids, target_logp, _ = teacher_terms(d_dec[sl], weight, gold_dec[sl], topk=64)
                logits_s = F.linear(s_dec[sl], weight).float()
                logp_s, _ = grouped_log_probs(logits_s, top_ids)
                kl_s = (target_logp.exp() * (target_logp - logp_s)).sum(-1).clamp_min(0.0)
                kl_parts.append(kl_s)
            metric = torch.cat(kl_parts, dim=0)

        k_keep = route_slot_count(n_dec, deep_rate)
        top_local = torch.topk(metric, k=k_keep, largest=True, sorted=False).indices
        chosen_flat = dec_idx.index_select(0, top_local)
        active_flat = active_mask.reshape(-1)
        active_flat.index_fill_(0, chosen_flat, True)
        return active_flat.view_as(active_mask)

    def forward(self, ids, *, dual=True, active_mask=None, prompt_mask=None,
                auto_interleave_cfg=None, prepare_oracle_kl=None, writer_features=None,
                return_active_mask=False):
        if not self.is_dynamic:
            paths = self.forward_static(ids), None, None, None
            return (*paths, None) if return_active_mask else paths
        if writer_features is None:
            h_w, pos_emb, pos_ids, scores = self.forward_writer(ids)
        else:
            h_w, pos_emb, pos_ids = writer_features
            scores = self.route(h_w if self.route_writer_grad else h_w.detach()).squeeze(-1)
        gather_options = {}
        route_width = None
        if (self.prefetch_route_width and h_w.is_cuda and h_w.size(0) > 1
                and active_mask is None and auto_interleave_cfg is not None
                and auto_interleave_cfg["use_router"] and "decode_indices" in auto_interleave_cfg
                and auto_interleave_cfg.get("active_width") is None
                and prepare_oracle_kl is None and not self.pack_middle):
            active_mask = self.build_auto_active_mask(None, None, scores, prompt_mask, auto_interleave_cfg)
            route_width = torch.empty((), dtype=torch.int64, device="cpu", pin_memory=True)
            route_width.copy_(active_mask.sum(dim=1).amax(), non_blocking=True)
            route_ready = torch.cuda.current_stream(h_w.device).record_event()

        pack_tail = (self.training and self.online_tail_mode != "separate" and dual and not self.pack_middle
                     and prepare_oracle_kl is None and auto_interleave_cfg is not None
                     and auto_interleave_cfg["use_router"]
                     and (self.online_tail_mode == "packed" or h_w.size(1) <= self.long_seq_ckpt_threshold))
        if pack_tail:
            if active_mask is None:
                active_mask = self.build_auto_active_mask(None, None, scores, prompt_mask, auto_interleave_cfg)
                active_width = auto_interleave_cfg.get("active_width")
                if active_width is not None:
                    gather_options["active_width"] = active_width
            h_mid_full = self.full_middle_features(h_w, pos_emb, pos_ids)
        else:
            h_deep, h_short = self.forward_from_writer(h_w, pos_emb, pos_ids, dual=dual, prompt_mask=prompt_mask)
        if route_width is not None:
            # The online decision only uses Writer scores. Wait for the scalar
            # copied before the Reader work, rather than draining that work.
            route_ready.synchronize()
            gather_options["active_width"] = max(1, int(route_width))
            self.prefetched_route_widths += 1
        if pack_tail:
            h_deep, h_short, h_inter = self.forward_packed_tails(
                h_w, h_mid_full, pos_emb, pos_ids, active_mask, prompt_mask, **gather_options)
            paths = h_deep, h_short, h_inter, scores
            return (*paths, active_mask) if return_active_mask else paths
        if active_mask is None and auto_interleave_cfg is not None:
            oracle_kl = prepare_oracle_kl(h_deep, h_short) if prepare_oracle_kl is not None else None
            active_mask = self.build_auto_active_mask(h_deep, h_short, scores, prompt_mask,
                                                      auto_interleave_cfg, oracle_kl=oracle_kl)
            active_width = auto_interleave_cfg.get("active_width")
            if active_width is not None:
                gather_options["active_width"] = active_width
        h_inter = (
            self.forward_interleaved_from_writer(h_w, pos_emb, pos_ids, active_mask, **gather_options)
            if active_mask is not None
            else None
        )
        paths = h_deep, h_short, h_inter, scores
        return (*paths, active_mask) if return_active_mask else paths

    @torch.inference_mode()
    def prefill_and_first_token(self, prompt_ids_tensor, cache):
        """Prefill 100% full depth on prompt_ids_tensor [1, P] and return first-step logits [1, 1, V]."""
        seq_len = prompt_ids_tensor.shape[1]
        h = self.embed_tokens(prompt_ids_tensor)
        pos_ids = torch.arange(seq_len, device=prompt_ids_tensor.device).unsqueeze(0)
        pos_emb = self.rotary_emb(h, pos_ids)
        if not self.is_dynamic:
            h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        else:
            h = run_layer_range(self.writer, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            h = run_layer_range(self.middle, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            h = run_layer_range(self.tail, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        h_last = self.norm(h[:, -1:])
        return self.logits(h_last)

    @torch.inference_mode()
    def decode_step(self, token_tensor, cache, global_pos, *, threshold=None, force_deep=None):
        """Single-token cached decode at explicit scalar `global_pos` (freezes middle states when skipped)."""
        h = self.embed_tokens(token_tensor)
        pos_ids = torch.tensor([[global_pos]], device=token_tensor.device, dtype=torch.int64)
        pos_emb = self.rotary_emb(h, pos_ids)

        if not self.is_dynamic:
            h = run_layer_range(self.layers, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
            return self.logits(self.norm(h)), True, 0.0

        h = run_layer_range(self.writer, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        score = float(self.route(h[:, -1]).item()) if (threshold is not None or force_deep is None) else 0.0
        if force_deep is not None:
            go_deep = bool(force_deep)
        elif threshold is None:
            go_deep = True
        else:
            go_deep = score > threshold

        if go_deep:
            h = run_layer_range(self.middle, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        h = run_layer_range(self.tail, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
        return self.logits(self.norm(h)), go_deep, score


def load_native_skip_parts(model_path, *, text_only=False):
    if text_only:
        from safetensors import safe_open

        model_path = Path(model_path)
        config = Qwen3_5Config.from_pretrained(model_path, local_files_only=True)
        text_backbone = load_text_teacher(model_path)
        if config.tie_word_embeddings:
            return text_backbone, None
        index = model_path / "model.safetensors.index.json"
        shard_name = (json.loads(index.read_text())["weight_map"]["lm_head.weight"]
                      if index.is_file() else "model.safetensors")
        with safe_open(model_path / shard_name, framework="pt", device="cpu") as shard:
            weight = shard.get_tensor("lm_head.weight")
        head = nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta", dtype=weight.dtype)
        head.weight = nn.Parameter(weight)
        return text_backbone, head

    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    return source.model.language_model, source.lm_head


def build_native_skip_model(model_path, mode, device, *, dtype=torch.float32, route_writer_grad=True, delta_mode="native"):
    text_backbone, head = load_native_skip_parts(model_path)
    kernel = configure_delta_kernel(text_backbone, delta_mode)
    model = NativeSkipLM(text_backbone, mode=mode, lm_head=head, route_writer_grad=route_writer_grad)
    return model.to(device=device, dtype=dtype), kernel


@torch.inference_mode()
def run_verify_parity(a):
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    subval = torch.load(a.sft_data / "math-subval-300.pt", map_location="cpu", weights_only=False)[: a.num_sequences]

    report = {}
    for mode in ("dyn15_24", "dyn16_24"):
        mode_res = {}
        for prec_name, use_bf16, delta_mode in (
            ("fp32_torch_exact", False, "torch"),
            ("bf16_fla_production", True, "native"),
        ):
            model, kernel = build_native_skip_model(
                a.model,
                mode,
                device,
                dtype=torch.float32,
                route_writer_grad=False,
                delta_mode=delta_mode,
            )
            model.eval()
            rng = np.random.default_rng(20261203)
            max_abs_diffs = []
            mean_abs_diffs = []
            top1_matches = 0
            total_resp_positions = 0

            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cuda", enabled=False)
            with ctx:
                for ex in subval:
                    full = ex["full_ids"].to(torch.int64).to(device)
                    inputs = full[:-1].unsqueeze(0)  # [1, T]
                    p_len = ex["prompt_len"]
                    seq_len = inputs.shape[1]

                    # 100% prompt active (`0 .. p_len-1`), random ~30% active on generated prefix (`p_len .. seq_len-1`)
                    mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
                    mask[0, :p_len] = True
                    if seq_len > p_len:
                        rand_draws = rng.random(seq_len - p_len) < 0.30
                        mask[0, p_len:] = torch.as_tensor(rand_draws, device=device)

                    # 1) Parallel Gather-Scatter forward
                    h_w, pos_emb, pos_ids, _ = model.forward_writer(inputs)
                    h_inter = model.forward_interleaved_from_writer(h_w, pos_emb, pos_ids, mask)
                    logits_parallel = model.logits(h_inter[:, p_len - 1 :, :]).float()  # [1, R, V]

                    # 2) Token-by-token state-freezing cached decode with explicit global_pos
                    cache = model.make_cache()
                    step_logits = []
                    # Prefill prompt `inputs[:, :p_len]` (positions `0 .. p_len-1`, all m_t=True!)
                    first_logit = model.prefill_and_first_token(inputs[:, :p_len], cache).float()
                    step_logits.append(first_logit)
                    for pos in range(p_len, seq_len):
                        tok_in = inputs[:, pos : pos + 1]
                        lg, _, _ = model.decode_step(
                            tok_in,
                            cache,
                            pos,
                            force_deep=bool(mask[0, pos].item()),
                        )
                        step_logits.append(lg.float())
                    logits_cached = torch.cat(step_logits, dim=1)  # [1, R, V]

                    diff = (logits_parallel - logits_cached).abs()
                    max_abs_diffs.append(float(diff.max().item()))
                    mean_abs_diffs.append(float(diff.mean().item()))
                    top1_matches += int((logits_parallel.argmax(-1) == logits_cached.argmax(-1)).sum().item())
                    total_resp_positions += int(logits_parallel.shape[1])

            del model
            torch.cuda.empty_cache()
            mode_res[prec_name] = {
                "kernel": kernel,
                "sequences": len(subval),
                "response_positions": total_resp_positions,
                "max_logit_abs_diff": round(max(max_abs_diffs), 7),
                "mean_logit_abs_diff": round(float(np.mean(mean_abs_diffs)), 7),
                "top1_argmax_agreement": round(top1_matches / total_resp_positions, 6),
                "top1_matches": top1_matches,
            }
            print(f"[parity {mode} {prec_name}] {mode_res[prec_name]}", flush=True)
        report[mode] = mode_res

    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, report)


@torch.inference_mode()
def run_probe_cutpoints(a):
    """Compare zero-shot sub-val NLL & greedy solve rate of static18 cutpoints and 15/16L short paths before SFT."""
    from types import SimpleNamespace
    from qwen_math_cot_sft import collate_math_examples
    from qwen_math_cot_v2 import install_latex_parser, read_jsonl, sanitize_inline_breaks, verify_completions
    from teacher_rollouts import write_jsonl

    install_latex_parser()
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    subval_pt = torch.load(a.sft_data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    subval_jsonl = read_jsonl(a.splits_dir / "subval-300.jsonl")[: a.greedy_questions]

    # Build temporary key for subval greedy check
    prompts_all = {r["id"]: r for r in read_jsonl(a.registered_data / "train-prompts.jsonl")}
    keys_all = {r["id"]: r for r in read_jsonl(a.registered_data / "train-key.jsonl")}

    candidates = [
        ("native24", "native24", True),
        ("static18_l1_12_l19_24", "static18_l1_12_l19_24", True),
        ("static18_l1_14_l21_24", "static18_l1_14_l21_24", True),
        ("dyn15_24_short15", "dyn15_24", False),
        ("dyn16_24_short16", "dyn16_24", False),
    ]

    results = {}
    for label, mode, go_deep_flag in candidates:
        model, _ = build_native_skip_model(a.model, mode, device, dtype=torch.float32, route_writer_grad=False)
        model.eval()
        # 1) Exact NLL on all 300 sub-val math CoT traces
        ce_sum = 0.0
        n_tok = 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for start in range(0, len(subval_pt), 4):
                batch = subval_pt[start : start + 4]
                inputs, labels = collate_math_examples(batch, 1024, device)
                valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
                gold = labels.reshape(-1).index_select(0, valid_idx)
                if not model.is_dynamic:
                    h = model.forward_static(inputs)
                else:
                    h_w, pos_emb, pos_ids, _ = model.forward_writer(inputs)
                    # Prompt positions always deep (`m_t=1` on prompt, `m_t=0` on response for short-path NLL!)
                    mask = torch.zeros_like(inputs, dtype=torch.bool)
                    for b_i, ex in enumerate(batch):
                        mask[b_i, : ex["prompt_len"]] = True
                    h = model.forward_interleaved_from_writer(h_w, pos_emb, pos_ids, mask)
                h_v = h.reshape(-1, h.shape[-1]).index_select(0, valid_idx)
                for off in range(0, int(gold.numel()), 256):
                    sl = slice(off, off + 256)
                    lg = model.logits(h_v[sl]).float()
                    ce_sum += float(F.cross_entropy(lg, gold[sl], reduction="sum").item())
                n_tok += int(gold.numel())

        # 2) Quick greedy generation on `greedy_questions` stratified sub-val items (prefill 24L for dynamic short!)
        from qwen_math_cot_v2 import FINAL, verify_math

        solved = 0
        for r in subval_jsonl:
            pids = tok.apply_chat_template(
                r["messages"],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
            p_tensor = torch.tensor([pids], dtype=torch.int64, device=device)
            cache = model.make_cache()
            emitted = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model.prefill_and_first_token(p_tensor, cache)
                nxt = int(lg[:, -1].argmax(-1).item())
                emitted.append(nxt)
                if nxt not in (248044, 248046):
                    for step_i in range(1, 320):
                        t_in = torch.tensor([[nxt]], dtype=torch.int64, device=device)
                        lg, _, _ = model.decode_step(
                            t_in,
                            cache,
                            len(pids) - 1 + step_i,
                            force_deep=go_deep_flag if model.is_dynamic else None,
                        )
                        nxt = int(lg[:, -1].argmax(-1).item())
                        emitted.append(nxt)
                        if nxt in (248044, 248046):
                            break
            stopped = bool(emitted and emitted[-1] in (248044, 248046))
            if stopped:
                txt = sanitize_inline_breaks(tok.decode(emitted[:-1], skip_special_tokens=False)).strip()
                body, _, last = txt.rpartition("\n")
                m = FINAL.fullmatch(last.strip())
                if m and body.strip():
                    ok = verify_math(
                        m[1].strip(),
                        keys_all[r["id"]]["answer"],
                        question=prompts_all[r["id"]]["messages"][0]["content"],
                    )
                    if ok is True:
                        solved += 1

        results[label] = {
            "subval_300_ce": round(ce_sum / n_tok, 6),
            "greedy_subset_questions": len(subval_jsonl),
            "greedy_subset_solved": solved,
            "greedy_subset_acc": round(solved / len(subval_jsonl), 4) if subval_jsonl else None,
        }
        print(f"[cutpoint {label}] {results[label]}", flush=True)
        del model
        torch.cuda.empty_cache()

    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    vp = sub.add_parser("verify-parity")
    vp.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    vp.add_argument("--sft-data", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/tokenized"))
    vp.add_argument("--num-sequences", type=int, default=16)
    vp.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    vp.add_argument("--out", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-native-skip/parity-16seq.json"))
    vp.set_defaults(run=run_verify_parity)

    pc = sub.add_parser("probe-cutpoints")
    pc.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    pc.add_argument("--sft-data", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/tokenized"))
    pc.add_argument("--splits-dir", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/splits"))
    pc.add_argument("--registered-data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    pc.add_argument("--greedy-questions", type=int, default=64)
    pc.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    pc.add_argument("--out", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-native-skip/cutpoint-zero-shot.json"))
    pc.set_defaults(run=run_probe_cutpoints)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

"""Qwen3.5's recurrent Writer feeding a shared read-only KV bank to gated Readers."""

from copy import deepcopy
from inspect import signature

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3_5.modeling_qwen3_5 import rotate_half

try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:
    varlen_attn = None

VARLEN_EXPLICIT_GQA = varlen_attn is not None and "enable_gqa" in signature(varlen_attn).parameters


def packed_reader_attention(query, key, value, query_offsets, key_offsets, max_queries, max_keys, *,
                            scale=None, query_bank_indices=None):
    if varlen_attn is None:
        raise RuntimeError("Reader packing requires PyTorch's varlen FlashAttention API")
    gqa = {"enable_gqa": query.size(1) != key.size(1)} if VARLEN_EXPLICIT_GQA else {}
    if query_bank_indices is None:
        return varlen_attn(query, key, value, query_offsets, key_offsets, max_queries, max_keys,
                           scale=scale, window_size=(-1, 0), **gqa)
    # ROCm's varlen kernel uses top-left causal alignment. Match Q/K lengths and
    # scatter only real queries to their absolute key positions before attention.
    padded = query.new_zeros((key.size(0), *query.shape[1:])).index_copy_(0, query_bank_indices, query)
    result = varlen_attn(padded, key, value, key_offsets, key_offsets, max_keys, max_keys,
                         scale=scale, window_size=(-1, 0), **gqa)
    return result.index_select(0, query_bank_indices)


def rotate_partial(x, position):
    cos, sin = (item.unsqueeze(1) for item in position)
    width = cos.shape[-1]
    first, rest = x[..., :width], x[..., width:]
    return torch.cat((first * cos + rotate_half(first) * sin, rest), dim=-1)


def project_bank(attention, x, position):
    dims = (*x.shape[:2], -1, attention.head_dim)
    keys = attention.k_norm(attention.k_proj(x).view(dims)).transpose(1, 2)
    values = attention.v_proj(x).view(dims).transpose(1, 2)
    return rotate_partial(keys, position), values


def gated_attention(attention, x, bank, position, mask, packed):
    b, t, _ = x.shape
    q, gate = attention.q_proj(x).view(b, t, -1, 2 * attention.head_dim).chunk(2, dim=-1)
    q = rotate_partial(attention.q_norm(q).transpose(1, 2), position)
    if packed is None:
        y, _ = sdpa_attention_forward(attention, q, *bank, mask, scaling=attention.scaling)
    else:
        # FlashAttention's varlen op does not inherit SDPA's autocast rule.
        dtype = torch.get_autocast_dtype(q.device.type) if torch.is_autocast_enabled(q.device.type) else q.dtype
        queries = q[0].transpose(0, 1).to(dtype).contiguous()
        keys, values = (value.to(dtype) for value in bank)
        y = packed_reader_attention(queries, keys, values, packed.query_offsets, packed.key_offsets,
                                    packed.max_queries, packed.max_keys, scale=attention.scaling,
                                    query_bank_indices=packed.query_bank_indices if torch.version.hip else None)
    y = y.reshape(b, t, -1).contiguous() * gate.reshape(b, t, -1).sigmoid()
    return attention.o_proj(y)


class BankAttention(nn.Module):
    def __init__(self, source, *, writer=False, new_reader=False):
        super().__init__()
        self.head_dim = source.head_dim
        self.num_key_value_groups = source.num_key_value_groups
        self.scaling = source.scaling
        self.is_causal = True
        self.q_proj = deepcopy(source.q_proj)
        self.q_norm = deepcopy(source.q_norm)
        self.o_proj = deepcopy(source.o_proj)
        if writer:
            self.k_proj = deepcopy(source.k_proj)
            self.v_proj = deepcopy(source.v_proj)
            self.k_norm = deepcopy(source.k_norm)
        if new_reader:
            nn.init.zeros_(self.o_proj.weight)

    def write(self, x, position):
        return project_bank(self, x, position)

    def forward(self, x, bank, position, mask, packed=None):
        return gated_attention(self, x, bank, position, mask, packed)


class ReaderBlock(nn.Module):
    def __init__(self, layer, source_attention, *, writer=False):
        super().__init__()
        has_attention = hasattr(layer, "self_attn")
        self.attention = BankAttention(layer.self_attn if has_attention else source_attention,
                                       writer=writer, new_reader=not has_attention)
        self.input_norm = deepcopy(layer.input_layernorm)
        self.output_norm = deepcopy(layer.post_attention_layernorm)
        self.mlp = deepcopy(layer.mlp)

    def finish(self, h, update):
        h = h + update
        return h + self.mlp(self.output_norm(h))

    def forward(self, h, bank, position, mask, packed=None):
        return self.finish(h, self.attention(self.input_norm(h), bank, position, mask, packed))


class Qwen35ReaderLM(nn.Module):
    """Copy the text Writer and FFNs. Only the Writer updates inference state."""

    def __init__(self, text, *, writer_layers=12, keep_tail=3, static_depth=None):
        super().__init__()
        layers = list(text.layers)
        if not 0 < writer_layers < len(layers) - keep_tail or not hasattr(layers[writer_layers - 1], "self_attn"):
            raise ValueError("The Writer must end on a full-attention layer before the optional Readers")
        if not text.config.tie_word_embeddings:
            raise ValueError("The pilot expects a tied text embedding and language head")
        self.config = deepcopy(text.config)
        self.writer_layers = writer_layers
        self.pack_writer = False
        self.embed = deepcopy(text.embed_tokens)
        self.rotary = deepcopy(text.rotary_emb)
        self.norm = deepcopy(text.norm)
        self.writer = nn.ModuleList(deepcopy(layers[:writer_layers - 1]))
        self.bank_writer = ReaderBlock(layers[writer_layers - 1], None, writer=True)

        middle = list(range(writer_layers, len(layers) - keep_tail))
        if static_depth is not None:
            count = static_depth - writer_layers - keep_tail
            if not 0 <= count <= len(middle):
                raise ValueError("Invalid fixed Reader depth")
            middle = [middle[(i + 1) * len(middle) // (count + 1)] for i in range(count)]
        tail = list(range(len(layers) - keep_tail, len(layers)))
        full = [i for i, layer in enumerate(layers) if hasattr(layer, "self_attn")]
        blocks = []
        for i in middle + tail:
            closest = min(full, key=lambda j: (abs(i - j), j))
            blocks.append(ReaderBlock(layers[i], layers[closest].self_attn))
        self.middle = nn.ModuleList(blocks[:len(middle)])
        self.tail = nn.ModuleList(blocks[len(middle):])
        self.reader_sources = [i + 1 for i in middle + tail]

    def make_cache(self):
        return DynamicCache(config=self.config)

    def write(self, ids, *, cache=None, start=0):
        h = self.embed(ids)
        positions = torch.arange(start, start + ids.shape[1], device=ids.device).unsqueeze(0)
        position = self.rotary(h, positions)
        mask = None
        if start and ids.shape[1] > 1:
            mask = torch.arange(start + ids.shape[1], device=ids.device) <= positions[..., None]
            mask = mask[:, None]
        for layer in self.writer:
            h = layer(h, position_embeddings=position,
                      attention_mask=mask if hasattr(layer, "self_attn") else None,
                      position_ids=positions, past_key_values=cache)
        x = self.bank_writer.input_norm(h)
        bank = self.bank_writer.attention.write(x, position)
        if cache is not None:
            bank = cache.update(*bank, self.writer_layers - 1)
        h = self.bank_writer.finish(h, self.bank_writer.attention(x, bank, position, mask))
        return h, bank, position, mask

    def read(self, h, bank, position, mask, *, short=False, packed=None):
        if not short:
            for reader in self.middle:
                h = reader(h, bank, position, mask, packed)
        for reader in self.tail:
            h = reader(h, bank, position, mask, packed)
        return self.norm(h)

    def pack_rectangular_writer(self, state, packed, query_indices):
        h, bank, position, mask = state
        h = h.flatten(0, 1).index_select(0, query_indices).unsqueeze(0)
        bank = tuple(value.transpose(1, 2)[packed.key_rows, packed.key_columns] for value in bank)
        position = tuple(value.index_select(1, packed.query_columns) for value in position)
        return h, bank, position, mask

    def write_packed(self, tokens, packed):
        from native_reader_qwen35_pilot import supports_packed_delta

        for layer in self.writer:
            delta = getattr(layer, "linear_attn", None)
            if delta is not None and not supports_packed_delta(delta):
                rows = packed.key_rows.index_select(0, packed.query_bank_indices)
                query_indices = rows * tokens.size(1) + packed.query_columns
                return self.pack_rectangular_writer(self.write(tokens), packed, query_indices)
        h = self.embed(tokens[packed.key_rows, packed.key_columns].unsqueeze(0))
        positions = packed.key_columns.unsqueeze(0)
        position = self.rotary(h, positions)
        full = packed._replace(query_offsets=packed.key_offsets, max_queries=packed.max_keys,
                               query_bank_indices=None)
        for layer in self.writer:
            if hasattr(layer, "linear_attn"):
                h = layer(h, position_embeddings=position, position_ids=positions,
                          cu_seq_lens_q=packed.key_offsets, cu_seqlens_cpu=packed.key_offsets_cpu,
                          seq_idx=(packed.key_offsets, packed.key_offsets_cpu))
            else:
                x = layer.input_layernorm(h)
                bank = tuple(value[0].transpose(0, 1).contiguous()
                             for value in project_bank(layer.self_attn, x, position))
                h = h + gated_attention(layer.self_attn, x, bank, position, None, full)
                h = h + layer.mlp(layer.post_attention_layernorm(h))
        x = self.bank_writer.input_norm(h)
        bank = tuple(value[0].transpose(0, 1).contiguous()
                     for value in self.bank_writer.attention.write(x, position))
        h = self.bank_writer.finish(h, self.bank_writer.attention(x, bank, position, None, full))
        return h.index_select(1, packed.query_bank_indices), bank, tuple(
            value.index_select(1, packed.query_bank_indices) for value in position), None

    def forward(self, tokens, *, dual=True, packed=None, query_indices=None):
        if packed is not None and self.pack_writer:
            state = self.write_packed(tokens, packed)
        else:
            state = self.write(tokens)
            if packed is not None:
                state = self.pack_rectangular_writer(state, packed, query_indices)
        deep = self.read(*state, packed=packed)
        short = self.read(*state, short=True, packed=packed) if dual else None
        return deep, short, state[0]

    def logits(self, features):
        return F.linear(features, self.embed.weight)

    def decode(self, ids, cache, start, *, short=False):
        state = self.write(ids, cache=cache, start=start)
        return self.logits(self.read(*state, short=short)[:, -1:])

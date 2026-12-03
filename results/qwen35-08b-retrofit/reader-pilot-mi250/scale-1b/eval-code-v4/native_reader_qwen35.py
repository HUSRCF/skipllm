"""Qwen3.5's recurrent Writer feeding a shared read-only KV bank to gated Readers."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3_5.modeling_qwen3_5 import rotate_half


def rotate_partial(x, position):
    cos, sin = (item.unsqueeze(1) for item in position)
    width = cos.shape[-1]
    first, rest = x[..., :width], x[..., width:]
    return torch.cat((first * cos + rotate_half(first) * sin, rest), dim=-1)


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
        dims = (*x.shape[:2], -1, self.head_dim)
        keys = self.k_norm(self.k_proj(x).view(dims)).transpose(1, 2)
        values = self.v_proj(x).view(dims).transpose(1, 2)
        return rotate_partial(keys, position), values

    def forward(self, x, bank, position, mask):
        b, t, _ = x.shape
        q, gate = self.q_proj(x).view(b, t, -1, 2 * self.head_dim).chunk(2, dim=-1)
        q = rotate_partial(self.q_norm(q).transpose(1, 2), position)
        y, _ = sdpa_attention_forward(self, q, *bank, mask, scaling=self.scaling)
        y = y.reshape(b, t, -1).contiguous() * gate.reshape(b, t, -1).sigmoid()
        return self.o_proj(y)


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

    def forward(self, h, bank, position, mask):
        return self.finish(h, self.attention(self.input_norm(h), bank, position, mask))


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

    def read(self, h, bank, position, mask, *, short=False):
        if not short:
            for reader in self.middle:
                h = reader(h, bank, position, mask)
        for reader in self.tail:
            h = reader(h, bank, position, mask)
        return self.norm(h)

    def forward(self, tokens, *, dual=True):
        state = self.write(tokens)
        deep = self.read(*state)
        short = self.read(*state, short=True) if dual else None
        return deep, short, state[0]

    def logits(self, features):
        return F.linear(features, self.embed.weight)

    def decode(self, ids, cache, start, *, short=False):
        state = self.write(ids, cache=cache, start=start)
        return self.logits(self.read(*state, short=short)[:, -1:])

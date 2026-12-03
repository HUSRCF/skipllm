"""Cache-free Qwen3.5 DeltaNet forward using grouped Q/K heads or value-first state."""

from functools import partial

from torch.nn import functional as F
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen


def _forward(block, original, chunk, grouped, value_first, hidden_states, cache_params=None,
             attention_mask=None, **kwargs):
    if cache_params is not None:
        return original(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)

    hidden = qwen.apply_mask_to_padding_states(hidden_states, attention_mask)
    batch, length, _ = hidden.shape
    mixed = block.in_proj_qkv(hidden).transpose(1, 2)
    gate = block.in_proj_z(hidden).reshape(-1, block.head_v_dim)
    beta = block.in_proj_b(hidden).sigmoid()
    decay = -block.A_log.float().exp() * F.softplus(block.in_proj_a(hidden).float() + block.dt_bias)

    convolve = getattr(block, "causal_conv1d_fn", qwen.causal_conv1d_fn)
    if convolve is None:
        mixed = F.silu(block.conv1d(mixed)[:, :, :length])
    else:
        mixed = convolve(mixed, block.conv1d.weight.squeeze(1), block.conv1d.bias,
                         activation=block.activation, **kwargs)
    query, key, value = mixed.transpose(1, 2).split((block.key_dim, block.key_dim, block.value_dim), dim=-1)
    query = query.reshape(batch, length, block.num_k_heads, block.head_k_dim)
    key = key.reshape_as(query)
    value = value.reshape(batch, length, block.num_v_heads, block.head_v_dim)
    if not grouped:
        repeats = block.num_v_heads // block.num_k_heads
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)
    recurrent, _ = chunk(query, key, value, g=decay, beta=beta, use_qk_l2norm_in_kernel=True,
                         state_v_first=value_first, cu_seqlens=kwargs.get("cu_seq_lens_q"),
                         cu_seqlens_cpu=kwargs.get("cu_seqlens_cpu"))
    return block.out_proj(block.norm(recurrent.reshape(-1, block.head_v_dim), gate).reshape(batch, length, -1))


def configure_student_gdn(model, *, grouped, value_first):
    """Install only on the student and return the forwards for matched numerical checks."""
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    blocks = [block for block in model.modules() if isinstance(block, qwen.Qwen3_5GatedDeltaNet)]
    if not blocks or any((block.num_k_heads, block.num_v_heads, block.head_k_dim, block.head_v_dim)
                         != (16, 32, 128, 128) for block in blocks):
        raise ValueError("The measured DeltaNet schedule requires the Qwen3.5-4B head layout")
    originals = []
    for block in blocks:
        original = block.forward
        originals.append((block, "forward", original))
        block.forward = partial(_forward, block, original, chunk_gated_delta_rule, grouped, value_first)
    return originals

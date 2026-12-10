"""Contiguous, non-reentrant checkpoint blocks for long replay."""

from torch.utils.checkpoint import checkpoint


def run_checkpoint_groups(layers, hidden, rotary, positions, group_size):
    def make_block(block):
        def forward(h, pos_emb, pos_ids):
            for layer in block:
                h = layer(h, position_embeddings=pos_emb, attention_mask=None,
                          position_ids=pos_ids, past_key_values=None)
            return h

        return forward

    # The closure binds each block for its later replay in reverse order.
    for offset in range(0, len(layers), group_size):
        block = list(layers[offset:offset + group_size])
        hidden = checkpoint(make_block(block), hidden, rotary, positions, use_reentrant=False)
    return hidden

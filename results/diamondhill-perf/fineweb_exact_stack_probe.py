"""Run the separately verified FFN, SwiGLU, and vocabulary optimizations together."""

from functools import partial
import sys

from ffn_accumulate_train_probe import main as direct_ffn
from swiglu_vector_train_probe import main as vector_swiglu
from vocab_column_train_probe import main as column_vocabulary


def train_exact_stack():
    train = partial(vector_swiglu, column_vocabulary)
    if "--probe-bypass-single-rank-ddp" in sys.argv:
        direct_ffn(train)
    else:
        train()


if __name__ == "__main__":
    if "--probe-vocab-partial" in sys.argv:
        from vocab_partial_retention_train_probe import main as fused_vocabulary

        fused_vocabulary(train_exact_stack)
    else:
        train_exact_stack()

"""Scope DeltaNet backward reuse to non-reentrant layer checkpoints."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar


inside_layer_checkpoint = ContextVar("inside_layer_checkpoint", default=False)
reuse_counts = Counter()


@contextmanager
def layer_checkpoint():
    token = inside_layer_checkpoint.set(True)
    try:
        yield
    finally:
        inside_layer_checkpoint.reset(token)


def checkpoint_contexts():
    return layer_checkpoint(), layer_checkpoint()

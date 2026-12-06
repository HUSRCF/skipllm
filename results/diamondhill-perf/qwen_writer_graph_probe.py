"""Capture one fixed-shape Writer and preserve caller buffers and accumulated gradients."""

from contextlib import ExitStack, contextmanager
import hashlib
import time
from unittest.mock import patch

import torch


def named_tensor_sha256(named_tensors):
    digest = hashlib.sha256()
    for name, tensor in named_tensors:
        if tensor is not None:
            digest.update(f"{name}\0".encode())
            digest.update(tensor.detach().reshape(-1).view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


@contextmanager
def writer_graph_scope(model, ids, *, guard_gradients, capture_embedding=True):
    if not model.training or getattr(model.config, "attention_dropout", 0) != 0:
        raise ValueError("Writer graph replay expects training with attention dropout disabled")
    reference = model.writer_features

    class Writer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = model.writer
            if capture_embedding:
                self.embed_tokens = model.embed_tokens
                self.rotary_emb = model.rotary_emb

        def forward(self, *inputs):
            if capture_embedding:
                hidden, rotary, positions = reference(*inputs)
                return hidden, *rotary, positions
            hidden, cos, sin, positions = inputs
            return model.writer_blocks(hidden, (cos, sin), positions)

    writer = Writer()
    parameters = tuple(writer.parameters())
    parameter_addresses = tuple(param.data_ptr() for param in parameters)
    started = time.monotonic()
    # torch.cuda.make_graphed_callables copies each subsequent batch into the sample input.
    if capture_embedding:
        sample = (ids.clone(),)
        grad_inputs = parameters
    else:
        with torch.no_grad():
            hidden, rotary, positions = model.writer_inputs(ids)
        hidden.requires_grad_()
        sample = (hidden, *rotary, positions.contiguous())
        grad_inputs = (hidden, *parameters)
    stream = torch.cuda.Stream(device=ids.device)
    stream.wait_stream(torch.cuda.current_stream(ids.device))
    with (torch.enable_grad(), torch.random.fork_rng(devices=[ids.device]),
          torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)):
        # hipBLASLt initializes resources for the stream used during capture.
        with torch.cuda.stream(stream):
            for _ in range(3):
                output = writer(*sample)
                hidden_out = output[0] if capture_embedding else output
                torch.autograd.grad(hidden_out, grad_inputs, torch.ones_like(hidden_out))
        stream.synchronize()
        del output, hidden_out
        allocated = torch.cuda.memory_allocated(ids.device)
        with patch.object(torch.cuda.graph, "default_capture_stream", stream):
            graph = torch.cuda.make_graphed_callables(writer, sample, num_warmup_iters=0)

    stats = dict(graph_bytes=torch.cuda.memory_allocated(ids.device) - allocated,
                 graph_setup_seconds=time.monotonic() - started, graph_dispatches=0, guarded_gradient_copies=0,
                 graph_includes_embedding=capture_embedding)
    enabled = graphed = False

    def select(active):
        nonlocal enabled
        enabled = active

    def features(tokens):
        nonlocal graphed
        graphed = enabled and model.training and torch.is_grad_enabled() and tokens.shape == ids.shape
        if not graphed:
            return reference(tokens)
        if tuple(param.data_ptr() for param in parameters) != parameter_addresses:
            raise RuntimeError("Writer parameter storage changed after graph capture")
        stats["graph_dispatches"] += 1
        if capture_embedding:
            hidden, cos, sin, positions = graph(tokens)
            return hidden, (cos, sin), positions
        hidden, rotary, positions = model.writer_inputs(tokens)
        return graph(hidden, *rotary, positions), rotary, positions

    def copy_first_gradient(param):
        def hook(gradient):
            if graphed and param.grad is None:
                # AccumulateGrad can otherwise adopt graph-owned storage before the next replay overwrites it.
                stats["guarded_gradient_copies"] += 1
                return gradient.clone()
            return gradient
        return hook

    with ExitStack() as stack:
        stack.enter_context(patch.object(model, "writer_features", features))
        if guard_gradients:
            for param in parameters:
                stack.callback(param.register_hook(copy_first_gradient(param)).remove)
        yield writer, select, stats

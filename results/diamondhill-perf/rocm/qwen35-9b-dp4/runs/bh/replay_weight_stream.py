"""Retain queued replay gradients through an explicit wait on their main stream."""

import torch

import qwen_replay_vocab


class ReplayWeightStream:
    def __init__(self, device, depth):
        self.stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event() for _ in range(depth)]
        self.done = [torch.cuda.Event() for _ in range(depth)]
        self.inflight = [None] * depth
        self.calls = 0

    def enqueue(self, dy0, hidden0, dy1, hidden1, destination):
        main = torch.cuda.current_stream(destination.device)
        slot = self.calls % len(self.ready)
        if self.inflight[slot] is not None:
            main.wait_event(self.done[slot])
            self.inflight[slot] = None
        inputs = (dy0, hidden0, dy1, hidden1, destination)
        # Release each reference only after enqueueing its wait on the main
        # stream. Recording main also handles a tensor allocated elsewhere.
        for tensor in inputs:
            tensor.record_stream(main)
        self.inflight[slot] = inputs
        self.ready[slot].record(main)
        self.stream.wait_event(self.ready[slot])
        with torch.cuda.stream(self.stream):
            qwen_replay_vocab._accumulate_weight_pair(*inputs)
            self.done[slot].record()
        self.calls += 1

    def finish(self):
        torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)
        for slot in range(len(self.inflight)):
            self.inflight[slot] = None

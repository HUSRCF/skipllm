"""Bound the replay dW work submitted concurrently with dX on gfx90a."""

import torch

import qwen_replay_vocab


class ReplayWeightStream:
    def __init__(self, device, depth):
        self.stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event() for _ in range(depth)]
        self.done = [torch.cuda.Event() for _ in range(depth)]
        self.calls = 0

    def enqueue(self, dy0, hidden0, dy1, hidden1, destination):
        main = torch.cuda.current_stream(destination.device)
        slot = self.calls % len(self.ready)
        if self.calls >= len(self.ready):
            main.wait_event(self.done[slot])
        self.ready[slot].record(main)
        self.stream.wait_event(self.ready[slot])
        for tensor in (dy0, hidden0, dy1, hidden1, destination):
            tensor.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            qwen_replay_vocab._accumulate_weight_pair(dy0, hidden0, dy1, hidden1, destination)
            self.done[slot].record()
        self.calls += 1

    def finish(self):
        torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)

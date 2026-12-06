"""Replay ordered FineWeb FFN backward with a bounded side stream for weight gradients."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from native_reader_gpu_availability import check_timing_gpu
from native_reader_wave64_swiglu import backward as swiglu_backward, wave64_swiglu


def add_partial(destination, partial, first):
    if first:
        destination.copy_(partial)
    else:
        destination.add_(partial)


class WeightGradientQueue:
    """Bound the number of weight GEMMs submitted ahead of the input-gradient chain."""

    def __init__(self, device, depth, *, max_rows=None, weight_first=False, stream=None, hold_submission=False,
                 input_before_wait=False, reuse_partial=False):
        if input_before_wait and (max_rows is not None or weight_first or hold_submission):
            raise ValueError("Moving dX ahead of the slot wait requires immutable inputs and immediate submission")
        self.stream = torch.cuda.Stream(device=device) if stream is None else stream
        self.ready = [torch.cuda.Event() for _ in range(depth)]
        self.completed = [torch.cuda.Event() for _ in range(depth)]
        self.next = 0
        self.calls = 0
        self.weight_first = weight_first
        self.hold_submission = hold_submission
        self.input_before_wait = input_before_wait
        self.reuse_partial = reuse_partial
        self.partial_storage = None
        self.pending = []
        self.scratch = None
        if max_rows is not None:
            # Independent aligned inputs protect queued reads from compiler buffer reuse.
            self.scratch = [tuple(torch.empty((max_rows, width), device=device, dtype=torch.bfloat16)
                                  for width in (2048, 4096)) for _ in range(depth)]

    def backward(self, source, weight, gradient, destination, first):
        main = torch.cuda.current_stream(source.device)
        slot = self.next
        if len(self.pending) == len(self.completed):
            self.flush()
        if self.input_before_wait:
            # Only the prior dW uses this queue slot. dX reads the current
            # immutable inputs while that dW is still in flight.
            self.ready[slot].record(main)
            input_gradient = gradient @ weight
        if self.calls >= len(self.completed):
            main.wait_event(self.completed[slot])
        if self.scratch is not None:
            hidden_slot, gradient_slot = self.scratch[slot]
            rows = source.size(0)
            # A contiguous view preserves the original GEMM leading dimensions.
            hidden = hidden_slot.flatten()[:source.numel()].view(rows, source.size(1))
            incoming = gradient_slot.flatten()[:gradient.numel()].view(rows, gradient.size(1))
            hidden.copy_(source)
            incoming.copy_(gradient)
        else:
            hidden, incoming = source, gradient
            hidden.record_stream(self.stream)
            incoming.record_stream(self.stream)
        if not self.input_before_wait:
            self.ready[slot].record(main)
        if not self.hold_submission:
            self.stream.wait_event(self.ready[slot])
        if not self.weight_first and not self.input_before_wait:
            input_gradient = gradient @ weight
        if self.hold_submission:
            self.pending.append((slot, hidden, incoming, destination, first))
        else:
            self.launch(slot, hidden, incoming, destination, first)
        if self.weight_first:
            input_gradient = gradient @ weight
        self.next = (slot + 1) % len(self.completed)
        self.calls += 1
        return input_gradient

    def launch(self, slot, hidden, incoming, destination, first):
        with torch.cuda.stream(self.stream):
            if self.reuse_partial:
                elements = destination.numel()
                if self.partial_storage is None or self.partial_storage.numel() < elements:
                    self.partial_storage = incoming.new_empty((elements,))
                partial = self.partial_storage[:elements].view_as(destination)
                torch.mm(incoming.T, hidden, out=partial)
            else:
                partial = incoming.T @ hidden
            add_partial(destination, partial, first)
            self.completed[slot].record()

    def flush(self):
        count = len(self.pending)
        for slot, hidden, incoming, destination, first in self.pending:
            self.stream.wait_event(self.ready[slot])
            self.launch(slot, hidden, incoming, destination, first)
        self.pending.clear()
        return count

    def finish(self):
        self.flush()
        torch.cuda.current_stream(self.stream.device).wait_stream(self.stream)


class Replay:
    def __init__(self, lengths, layers):
        device = torch.device("cuda")
        self.lengths = lengths
        self.parameters = [torch.nn.Parameter(torch.randn(shape, device=device) * .02)
                           for _ in range(layers) for shape in ((4096, 768), (768, 2048))]
        weights = list(zip(self.parameters[::2], self.parameters[1::2], strict=True))
        self.cast_weights = [(gate.detach().bfloat16(), down.detach().bfloat16()) for gate, down in weights]
        self.destinations = [torch.empty_like(weight) for weight in self.parameters]
        self.panels = []
        for rows in lengths:
            inputs = []
            for gate, _ in self.cast_weights:
                before = torch.randn((rows, 768), device=device, dtype=torch.bfloat16)
                projected = before @ gate.T
                inputs.append((before, projected, wave64_swiglu(projected)))
            seed = torch.randn((rows, 768), device=device, dtype=torch.bfloat16) * .02
            self.panels.append((inputs, seed))

    @staticmethod
    def backward_serial(source, weight, gradient, destination, first):
        input_gradient = gradient @ weight
        add_partial(destination, gradient.T @ source, first)
        return input_gradient

    def backward(self, panel, first, queue=None, *, projections="both"):
        tensors, incoming = self.panels[panel]
        backward_gate = queue.backward if queue is not None and projections in ("gate-up", "both") else self.backward_serial
        backward_down = queue.backward if queue is not None and projections in ("down", "both") else self.backward_serial

        for layer in reversed(range(len(tensors))):
            before, projected, activation = tensors[layer]
            gate, down = self.cast_weights[layer]
            activation_gradient = backward_down(activation, down, incoming, self.destinations[2 * layer + 1], first)
            packed_gradient = swiglu_backward(projected, activation_gradient)
            incoming = backward_gate(before, gate, packed_gradient, self.destinations[2 * layer], first)
        return incoming

    def update(self, queue=None, *, projections="both"):
        outputs = [self.backward(index, index == 0, queue, projections=projections)
                   for index in range(len(self.panels))]
        if queue is not None:
            queue.finish()
        return outputs

    def gradients_and_adam(self, queue=None, *, projections="both"):
        inputs = self.update(queue, projections=projections)
        weights = [torch.nn.Parameter(weight.detach().clone()) for weight in self.parameters]
        for weight, gradient in zip(weights, self.destinations, strict=True):
            weight.grad = gradient.clone()
        optimizer = torch.optim.AdamW(weights, lr=6e-4, fused=True)
        torch.nn.utils.clip_grad_norm_(weights, 1.)
        optimizer.step()
        return {"input_gradients": inputs, "raw_weight_gradients": [x.clone() for x in self.destinations],
                "updated_weights": weights, "exp_avg": [optimizer.state[w]["exp_avg"] for w in weights],
                "exp_avg_sq": [optimizer.state[w]["exp_avg_sq"] for w in weights]}


def time_updates(run, repeats):
    samples = []
    for _ in range(2):
        run()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {"median_ms": statistics.median(samples), "samples_ms": samples,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30}


def bitwise_equal(a, b):
    representation = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
    return torch.equal(a.view(representation), b.view(representation))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(49152, 32768))
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--projections", nargs="+", choices=("both", "gate-up", "down"), default=("both",))
    parser.add_argument("--weight-first", action="store_true", help="Submit the weight GEMM before the input GEMM")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--tuning-table", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or min(*args.rows, args.repeats, args.layers) <= 0:
        parser.error("Expose one GPU and use positive layer, row and repeat counts")
    if args.tuning_table is not None:
        from torch.cuda import tunable

        tunable.enable(True)
        tunable.tuning_enable(False)
        tunable.set_filename("/dev/null")
        if not tunable.read_file(str(args.tuning_table)):
            parser.error("The supplied TunableOp table did not load")
    check_timing_gpu()
    torch.manual_seed(379)
    replay = Replay(args.rows, args.layers)
    reference = replay.gradients_and_adam()
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "hip": torch.version.hip,
              "rows": args.rows, "layers": args.layers, "weight_first": args.weight_first,
              "reference_first": time_updates(replay.update, args.repeats),
              "variants": []}
    cases = [(projections, staged, depth) for projections in args.projections
             for staged in (False, True) for depth in (1, 2, 4)]
    for projections, staged, depth in reversed(cases) if args.reverse else cases:
        queue = WeightGradientQueue(torch.device("cuda"), depth, max_rows=max(args.rows) if staged else None,
                                    weight_first=args.weight_first)
        candidate = replay.gradients_and_adam(queue, projections=projections)
        matches = {name: all(bitwise_equal(a, b) for a, b in zip(reference[name], candidate[name], strict=True))
                   for name in reference}
        del candidate
        timing = time_updates(lambda: replay.update(queue, projections=projections), args.repeats)
        report["variants"].append({"projections": projections, "queue_depth": depth, "staged": staged,
                                   "bitwise_equal": matches, **timing})
        queue.finish()
        del queue
    report["reference_last"] = time_updates(replay.update, args.repeats)
    check_timing_gpu()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(all(row["bitwise_equal"].values()) for row in report["variants"]):
        raise RuntimeError("A deferred gradient differs from the serial replay")


if __name__ == "__main__":
    main()

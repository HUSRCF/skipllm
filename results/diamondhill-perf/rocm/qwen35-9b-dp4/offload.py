"""Bounded CPU optimizer staging for the 9B DP4 probe."""

import torch


from qwen_tiled_adamw import PipelinedTiledGPUAdamW, TiledGPUAdamW, fused_tile


class PipelinedCPUAdamW(torch.optim.Optimizer):
    """Overlap BF16 transfers with FP32 fused AdamW on the owning ZeRO rank."""

    def __init__(self, params, lr, betas, weight_decay=.01, eps=1e-8, tile_mib=64):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps))
        self.tile = (tile_mib << 20) // 2
        self.slots = None

    def load_state_dict(self, state_dict):
        from native_reader_qwen35_pilot import load_fp32_master_state_dict

        load_fp32_master_state_dict(self, state_dict, offload_cpu=True)

    def _setup(self, device):
        self.stream = torch.cuda.Stream(device=device)
        self.slots = [{
            "grad": torch.empty(self.tile, dtype=torch.bfloat16, pin_memory=True),
            "weight": torch.empty(self.tile, dtype=torch.bfloat16, pin_memory=True),
            "ready": torch.cuda.Event(),
            "copied": torch.cuda.Event(),
            "used": False,
        } for _ in range(2)]
        self.float_grad = torch.empty(self.tile, dtype=torch.float32)

    def _tiles(self):
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if param.dtype != torch.bfloat16 or not param.is_contiguous() or not param.grad.is_contiguous():
                    raise ValueError("The staged 9B optimizer requires contiguous BF16 weights and gradients")
                state = self.state[param]
                new = not state
                if new:
                    state.update(master=torch.empty(param.shape, dtype=torch.float32),
                                 exp_avg=torch.zeros(param.shape, dtype=torch.float32),
                                 exp_avg_sq=torch.zeros(param.shape, dtype=torch.float32),
                                 step=torch.zeros((), dtype=torch.float32))
                state["step"].add_(1)
                views = [param.view(-1), param.grad.view(-1), *(state[name].view(-1)
                         for name in ("master", "exp_avg", "exp_avg_sq"))]
                for start in range(0, param.numel(), self.tile):
                    part = slice(start, start + self.tile)
                    yield tuple(view[part] for view in views), state["step"], group, new

    def _stage(self, slot, task):
        (weight, grad, _master, _first, _second), _, _, new = task
        n = grad.numel()
        if slot["used"]:
            slot["copied"].synchronize()
        with torch.cuda.stream(self.stream):
            slot["grad"][:n].copy_(grad, non_blocking=True)
            if new:
                slot["weight"][:n].copy_(weight, non_blocking=True)
            slot["ready"].record()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Explicit gradients are required")
        tiles = iter(self._tiles())
        task = next(tiles, None)
        if task is None:
            return
        if self.slots is None:
            self._setup(task[0][0].device)
        stream = torch.cuda.current_stream(self.stream.device)
        self.stream.wait_stream(stream)
        current, next_slot = self.slots
        self._stage(current, task)
        while task is not None:
            following = next(tiles, None)
            if following is not None:
                self._stage(next_slot, following)
            (weight, grad, master, first, second), step, group, new = task
            n = grad.numel()
            current["ready"].synchronize()
            if new:
                master.copy_(current["weight"][:n])
            incoming = self.float_grad[:n]
            incoming.copy_(current["grad"][:n])
            fused_tile(master, incoming, first, second, step, group)
            current["weight"][:n].copy_(master)
            with torch.cuda.stream(self.stream):
                weight.copy_(current["weight"][:n], non_blocking=True)
                current["copied"].record()
            current["used"] = True
            current, next_slot = next_slot, current
            task = following
        # ZeRO broadcasts the updated contiguous replicas on the caller stream.
        stream.wait_stream(self.stream)


class CrossoverTiledGPUAdamW(PipelinedTiledGPUAdamW):
    """Compare scheduling with one state layout and the same reserved buffers."""

    mode = "pipeline"

    def _serial_scratch(self):
        return self.scratch[0]

    def step(self, closure=None):
        if self.mode == "serial":
            return TiledGPUAdamW.step(self, closure)
        return super().step(closure, defer_download=self.mode == "overlap")

    def drain_state_writes(self):
        if self.scratch is not None:
            self.download.synchronize()

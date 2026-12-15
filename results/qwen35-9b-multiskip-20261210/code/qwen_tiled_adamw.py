"""Shard a BF16 replica update through bounded FP32 AdamW staging."""

import torch


def fused_tile(master, grad, first_moment, second_moment, step, group):
    beta1, beta2 = group["betas"]
    torch._fused_adamw_([master], [grad], [first_moment], [second_moment], [], [step],
                        lr=group["lr"], beta1=beta1, beta2=beta2, eps=group["eps"],
                        weight_decay=group["weight_decay"], amsgrad=False, maximize=False,
                        grad_scale=None, found_inf=None)


class TiledGPUAdamW(torch.optim.Optimizer):
    """Use the stock fused GPU update with bounded FP32 gradient and state staging."""

    state_names = ("master", "exp_avg", "exp_avg_sq")

    def __init__(self, params, lr, betas, weight_decay=.01, eps=1e-8,
                 resident_gib=9, tile_mib=64, pinned_state=False):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps))
        self.resident_bytes = int(resident_gib * (1 << 30))
        self.bytes_left = self.resident_bytes
        self.tile = (tile_mib << 20) // 4
        self.pinned_state = pinned_state
        self.scratch = None

    def _allocate_state_buffer(self, param):
        size = param.numel() * 4
        resident = size <= self.bytes_left
        buffer = torch.empty(
            param.shape, device=param.device if resident else "cpu", dtype=torch.float32,
            pin_memory=self.pinned_state and not resident,
        )
        if resident:
            self.bytes_left -= size
        return buffer

    @torch.no_grad()
    def load_state_dict(self, state_dict):
        # The saved tensors may all be mapped to CPU. Restore their placement
        # under the current budget and avoid the base loader's BF16 conversion.
        super().load_state_dict({**state_dict, "state": {}})
        params_by_id = {
            index: param
            for saved, current in zip(state_dict["param_groups"], self.param_groups, strict=True)
            for index, param in zip(saved["params"], current["params"], strict=True)
        }
        self.bytes_left = self.resident_bytes
        for index, saved in state_dict["state"].items():
            param = params_by_id.get(index)
            if param is None:
                self.state[index] = saved
            elif saved:
                restored = {name: self._allocate_state_buffer(param).copy_(saved[name])
                            for name in self.state_names}
                restored["step"] = saved["step"].detach().to(device=param.device, dtype=torch.float32, copy=True)
                self.state[param] = restored

    def _setup(self, device):
        self.grad = torch.empty(self.tile, device=device, dtype=torch.float32)
        self.scratch = [torch.empty_like(self.grad) for _ in self.state_names]
        if not self.pinned_state:
            self.host = [torch.empty(self.tile, dtype=torch.float32, pin_memory=True)
                         for _ in self.state_names]

    def _serial_scratch(self):
        return self.scratch

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Explicit gradients are required")
        pinned_copy_stream = None
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if not param.is_contiguous() or not param.grad.is_contiguous():
                    raise ValueError("Tiled AdamW requires contiguous tensors")
                state = self.state[param]
                new = not state
                if new:
                    for name in self.state_names:
                        state[name] = self._allocate_state_buffer(param)
                    state["step"] = torch.zeros((), device=param.device, dtype=torch.float32)
                state["step"].add_(1)
                if self.scratch is None:
                    self._setup(param.device)
                scratch = self._serial_scratch()
                weight = param.view(-1)
                grad = param.grad.view(-1)
                flat = [state[name].view(-1) for name in self.state_names]
                on_cpu = [value.device.type == "cpu" for value in flat]
                stream = torch.cuda.current_stream(param.device)
                for start in range(0, param.numel(), self.tile):
                    part = slice(start, start + self.tile)
                    count = weight[part].numel()
                    working = []
                    for index, (value, offloaded) in enumerate(zip(flat, on_cpu, strict=True)):
                        storage = scratch[index][:count] if offloaded else value[part]
                        if new:
                            if index == 0:
                                storage.copy_(weight[part])
                            else:
                                storage.zero_()
                        elif offloaded:
                            source = value[part]
                            if not self.pinned_state:
                                self.host[index][:count].copy_(source)
                                source = self.host[index][:count]
                            storage.copy_(source, non_blocking=True)
                        working.append(storage)
                    self.grad[:count].copy_(grad[part])
                    fused_tile(working[0], self.grad[:count], working[1], working[2], state["step"], group)
                    weight[part].copy_(working[0])
                    if any(on_cpu):
                        for index, offloaded in enumerate(on_cpu):
                            if offloaded:
                                target = flat[index][part] if self.pinned_state else self.host[index][:count]
                                target.copy_(working[index], non_blocking=True)
                        if not self.pinned_state:
                            stream.synchronize()
                            for index, offloaded in enumerate(on_cpu):
                                if offloaded:
                                    flat[index][part].copy_(self.host[index][:count])
                        else:
                            pinned_copy_stream = stream
        if pinned_copy_stream is not None:
            # CPU state may be inspected immediately after optimizer.step().
            pinned_copy_stream.synchronize()


class PipelinedTiledGPUAdamW(TiledGPUAdamW):
    """Stage pinned FP32 optimizer state on separate upload and download streams."""

    def __init__(self, *args, staging_slots=2, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.pinned_state:
            raise ValueError("GPU optimizer pipelining requires page-locked CPU state")
        if staging_slots < 1:
            raise ValueError("At least one GPU staging slot is required")
        self.staging_slots = staging_slots

    def _setup(self, device):
        self.grad = torch.empty(self.tile, device=device, dtype=torch.float32)
        self.upload = torch.cuda.Stream(device=device)
        self.download = torch.cuda.Stream(device=device)
        self.scratch = [[torch.empty_like(self.grad) for _ in self.state_names]
                        for _ in range(self.staging_slots)]

    @torch.no_grad()
    def step(self, closure=None, *, defer_download=False):
        if closure is not None:
            raise ValueError("Explicit gradients are required")
        slot = 0
        compute = None
        returned = [None] * self.staging_slots
        # Keep each event alive until its consumer stream has finished.
        events = []
        for group in self.param_groups:
            for param in group["params"]:
                if param.grad is None:
                    continue
                if not param.is_contiguous() or not param.grad.is_contiguous():
                    raise ValueError("Tiled AdamW requires contiguous tensors")
                if compute is None:
                    compute = torch.cuda.current_stream(param.device)
                    if self.scratch is None:
                        self._setup(param.device)
                    self.upload.wait_stream(compute)
                state = self.state[param]
                new = not state
                if new:
                    state.update((name, self._allocate_state_buffer(param)) for name in self.state_names)
                    state["step"] = torch.zeros((), device=param.device, dtype=torch.float32)
                state["step"].add_(1)
                weight = param.view(-1)
                grad = param.grad.view(-1)
                flat = [state[name].view(-1) for name in self.state_names]
                offloaded = [index for index, state_buffer in enumerate(flat) if state_buffer.device.type == "cpu"]
                for start in range(0, weight.numel(), self.tile):
                    part = slice(start, start + self.tile)
                    count = min(weight.numel() - start, self.tile)
                    working = [buffer[part] for buffer in flat]
                    if offloaded:
                        scratch = self.scratch[slot]
                        staged, updated, downloaded = (torch.cuda.Event() for _ in range(3))
                        events.append((staged, updated, downloaded))
                        with torch.cuda.stream(self.upload):
                            if returned[slot] is not None:
                                self.upload.wait_event(returned[slot])
                            for index in offloaded:
                                working[index] = scratch[index][:count]
                                if not new:
                                    working[index].copy_(flat[index][part], non_blocking=True)
                            staged.record()
                        compute.wait_event(staged)
                    if new:
                        working[0].copy_(weight[part])
                        working[1].zero_()
                        working[2].zero_()
                    self.grad[:count].copy_(grad[part])
                    fused_tile(working[0], self.grad[:count], working[1], working[2], state["step"], group)
                    weight[part].copy_(working[0])
                    if offloaded:
                        updated.record(compute)
                        with torch.cuda.stream(self.download):
                            self.download.wait_event(updated)
                            for index in offloaded:
                                flat[index][part].copy_(working[index], non_blocking=True)
                            downloaded.record()
                        returned[slot] = downloaded
                        slot = (slot + 1) % self.staging_slots
        if compute is not None and not defer_download:
            # Finish the CPU state writes and ensure callers see updated weights.
            self.download.synchronize()
            compute.synchronize()

"""Measure fused FFN activation while leaving the Qwen projections intact."""

from eager_swiglu import FusedSwiGLU


def install_swiglu(model, dtype):
    if model.config.hidden_act != "silu":
        raise ValueError("The experiment requires a SiLU backbone")
    counts = {}
    modules = [module for module in model.modules()
               if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn"))]
    if len(modules) != model.full_depth or any(m.gate_proj.out_features != 12288 for m in modules):
        raise ValueError("The experiment requires the 9B SwiGLU layout")

    def replace(module):
        original = module.forward

        def forward(hidden):
            if not module.training or hidden.size(-2) < 1024:
                return original(hidden)
            gate, up = module.gate_proj(hidden), module.up_proj(hidden)
            if gate.dtype != dtype or up.dtype != dtype or not gate.is_contiguous() or not up.is_contiguous():
                return module.down_proj(module.act_fn(gate) * up)
            length = hidden.size(-2)
            counts[length] = counts.get(length, 0) + 1
            combined = FusedSwiGLU.apply(gate, up, ("direct", 4096, 8), None)
            return module.down_proj(combined)

        module.forward = forward

    for module in modules:
        replace(module)
    return counts

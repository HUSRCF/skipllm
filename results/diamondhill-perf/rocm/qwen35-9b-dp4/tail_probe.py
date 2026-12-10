"""Audit SFT tail batching and pack the two oracle paths before routing."""

from base64 import b64encode
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
import json
import os
from unittest.mock import patch

import numpy as np
import torch


@contextmanager
def deferred_head_scope(sft, stats):
    from qwen_sft_deferred_projection_probe import deferred_projection_scope

    ddp_factory = sft.DistributedDataParallel
    stock_loss = sft.forward_loss_native_skip
    select = prepare = finish = queue = None
    in_no_sync = False
    deferred = False
    stats["deferred_head_calls"] = 0

    @wraps(stock_loss)
    def forward_loss(*args, **kwargs):
        nonlocal deferred
        if in_no_sync and kwargs["training"] and kwargs["is_math_batch"]:
            if deferred:
                raise RuntimeError("Each deferred scope must contain only one math microbatch")
            select(True)
            prepare()
            deferred = True
        return stock_loss(*args, **kwargs)

    with ExitStack() as stack:
        def wrap_ddp(model, *args, **kwargs):
            nonlocal select, prepare, finish, queue
            if model.output_weight is model.embed_weight:
                raise RuntimeError("This vocabulary probe expects an independent output head")
            ddp = ddp_factory(model, *args, **kwargs)
            select, prepare, finish, queue = stack.enter_context(deferred_projection_scope(model, "vocab"))
            original = ddp.no_sync

            @contextmanager
            def no_sync():
                nonlocal in_no_sync, deferred
                with original():
                    mark = queue.calls
                    in_no_sync = True
                    commit = False
                    try:
                        yield
                        commit = True
                    finally:
                        in_no_sync = False
                        if deferred:
                            try:
                                finish(commit=commit)
                            finally:
                                select(False)
                                deferred = False
                            stats["deferred_head_calls"] += queue.calls - mark

            stack.enter_context(patch.object(ddp, "no_sync", no_sync))
            return ddp

        stack.enter_context(patch.object(sft, "DistributedDataParallel", wrap_ddp))
        stack.enter_context(patch.object(sft, "forward_loss_native_skip", forward_loss))
        yield
    if not stats["deferred_head_calls"]:
        raise RuntimeError("No vocabulary weight gradient was deferred")


@contextmanager
def split_oracle_projections(tail, rows, length):
    def split_projection(forward):
        @wraps(forward)
        def run(hidden, *args, **kwargs):
            if ((hidden.ndim == 3 and hidden.shape[:2] == (2 * rows, length))
                    or (hidden.ndim == 2 and hidden.size(0) == 2 * rows * length)):
                return torch.cat([forward(part, *args, **kwargs) for part in hidden.chunk(2)])
            return forward(hidden, *args, **kwargs)

        return run

    with ExitStack() as stack:
        for module in tail.modules():
            if isinstance(module, torch.nn.Linear):
                stack.enter_context(patch.object(module, "forward", split_projection(module.forward)))
        yield


@contextmanager
def tail_scope(sft, out, *, pair_oracle, defer_head=False, audit_routes=False):
    import qwen_native_skip as native

    stats = {"oracle_tail_pairs": 0}
    original_tail = native.NativeSkipLM.forward_from_writer
    original_evaluate = sft.evaluate_subval_native
    original_mask = native.NativeSkipLM.build_auto_active_mask
    rank = int(os.environ["RANK"])
    first_update = True
    first_routes = []

    @wraps(original_tail)
    def paired_oracle(model, h_w, pos_emb, pos_ids, *, dual=True, prompt_mask=None):
        if not (model.training and dual and h_w.size(1) <= model.long_seq_ckpt_threshold):
            return original_tail(model, h_w, pos_emb, pos_ids, dual=dual, prompt_mask=prompt_mask)
        deep = model.full_middle_features(h_w, pos_emb, pos_ids)
        short = torch.where(prompt_mask.unsqueeze(-1), deep, h_w) if prompt_mask is not None else h_w
        projections = nullcontext()
        if model.online_tail_mode == "split-projections":
            projections = split_oracle_projections(model.tail, *h_w.shape[:2])
        with projections:
            hidden = native.run_layer_range(
                model.tail, torch.cat((deep, short)), tuple(torch.cat((part, part)) for part in pos_emb),
                torch.cat((pos_ids, pos_ids)), cache=None, grad_ckpt=False,
            )
        stats["oracle_tail_pairs"] += 1
        return model.norm(hidden).chunk(2)

    @wraps(original_evaluate)
    def evaluate_panel(model, examples, fw_rows, args, device):
        return original_evaluate(model, examples[:32], fw_rows[:8], args, device)

    @wraps(original_mask)
    def capture_mask(model, h_deep, h_short, scores, prompt_mask, cfg, *, oracle_kl=None):
        mask = original_mask(model, h_deep, h_short, scores, prompt_mask, cfg, oracle_kl=oracle_kl)
        if first_update and model.training:
            first_routes.append((bool(cfg.get("use_router")), mask.detach().clone()))
        return mask

    with ExitStack() as stack:
        stack.enter_context(patch.object(sft, "evaluate_subval_native", evaluate_panel))
        if pair_oracle:
            stack.enter_context(patch.object(native.NativeSkipLM, "forward_from_writer", paired_oracle))
        if defer_head:
            stack.enter_context(deferred_head_scope(sft, stats))
        if audit_routes:
            stack.enter_context(patch.object(native.NativeSkipLM, "build_auto_active_mask", capture_mask))
        if rank == 0 or audit_routes:
            clip = sft.clip_bf16_grad_norm

            def inspect_gradient(parameters, max_norm):
                nonlocal first_update
                if first_update and rank == 0:
                    parameters = list(parameters)
                    stride = 65537
                    parts = [p.grad.detach().flatten()[::stride] for p in parameters if p.grad is not None]
                    values = torch.cat(parts).float().cpu().numpy().astype("<f4", copy=False)
                    (out / "first-gradient-sample.json").write_text(json.dumps({
                        "before_clipping": True, "rank": 0, "stride": stride, "count": values.size,
                        "float32_le_base64": b64encode(values.tobytes()).decode("ascii"),
                    }) + "\n")
                if first_update and audit_routes:
                    routes = []
                    for online, mask in first_routes:
                        packed = np.packbits(mask.cpu().numpy().reshape(-1), bitorder="little")
                        routes.append({"online": online, "shape": list(mask.shape),
                                       "packed_little_endian": b64encode(packed.tobytes()).decode("ascii")})
                    (out / f"first-routes-rank{rank}.json").write_text(json.dumps(routes) + "\n")
                    first_routes.clear()
                first_update = False
                return clip(parameters, max_norm)

            stack.enter_context(patch.object(sft, "clip_bf16_grad_norm", inspect_gradient))
        yield stats

    if pair_oracle and not stats["oracle_tail_pairs"]:
        raise RuntimeError("Oracle tail batching was enabled but never used")

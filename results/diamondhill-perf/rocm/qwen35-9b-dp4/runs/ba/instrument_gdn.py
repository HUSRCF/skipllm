"""Patch a private FLA 0.6 snapshot and one isolated SFT benchmark copy."""

from pathlib import Path
import sys


def apply(path, changes):
    source = path.read_text()
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"{path}: Expected one match for {old!r}")
        source = source.replace(old, new)
    compile(source, str(path), "exec")
    path.write_text(source)


path = Path(sys.argv[1])
apply(path, (
    ("from fla.backends import dispatch\n",
     "from fla.backends import dispatch\nfrom replay_gdn import inside_layer_checkpoint, reuse_counts\n"),
    ("    chunk_size: int = 64,\n):\n    g_input =",
     "    chunk_size: int = 64,\n    retain_for_backward: bool = False,\n):\n    g_input ="),
    ("    return g, o, A, final_state, initial_state, g_input\n",
     """    result = g, o, A, final_state, initial_state, g_input
    return (*result, w, h, v_new) if retain_for_backward else result
"""),
    ("    chunk_size: int = 64,\n):\n    w, u = recompute_w_u_fwd(",
     "    chunk_size: int = 64,\n    retained: tuple = (),\n):\n    if not retained:\n        w, u = recompute_w_u_fwd("),
    ("""        k=k,
        v=v,
        beta=beta,
        A=A,
        g=g,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )

    if cp_context is not None:
        initial_state = expand_h0(initial_state, context=cp_context)

    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=False,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
        chunk_size=chunk_size,
    )
    dv = chunk_bwd_dv_local(""",
     """            k=k,
            v=v,
            beta=beta,
            A=A,
            g=g,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

        if cp_context is not None:
            initial_state = expand_h0(initial_state, context=cp_context)

        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
            chunk_size=chunk_size,
        )
    else:
        w, h, v_new = retained
        reuse_counts[int(q.size(1))] += 1
    dv = chunk_bwd_dv_local("""),
    ("        g, o, A, final_state, initial_state, g_input = chunk_gated_delta_rule_fwd(",
     """        retain_for_backward = (
            inside_layer_checkpoint.get()
            and q.dtype == torch.bfloat16
            and q.size(0) == 1 and q.size(1) >= 1024
            and q.shape[2:] == (32, 128) and v.shape[2:] == (32, 128)
            and cp_context is None and cu_seqlens is None and initial_state is None
            and not output_final_state and chunk_size == 64
        )
        g, o, A, final_state, initial_state, g_input, *retained = chunk_gated_delta_rule_fwd("""),
    ("            chunk_size=chunk_size,\n        )\n        ctx.save_for_backward(",
     "            chunk_size=chunk_size,\n            retain_for_backward=retain_for_backward,\n        )\n        ctx.save_for_backward("),
    ("            dt_bias,\n        )\n        ctx.scale",
     "            dt_bias,\n            *retained,\n        )\n        ctx.scale"),
    ("            dt_bias,\n        ) = ctx.saved_tensors",
     "            dt_bias,\n            *retained,\n        ) = ctx.saved_tensors"),
    ("            chunk_size=ctx.chunk_size,\n        )\n        if ctx.use_qk_l2norm_in_kernel:",
     "            chunk_size=ctx.chunk_size,\n            retained=tuple(retained),\n        )\n        if ctx.use_qk_l2norm_in_kernel:"),
))

apply(Path("qwen_native_skip.py"), (
    ("def run_layer_range(layers, h, pos_emb, position_ids, *, cache=None, grad_ckpt=False):",
     """from replay_gdn import checkpoint_contexts

REUSE_CHECKPOINT_GDN = os.environ.get("REUSE_CHECKPOINT_GDN") == "1"


def run_layer_range(layers, h, pos_emb, position_ids, *, cache=None, grad_ckpt=False):"""),
    ("        if grad_ckpt and h.requires_grad:\n            h = checkpoint(",
     """        if grad_ckpt and h.requires_grad:
            context = {}
            if REUSE_CHECKPOINT_GDN and h.size(1) >= 1024 and hasattr(layer, "linear_attn"):
                context["context_fn"] = checkpoint_contexts
            h = checkpoint("""),
    ("                use_reentrant=False,\n            )\n        else:",
     "                use_reentrant=False,\n                **context,\n            )\n        else:"),
))

apply(Path("qwen_native_skip_sft.py"), (
    ('        design["fused_replay_vocab_gradient"] = True',
     """        design["fused_replay_vocab_gradient"] = True
    if os.environ.get("REUSE_CHECKPOINT_GDN") == "1":
        design["reuse_checkpoint_gdn"] = True"""),
    ('        event_zero = phase_events[0][-1]',
     """        if os.environ.get("REUSE_CHECKPOINT_GDN") == "1":
            from replay_gdn import reuse_counts

            write_json(a.out / f"benchmark-gdn-reuse-rank-{rank}.json", reuse_counts)
        event_zero = phase_events[0][-1]"""),
))

"""Pair full recovery writes on one training state and audit the resumed state."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"Expected one training marker for {old!r}")
    source = source.replace(old, new)


replace(
    '''            recovery.save(raw_model, opt, mask_rng, {
                "step": step, "best_step": best_step, "best_score": best_score if math.isfinite(best_score) else None,
                "math_supervised_tokens": cum_math_supervised, "fineweb_supervised_tokens": cum_fw_supervised,
                "wall_seconds": time.monotonic() - tick,
            })''',
    '''            checkpoint_progress = {
                "step": step, "best_step": best_step, "best_score": best_score if math.isfinite(best_score) else None,
                "math_supervised_tokens": cum_math_supervised, "fineweb_supervised_tokens": cum_fw_supervised,
                "wall_seconds": time.monotonic() - tick,
            }
            if rank == 0:
                print("checkpoint writer: overlapped", flush=True)
            recovery.save(raw_model, opt, mask_rng, checkpoint_progress)
            if os.environ.get("CHECKPOINT_REPLAY_SERIAL") == "1":
                from reference_resume import SFTRecovery as ReferenceRecovery

                # The second writer receives the same live tensors and RNG state.
                shadow_out = a.out.parent / "serial"
                shadow_out.mkdir(parents=True, exist_ok=True)
                if rank == 0:
                    print("checkpoint writer: serial", flush=True)
                ReferenceRecovery(shadow_out, recovery.signature, rank, world, device).save(
                    raw_model, opt, mask_rng, checkpoint_progress,
                )''',
)
replace(
    "                    archive_weights(a.out, raw_model, step, val, design, final=is_final)",
    "                    pass  # The probe records complete state hashes below instead of a final weight archive.",
)
replace(
    '    if a.online_tail_mode != "separate":\n        print(json.dumps(dict(rank=rank, online_tail_mode=a.online_tail_mode,',
    '''    from final_state_audit import parameters, tensor_digest

    torch.cuda.synchronize(device)
    local_state = ((key + (name,), value) for key, parameter in parameters(opt.optim)
                   for name, value in sorted(opt.optim.state.get(parameter, {}).items()))
    members = {"optimizer": tensor_digest(local_state)}
    if rank == 0:
        members["model"] = tensor_digest(raw_model.state_dict().items())
    write_json(a.out / f"end-state-rank-{rank}.json", members)

    if a.online_tail_mode != "separate":
        print(json.dumps(dict(rank=rank, online_tail_mode=a.online_tail_mode,''',
)
compile(source, str(path), "exec")
path.write_text(source)

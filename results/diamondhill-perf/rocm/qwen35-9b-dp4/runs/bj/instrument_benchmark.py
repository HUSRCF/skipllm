"""Add measurement-only checks to a private copy of the production entry."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"{path}: Expected one match for {old!r}")
    source = source.replace(old, new)


replace_once(
    "    timed_start = None\n",
    """    timed_start = None
    replay_events = []
    head_calls = {}
    if benchmark and a.fused_replay_vocab_gradient:
        import qwen_replay_vocab as head

        def count(kind, fn):
            def run(*args):
                key = step, micro, kind
                head_calls[key] = head_calls.get(key, 0) + 1
                return fn(*args)
            return run

        head._accumulate_weight_gradient = count("single", head._accumulate_weight_gradient)
        head._accumulate_weight_pair = count("pair", head._accumulate_weight_pair)
        if a.paired_replay_vocab_input_gradient:
            head._paired_input_gradient = count("input-pair", head._paired_input_gradient)
""",
)
replace_once(
    "                (loss / replay_count if replay_count > 1 else loss).backward()",
    """                if timed_start is not None:
                    started = torch.cuda.Event(enable_timing=True)
                    finished = torch.cuda.Event(enable_timing=True)
                    started.record()
                (loss / replay_count if replay_count > 1 else loss).backward()
                if timed_start is not None:
                    finished.record()
                    replay_events.append((step, micro, started, finished))""",
)
replace_once(
    '        if rank == 0:\n            sample = torch.cat([p.detach().flatten()[::4093] for p in raw_model.parameters()])',
    """        write_json(a.out / f"benchmark-replay-rank-{rank}.json", [
            dict(step=s, microbatch=m, backward_ms=start.elapsed_time(stop))
            for s, m, start, stop in replay_events
        ])
        write_json(a.out / f"benchmark-head-calls-rank-{rank}.json", [
            dict(step=s, microbatch=m, kind=kind, count=count)
            for (s, m, kind), count in sorted(head_calls.items())
        ])
        if rank == 0:
            sample = torch.cat([p.detach().flatten()[::4093] for p in raw_model.parameters()])""",
)
replace_once(
    '            write_json(a.out / "benchmark.json", summary)',
    """            full_digest = hashlib.sha256()
            parameter_bytes = 0
            for name, parameter in raw_model.named_parameters():
                full_digest.update(json.dumps([name, list(parameter.shape), str(parameter.dtype)]).encode())
                flattened = parameter.detach().view(torch.uint8).reshape(-1)
                parameter_bytes += flattened.numel()
                for piece in flattened.split(16 * 1024 * 1024):
                    full_digest.update(piece.cpu().numpy())
            summary.update(full_weights_sha256=full_digest.hexdigest(), parameter_bytes=parameter_bytes)
            write_json(a.out / "benchmark.json", summary)""",
)
compile(source, str(path), "exec")
path.write_text(source)

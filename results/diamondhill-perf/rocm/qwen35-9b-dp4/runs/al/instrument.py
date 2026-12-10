"""Add bench-only middle-width accounting and full-parameter hashes to a run copy."""

from pathlib import Path


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Expected one instrumentation point in {path}: {old!r}")
    path.write_text(text.replace(old, new, 1))


model = Path("qwen_native_skip.py")
trainer = Path("qwen_native_skip_sft.py")
replace_once(
    model,
    "            h_mid_out = run_layer_range(\n",
    """            if self.training and hasattr(self, "_bench_middle_counts"):
                key = (seq_len, h_mid_in.size(1), use_ckpt)
                counts = self._bench_middle_counts
                counts[key] = counts.get(key, 0) + 1
            h_mid_out = run_layer_range(
""",
)
replace_once(trainer, "    dtype = torch.bfloat16 if a.bf16_zero else torch.float32\n",
             "    raw_model._bench_middle_counts = {}\n"
             "    dtype = torch.bfloat16 if a.bf16_zero else torch.float32\n")
replace_once(trainer, "            timed_start = time.monotonic()\n",
             "            raw_model._bench_middle_counts.clear()\n"
             "            timed_start = time.monotonic()\n")
replace_once(
    trainer,
    '        if rank == 0:\n            sample = torch.cat([p.detach().flatten()[::4093] for p in raw_model.parameters()])\n',
    '''        write_json(a.out / f"benchmark-middle-rank-{rank}.json", [
            dict(sequence=seq, gathered=width, recomputed=checkpointed, calls=count)
            for (seq, width, checkpointed), count in sorted(raw_model._bench_middle_counts.items())
        ])
        if rank == 0:
            full_digest = hashlib.sha256()
            parameter_bytes = 0
            for name, parameter in raw_model.named_parameters():
                full_digest.update(json.dumps([name, list(parameter.shape), str(parameter.dtype)]).encode())
                raw = parameter.detach().contiguous().view(torch.uint8).reshape(-1)
                parameter_bytes += raw.numel()
                for piece in raw.split(32 << 20):
                    full_digest.update(piece.cpu().numpy())
            sample = torch.cat([p.detach().flatten()[::4093] for p in raw_model.parameters()])
''',
)
replace_once(
    trainer,
    "                           sampled_weights_sha256=digest)\n",
    """                           sampled_weights_sha256=digest,
                           full_weights_sha256=full_digest.hexdigest(), parameter_bytes=parameter_bytes)
""",
)

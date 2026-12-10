"""Run grouped long-sequence checkpoints in an isolated benchmark copy."""

from pathlib import Path


def replace_once(path, old, new):
    source = path.read_text()
    if source.count(old) != 1:
        raise ValueError(f"Expected one match in {path}: {old!r}")
    result = source.replace(old, new, 1)
    compile(result, str(path), "exec")
    path.write_text(result)


model = Path("qwen_native_skip.py")
trainer = Path("qwen_native_skip_sft.py")
replace_once(
    model,
    "def run_layer_range(layers, h, pos_emb, position_ids, *, cache=None, grad_ckpt=False):\n",
    """CHECKPOINT_GROUP_SIZE = int(os.environ.get("CHECKPOINT_GROUP_SIZE", "1"))
if CHECKPOINT_GROUP_SIZE < 1:
    raise ValueError("CHECKPOINT_GROUP_SIZE must be positive")


def run_layer_range(layers, h, pos_emb, position_ids, *, cache=None, grad_ckpt=False):
    if CHECKPOINT_GROUP_SIZE > 1 and grad_ckpt and h.requires_grad and h.size(1) >= 4096 and cache is None:
        from grouped_checkpoint import run_checkpoint_groups

        return run_checkpoint_groups(layers, h, pos_emb, position_ids, CHECKPOINT_GROUP_SIZE)
""",
)
replace_once(
    trainer,
    '        "gemm_table_sha256": gemm_table_sha256,\n',
    """        "gemm_table_sha256": gemm_table_sha256,
        "checkpoint_group_size": int(os.environ.get("CHECKPOINT_GROUP_SIZE", "1")),
""",
)

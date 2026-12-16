"""Load the separately signed I/O module for this training run."""

import hashlib
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path


class RecoveryIOFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "qwen_sft_resume":
            return None
        module = Path(__file__).with_name("qwen_sft_resume.py")
        with module.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != os.environ["SKIPLLM_CHECKPOINT_IO_SHA256"]:
            raise ImportError(f"Checkpoint I/O retry module SHA256 mismatch: {module}")
        return importlib.util.spec_from_file_location(fullname, module)


if "SKIPLLM_CHECKPOINT_IO_SHA256" in os.environ:
    # The model, optimizer and RNG states keep the original sealed signature.
    # Only recovery file I/O changes, allowing existing checkpoints to reopen.
    sys.meta_path.insert(0, RecoveryIOFinder())

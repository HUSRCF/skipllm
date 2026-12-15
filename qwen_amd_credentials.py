"""Read the current user's saved AMD Radeon rollout credential without consuming it."""
import os
import re
import stat
from pathlib import Path

DEFAULT_CREDENTIAL = Path.home() / ".config" / "skipllm" / "amd-radeon.key"


def read_amd_credential(path=DEFAULT_CREDENTIAL):
    """Read an owner-only regular file. Never log, overwrite or remove the credential."""
    path = Path(path)
    if path == DEFAULT_CREDENTIAL:
        parent = path.parent.lstat()
        if not (stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.getuid()
                and stat.S_IMODE(parent.st_mode) == 0o700):
            raise PermissionError("The AMD settings directory must be private to its owner (0700)")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1):
            raise PermissionError("Expected a private AMD credential file owned by the caller (0600)")
        raw = stream.read(550)
    token = raw.strip()
    if len(raw) == 550 or not re.fullmatch(rb"rc-[a-zA-Z0-9_-]{8,500}", token):
        raise ValueError("Invalid AMD credential format")
    return token.decode("ascii")

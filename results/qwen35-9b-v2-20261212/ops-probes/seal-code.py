"""Compile a probe snapshot and refresh its file manifest."""

import hashlib
from pathlib import Path
import sys


root = Path(sys.argv[1])
manifest = root / "SHA256SUMS"
paths = [root / line.split()[-1] for line in manifest.read_text().splitlines()]
lines = []
for path in paths:
    source = path.read_bytes()
    compile(source, str(path), "exec")
    lines.append(f"{hashlib.sha256(source).hexdigest()}  {path.name}\n")
manifest.write_text("".join(lines))

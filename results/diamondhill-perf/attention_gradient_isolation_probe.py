"""Isolate the training effect of replacing dQ or dK/dV with Wave64 gradients."""

import sys
from unittest.mock import patch

import native_reader_aotriton as aot
from native_reader_wave64_attention import packed_backward
from streamed_vocab_probe import main as train


def main():
    if sys.argv[1:2] not in (["--wave64-dq"], ["--wave64-dkv"]):
        raise SystemExit("Choose --wave64-dq or --wave64-dkv")
    replace_query = sys.argv.pop(1) == "--wave64-dq"
    if "--gfx90a-attention" in sys.argv:
        raise SystemExit("The isolation probe wraps the default AOTriton backward")
    original_backward = aot.split_backward

    def isolated(library, q, k, v, out, upstream, lse, scale):
        original = original_backward(library, q, k, v, out, upstream, lse, scale)
        if not (q.size(0) in (32, 48) and q.shape[1:] == (12, 1024, 64)
                and k.shape[1:] == (3, 1024, 64) and scale == .125):
            return original
        wave = packed_backward(q, k, v, out, upstream, lse)
        return (wave[0], *original[1:]) if replace_query else (original[0], *wave[1:])

    with patch.object(aot, "split_backward", isolated):
        train()


if __name__ == "__main__":
    main()

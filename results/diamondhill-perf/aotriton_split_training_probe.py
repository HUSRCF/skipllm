"""Measure the split attention backward through full compiled training steps."""

import argparse
import sys
from pathlib import Path

from native_reader_aotriton import split_attention_scope
from native_reader_training_bench import main as benchmark


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--fineweb", action="store_true")
    flags, args = parser.parse_known_args()
    if flags.fineweb and "--benchmark" not in args:
        parser.error("The FineWeb split-backward probe requires benchmark mode")
    sys.argv = [sys.argv[0], *args]
    with split_attention_scope(flags.library):
        if flags.fineweb:
            from native_reader_web_train import main as train

            train()
        else:
            benchmark()


if __name__ == "__main__":
    main()

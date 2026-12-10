"""Count full SFT input lengths with the Qwen chat template and assistant suffix."""

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
from pathlib import Path

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    bins = Counter()
    questions = set()
    longer = set()
    max_response = 0
    with args.traces.open() as lines:
        while batch := [json.loads(line) for line in islice(lines, 256)]:
            prompts = tokenizer.apply_chat_template(
                [row["messages"] for row in batch], tokenize=True,
                add_generation_prompt=True, enable_thinking=False, return_dict=False,
            )
            responses = tokenizer(
                [row["completion"] for row in batch], add_special_tokens=False,
            )["input_ids"]
            for row, prompt, response in zip(batch, prompts, responses, strict=True):
                # The final assistant EOS adds one token before the training input is shifted.
                input_length = len(prompt) + len(response)
                max_response = max(max_response, len(response) + 1)
                bins[input_length] += 1
                questions.add(row["id"])
                if input_length > 1024:
                    longer.add(row["id"])
    with args.traces.open("rb") as handle:
        source_sha = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "input_file": str(args.traces),
        "source_sha256": source_sha,
        "questions": len(questions),
        "traces": bins.total(),
        "max_input_tokens": max(bins),
        "max_response_tokens_including_eos": max_response,
        "traces_over_1024": sum(count for upper, count in bins.items() if upper > 1024),
        "traces_over_2048": sum(count for upper, count in bins.items() if upper > 2048),
        "questions_with_trace_over_1024": len(longer),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Shared plain-text evaluation prompts, answer spans and scoring for both model families."""

import re
import statistics

import torch


TASKS = ("lambada", "arc-easy", "piqa", "hellaswag")


def benchmark_rows(task, path):
    import pyarrow.parquet as pq

    def clean(value):
        value = value.strip().replace(" [title]", ". ")
        return re.sub(r"\s+", " ", re.sub(r"\[.*?\]", "", value))

    for row in pq.read_table(path).to_pylist():
        if task == "lambada":
            prefix, answer = row["text"].strip().rsplit(maxsplit=1)
            yield prefix, [answer], 0
        elif task == "hellaswag":
            context = row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize()
            yield clean(context), [clean(value) for value in row["endings"]], int(row["label"])
        elif task == "arc-easy":
            choices = row["choices"]
            yield "Question: " + row["question"] + "\nAnswer:", choices["text"], choices["label"].index(row["answerKey"])
        elif task == "piqa":
            yield "Question: " + row["goal"] + "\nAnswer:", [row["sol1"], row["sol2"]], int(row["label"])
        else:
            raise ValueError(f"Unrecognized evaluation task {task}")


def encode_requests(task, dataset, encode, eos, context, *, limit=0):
    records, truth, characters, bytes_utf8 = [], [], [], []
    for prefix, answers, index in benchmark_rows(task, dataset):
        prompt = encode(prefix.rstrip()) or [eos]
        truth.append(index)
        characters.append([max(1, len(answer)) for answer in answers])
        bytes_utf8.append([max(1, len(answer.encode("utf-8"))) for answer in answers])
        for answer in answers:
            target = encode(" " + answer.lstrip())
            trimmed = prompt[-max(1, context + 1 - len(target)):]
            records.append((trimmed + target, len(trimmed) - 1))
        if limit and len(truth) == limit:
            break
    return records, truth, characters, bytes_utf8


def answer_batch(records):
    width = max(len(ids) - 1 for ids, _ in records)
    tokens = torch.zeros(len(records), width, dtype=torch.long)
    targets = torch.zeros_like(tokens)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for row, (ids, prefix) in enumerate(records):
        end = len(ids) - 1
        tokens[row, :end] = torch.tensor(ids[:-1])
        targets[row, :end] = torch.tensor(ids[1:])
        mask[row, prefix:end] = True
    return tokens.cuda(), targets.cuda(), mask.cuda()


def choice_cases(task, truth, characters, bytes_utf8, predictions):
    cases, offset = [], 0
    for correct, chars, size in zip(truth, characters, bytes_utf8, strict=True):
        options = predictions[offset:offset + len(chars)]
        answer = options[correct]
        if task == "lambada":
            raw = normalized = byte_normalized = answer["exact"]
        else:
            indices = range(len(chars))
            raw = min(indices, key=lambda i: options[i]["nll"]) == correct
            normalized = min(indices, key=lambda i: options[i]["nll"] / chars[i]) == correct
            byte_normalized = min(indices, key=lambda i: options[i]["nll"] / size[i]) == correct
        cases.append({**answer, "correct": raw, "correct_normalized": normalized,
                      "correct_byte_normalized": byte_normalized})
        offset += len(chars)
    if offset != len(predictions):
        raise ValueError("Scored continuations do not match the answer choices")
    return cases


def choice_summary(cases):
    return {name: {"exact": sum(row["correct"] for row in rows),
                   "exact_normalized": sum(row["correct_normalized"] for row in rows),
                   "exact_byte_normalized": sum(row["correct_byte_normalized"] for row in rows),
                   "mean_answer_nll": statistics.mean(row["nll"] for row in rows)}
            for name, rows in cases.items()}

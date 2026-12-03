"""Generate and check a small, synthetic Qwen3.5 CoT distillation batch."""

import argparse
import json
from pathlib import Path

import numpy as np


BATCH = 8
CONTEXT = 512
VOCAB = 248_320
TOPK = 64
PAD = 248_044
EOS = 248_046


def make_batch(path):
    if path.exists():
        raise FileExistsError(path)
    rng = np.random.default_rng(379)
    prompt_lengths = np.array([78, 114, 169, 93, 147, 105, 211, 140], dtype=np.int32)
    response_lengths = np.array([81, 94, 109, 121, 134, 156, 181, 219], dtype=np.int32)
    valid_lengths = prompt_lengths + response_lengths
    tokens = rng.integers(256, 240_000, size=(BATCH, CONTEXT + 1), dtype=np.int32)
    tokens[np.arange(CONTEXT + 1) >= valid_lengths[:, None]] = PAD
    tokens[np.arange(BATCH), valid_lengths - 1] = EOS
    positions = np.arange(1, CONTEXT + 1)
    loss_mask = (positions >= prompt_lengths[:, None]) & (positions < valid_lengths[:, None])
    target_indices = np.flatnonzero(loss_mask).astype(np.int32)
    gold = tokens[:, 1:][loss_mask]

    teacher_ids = np.array([rng.choice(VOCAB - 1, TOPK, replace=False) for _ in gold], dtype=np.int32)
    teacher_ids += teacher_ids >= gold[:, None]
    selected = np.flatnonzero(rng.random(gold.size) < .80)
    teacher_ids[selected, rng.integers(0, 8, size=selected.size)] = gold[selected]
    tail = rng.uniform(.02, .50, size=(gold.size, 1)).astype(np.float32)
    tail[0], tail[1] = 1e-5, .90
    masses = rng.dirichlet(np.linspace(4, .15, TOPK), size=gold.size).astype(np.float32)
    masses.sort(axis=-1)
    teacher_logp = np.log(np.concatenate((masses[:, ::-1] * (1 - tail), tail), axis=-1))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, tokens=tokens, prompt_lengths=prompt_lengths, valid_lengths=valid_lengths,
             loss_mask=loss_mask, target_indices=target_indices, teacher_ids=teacher_ids,
             teacher_logp=teacher_logp)


def check_batch(path):
    with np.load(path, allow_pickle=False) as archive:
        batch = {name: archive[name] for name in archive.files}
    ids, logp = batch["teacher_ids"], batch["teacher_logp"]
    tokens, mask = batch["tokens"], batch["loss_mask"]
    begin, end = batch["prompt_lengths"], batch["valid_lengths"]
    positions = np.arange(1, CONTEXT + 1)
    if tokens.shape != (BATCH, CONTEXT + 1) or tokens.dtype != np.int32:
        raise ValueError("Unexpected token layout")
    if not (np.array_equal(mask, (positions >= begin[:, None]) & (positions < end[:, None]))
            and np.array_equal(batch["target_indices"], np.flatnonzero(mask))
            and np.all(tokens[np.arange(BATCH), end - 1] == EOS)
            and np.all(tokens[np.arange(CONTEXT + 1) >= end[:, None]] == PAD)):
        raise ValueError("Target positions or sequence delimiters disagree")
    if ids.shape != (mask.sum(), TOPK) or ids.dtype != np.int32 or ids.min() < 0 or ids.max() >= VOCAB:
        raise ValueError("Invalid teacher token IDs")
    if np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0):
        raise ValueError("Repeated IDs in teacher Top-K")
    if logp.shape != (mask.sum(), TOPK + 1) or logp.dtype != np.float32:
        raise ValueError("Invalid teacher distribution layout")
    if not np.isfinite(logp).all() or not np.allclose(np.exp(logp).sum(-1), 1, rtol=0, atol=2e-6):
        raise ValueError("Teacher Top-K plus the tail must sum to one")
    print(json.dumps({key: {"shape": value.shape, "dtype": str(value.dtype)}
                      for key, value in batch.items()}, indent=2))
    return batch


def smoke(batch, device, width, chunk, offset):
    import torch

    from native_reader_qwen35_pilot import student_terms

    targets = batch["tokens"][:, 1:][batch["loss_mask"]]
    if not 0 <= offset < len(targets) or chunk < 1 or width < 1:
        raise ValueError("Choose a positive chunk and width and an offset within the targets")
    sl = slice(offset, offset + chunk)
    ids = torch.as_tensor(batch["teacher_ids"][sl], device=device, dtype=torch.long)
    logp = torch.as_tensor(batch["teacher_logp"][sl], device=device)
    gold = torch.as_tensor(targets[sl], device=device, dtype=torch.long)
    torch.manual_seed(379)
    args = {"device": device, "dtype": torch.bfloat16}
    weight = (torch.randn((VOCAB, width), **args) * (width ** -.5)).requires_grad_()
    deep = torch.randn((len(gold), width), **args, requires_grad=True)
    short = torch.randn((len(gold), width), **args, requires_grad=True)
    deep_ce, deep_kl, deep_teacher = student_terms(deep, weight, ids, logp, gold, True, True)
    short_ce, short_kl, short_teacher = student_terms(short, weight, ids, logp, gold, True, True)
    loss = (.3 * deep_ce + .7 * deep_kl + .25 * (.3 * short_ce + .7 * short_kl)).mean()
    loss.backward()
    norms = torch.stack([torch.linalg.vector_norm(item.grad, dtype=torch.float32) for item in (deep, short, weight)])
    if not torch.isfinite(loss) or not (torch.isfinite(norms) & (norms > 0)).all():
        raise FloatingPointError("Non-finite loss or invalid gradient")
    print(json.dumps({"device": device, "width": width, "chunk_tokens": len(gold),
                      "loss": float(loss.detach()), "grad_norms": norms.tolist(),
                      "teacher_forward_delta_mean": float((short_teacher - deep_teacher).mean())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--make", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Also run the existing student's BF16 loss")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    if args.make:
        make_batch(args.data)
    batch = check_batch(args.data)
    if args.device:
        smoke(batch, args.device, args.width, args.chunk, args.offset)


if __name__ == "__main__":
    main()

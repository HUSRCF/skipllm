"""Pilot 400-question 4-gate evaluation, probe refit, token-role separability, and 4090 batch=1 timing."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

FLA_RUNTIME = Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0")
if FLA_RUNTIME.is_dir() and str(FLA_RUNTIME) not in sys.path:
    sys.path.insert(0, str(FLA_RUNTIME))

from native_reader_gpu_availability import (
    TIMING_GPU_ENV,
    check_timing_gpu,
    gpu_uuids,
    reserve_idle,
)


def _ensure_isolated_single_gpu():
    if (
        __name__ != "__main__"
        or len(sys.argv) < 2
        or sys.argv[1] not in ("fit-probes", "shard-decode", "timing")
        or os.environ.get("_QWEN_EVAL_ISOLATED") == "1"
        or "-h" in sys.argv
        or "--help" in sys.argv
    ):
        return
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    known, _ = pre.parse_known_args(sys.argv[2:])
    uuids = gpu_uuids(known.devices)
    chosen_idx, chosen_uuid, lease = None, None, None
    deadline = time.monotonic() + 300.0
    while True:
        for idx, uuid in zip(known.devices, uuids, strict=True):
            res = reserve_idle((uuid,))
            if res is not None:
                chosen_idx = str(idx)
                chosen_uuid, lease = res
                break
        if lease is not None or time.monotonic() >= deadline:
            break
        time.sleep(5.0)
    if lease is None:
        raise RuntimeError(f"No idle RTX 4090 became available among {known.devices} within 300s")
    try:
        prev_pp = os.environ.get("PYTHONPATH", "")
        pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=chosen_idx,
            OMP_NUM_THREADS="1",
            PYTHONPATH=pp,
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            _QWEN_EVAL_ISOLATED="1",
            _QWEN_EVAL_CHOSEN_IDX=chosen_idx,
            _QWEN_EVAL_CHOSEN_UUID=chosen_uuid,
        )
        if sys.argv[1] == "timing":
            env[TIMING_GPU_ENV] = chosen_uuid
        print(f"[{sys.argv[1]}] Isolated on GPU index={chosen_idx} uuid={chosen_uuid}", flush=True)
        subprocess.run([sys.executable, "-u", *sys.argv], env=env, check=True)
    finally:
        lease.close()
    sys.exit(0)


_ensure_isolated_single_gpu()

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from native_reader_qwen35_pilot import (
    Student,
    average_ranks,
    configure_delta_kernel,
    grouped_log_probs,
    teacher_terms,
    write_json,
)
from qwen_math_cot_rollout import STOP_TOKEN_IDS, reserve_cards
from qwen_math_cot_sft import IM_END_ID, NativeStudent, collate_math_examples
from qwen_math_cot_v2 import install_latex_parser, read_jsonl, sanitize_inline_breaks, verify_completions
from teacher_rollouts import digest, numeric_stats, write_jsonl


STOP_SET = set(STOP_TOKEN_IDS)
OP_PUNCT_RE = re.compile(r"\A[=+\-*/^()\[\]{}.,:;<>|!~]+\Z")
PROSE_WORD_RE = re.compile(r"\A[A-Za-z']+\Z")


def load_arm_model(base_model_path, arm, ckpt_path, device):
    source = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).eval()
    text_backbone = source.model.language_model.requires_grad_(False)
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk kernel, got {kernel}")

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
    if arm in ("dynamic", "static18"):
        model = Student(text_backbone, arm, route_writer_grad=False)
    elif arm == "native24":
        model = NativeStudent(text_backbone)
    else:
        raise ValueError(f"Unknown arm {arm}")
    model.load_state_dict(state["model"])
    del state, source
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32), kernel


@torch.inference_mode()
def collect_router_dataset(dynamic_model, examples, context, chunk, device, batch_size=4):
    dynamic_model.eval()
    weight = dynamic_model.reader.embed.weight
    feats_list, joint_list, kl_list, ce_deep_list, ce_short_list = [], [], [], [], []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        inputs, labels = collate_math_examples(batch, context, device)
        valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
        gold_valid = labels.reshape(-1).index_select(0, valid_idx)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            state = dynamic_model.reader.write(inputs)
            writer = state[0].reshape(-1, state[0].shape[-1]).index_select(0, valid_idx)
            deep = dynamic_model.reader.read(*state).reshape(-1, state[0].shape[-1]).index_select(0, valid_idx)
            short = (
                dynamic_model.reader.read(*state, short=True)
                .reshape(-1, state[0].shape[-1])
                .index_select(0, valid_idx)
            )
            j_scores = dynamic_model.route(writer).squeeze(-1).float()

            kl_parts, ced_parts, ces_parts = [], [], []
            for offset in range(0, int(gold_valid.numel()), chunk):
                sl = slice(offset, offset + chunk)
                top_ids, target_logp, ce_d = teacher_terms(deep[sl], weight, gold_valid[sl], topk=64)
                logits_s = F.linear(short[sl], weight).float()
                logp_s, total_s = grouped_log_probs(logits_s, top_ids)
                ce_s = total_s - logits_s.gather(1, gold_valid[sl][:, None]).squeeze(1)
                kl_s = (target_logp.exp() * (target_logp - logp_s)).sum(-1).clamp_min(0.0)
                ced_parts.append(ce_d)
                ces_parts.append(ce_s)
                kl_parts.append(kl_s)

        feats_list.append(writer.to(device="cpu", dtype=torch.bfloat16))
        joint_list.append(j_scores.cpu().numpy())
        kl_list.append(torch.cat(kl_parts).cpu().numpy())
        ce_deep_list.append(torch.cat(ced_parts).cpu().numpy())
        ce_short_list.append(torch.cat(ces_parts).cpu().numpy())

    return (
        torch.cat(feats_list, dim=0),
        np.concatenate(joint_list),
        np.concatenate(kl_list),
        np.concatenate(ce_deep_list),
        np.concatenate(ce_short_list),
    )


def fit_router_probe(features, gain, deep_rate, epochs, device, *, boundary, initial_state=None, seed=3417):
    torch.manual_seed(seed)
    width = features.shape[1]
    probe = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)).to(device)
    if initial_state is not None:
        probe.load_state_dict(initial_state)
    lr = 5e-5 if initial_state is not None else 3e-4
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    x_gpu = features.to(device)
    target = torch.as_tensor(gain, device=device, dtype=torch.float32)
    tau = float(np.quantile(gain, 1.0 - deep_rate))
    if boundary:
        weights = (target - tau).abs()
        weights = weights / weights.mean().clamp_min(1e-6)
        labels = (target > tau).float()
    for _ in range(epochs):
        perm = torch.randperm(len(x_gpu), device=device)
        for idx in perm.split(2048):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = probe(x_gpu[idx]).squeeze(-1).float()
                if boundary:
                    bce = F.binary_cross_entropy_with_logits(pred, labels[idx], reduction="none")
                    loss = (bce * weights[idx]).mean()
                else:
                    loss = F.smooth_l1_loss(pred, target[idx])
            loss.backward()
            opt.step()
    del x_gpu
    return probe.eval()


@torch.inference_mode()
def score_probe(probe, features_cpu, device):
    chunks = []
    for part in features_cpu.split(4096):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            chunks.append(probe(part.to(device)).squeeze(-1).float().cpu().numpy())
    return np.concatenate(chunks)


def eval_probe_on_subval(scores, kl_gain, ce_deep, ce_short, deep_rate):
    rs = average_ranks(scores)
    rkl = average_ranks(kl_gain)
    rce = average_ranks(ce_short - ce_deep)
    sp_kl = float(np.corrcoef(rs, rkl)[0, 1]) if rs.std() > 0 and rkl.std() > 0 else 0.0
    sp_ce = float(np.corrcoef(rs, rce)[0, 1]) if rs.std() > 0 and rce.std() > 0 else 0.0
    k = max(1, int(round(deep_rate * len(scores))))
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-scores, kind="stable")[:k]] = True
    routed_ce = float(np.where(mask, ce_deep, ce_short).mean())
    routed_kl = float(np.where(mask, 0.0, kl_gain).mean())
    tau_subval = float(np.quantile(scores, 1.0 - deep_rate))
    pos = kl_gain > np.quantile(kl_gain, 1.0 - deep_rate)
    n_pos = int(pos.sum())
    auc = float((rs[pos].mean() - 0.5 * n_pos) / max(len(scores) - n_pos, 1)) if 0 < n_pos < len(scores) else 0.5
    return {
        "spearman_kl": round(sp_kl, 5),
        "spearman_ce": round(sp_ce, 5),
        "auc_kl_top30": round(auc, 5),
        "routed_ce_at_30pct": round(routed_ce, 6),
        "residual_kl_at_30pct": round(routed_kl, 6),
        "subval_threshold_30pct": tau_subval,
    }


def run_fit_probes(a):
    if True:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        dyn, _ = load_arm_model(a.model, "dynamic", a.dynamic_ckpt, device)

        train_groups = torch.load(a.sft_data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
        subval_examples = torch.load(a.sft_data / "math-subval-300.pt", map_location="cpu", weights_only=False)
        rng = np.random.default_rng(5028)
        chosen_idx = rng.choice(len(train_groups), size=min(a.fit_questions, len(train_groups)), replace=False)
        fit_examples = [train_groups[int(i)][0] for i in chosen_idx]

        fit_x, fit_joint, fit_kl, fit_ced, fit_ces = collect_router_dataset(
            dyn, fit_examples, a.context, 1024, device
        )
        val_x, val_joint, val_kl, val_ced, val_ces = collect_router_dataset(
            dyn, subval_examples, a.context, 1024, device
        )

        a.out.mkdir(parents=True, exist_ok=True)
        probes_dir = a.out / "probes"
        probes_dir.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.cpu() for k, v in dyn.route.state_dict().items()}, probes_dir / "joint.pt")

        candidates = {
            "joint": val_joint,
        }
        probe_defs = [
            ("refit_warm_bce", True, dyn.route.state_dict(), fit_kl),
            ("refit_cold_bce", True, None, fit_kl),
            ("refit_warm_l1", False, dyn.route.state_dict(), fit_kl),
            ("refit_cold_ce_bce", True, None, np.maximum(fit_ces - fit_ced, 0.0)),
        ]
        for name, boundary, init_sd, target_gain in probe_defs:
            pr = fit_router_probe(
                fit_x,
                target_gain,
                a.target_deep_rate,
                a.epochs,
                device,
                boundary=boundary,
                initial_state=init_sd,
            )
            candidates[name] = score_probe(pr, val_x, device)
            torch.save({k: v.cpu() for k, v in pr.state_dict().items()}, probes_dir / f"{name}.pt")

        eval_table = {
            name: eval_probe_on_subval(sc, val_kl, val_ced, val_ces, a.target_deep_rate)
            for name, sc in candidates.items()
        }
        best_refit = min(
            (k for k in eval_table if k != "joint"),
            key=lambda k: (eval_table[k]["routed_ce_at_30pct"], -eval_table[k]["spearman_kl"]),
        )
        best_overall = min(
            eval_table,
            key=lambda k: (eval_table[k]["routed_ce_at_30pct"], -eval_table[k]["spearman_kl"]),
        )
        summary = {
            "fit_questions": len(fit_examples),
            "fit_tokens": int(len(fit_kl)),
            "subval_questions": len(subval_examples),
            "subval_tokens": int(len(val_kl)),
            "target_deep_rate": a.target_deep_rate,
            "subval_full_deep_ce": round(float(val_ced.mean()), 6),
            "subval_full_short_ce": round(float(val_ces.mean()), 6),
            "subval_mean_kl_gain": round(float(val_kl.mean()), 6),
            "probes": eval_table,
            "best_refit_head": best_refit,
            "best_overall_head": best_overall,
        }
        write_json(a.out / "probe-selection.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


def load_probe_head(width, path, device):
    head = nn.Sequential(nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1))
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return head.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


@torch.inference_mode()
def greedy_decode_one(model, mode, prompt_ids, max_new_tokens, device, *, threshold=None, extra_heads=None):
    prompt = torch.tensor([prompt_ids], dtype=torch.int64, device=device)
    if isinstance(model, NativeStudent):
        emitted = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            out = model.text(input_ids=prompt, past_key_values=None, use_cache=True)
            cache = out.past_key_values
            logits = F.linear(out.last_hidden_state[:, -1:], model.embed_weight)
            token = logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize(device)
            t_ttft = time.perf_counter()
            tid = int(token.item())
            emitted.append(tid)
            if tid not in STOP_SET:
                for _ in range(1, max_new_tokens):
                    out = model.text(input_ids=token, past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    logits = F.linear(out.last_hidden_state[:, -1:], model.embed_weight)
                    token = logits[:, -1].argmax(-1, keepdim=True)
                    tid = int(token.item())
                    emitted.append(tid)
                    if tid in STOP_SET:
                        break
            torch.cuda.synchronize(device)
            t_end = time.perf_counter()
        return {
            "token_ids": emitted,
            "routes": [1] * len(emitted),
            "head_scores": {},
            "prefill_ms": (t_ttft - t0) * 1000.0,
            "decode_ms": (t_end - t_ttft) * 1000.0,
            "total_ms": (t_end - t0) * 1000.0,
        }

    # Student (`dynamic` or `static18`)
    cache = model.reader.make_cache()
    token = prompt[:, -1:]
    offset = len(prompt_ids) - 1
    emitted, routes = [], []
    head_scores = {k: [] for k in (extra_heads or {})}
    use_fast_decode = not extra_heads and mode in ("static18", "dynamic-full", "dynamic-online")

    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        if offset > 0:
            model.reader.write(prompt[:, :-1], cache=cache)
        t_ttft = None
        for step_idx in range(max_new_tokens):
            if use_fast_decode:
                th = threshold if mode == "dynamic-online" else None
                logits, short = model.decode(token, cache, offset + step_idx, th)
            else:
                state = model.reader.write(token, cache=cache, start=offset + step_idx)
                last_w = state[0][:, -1]
                for hname, hmod in (extra_heads or {}).items():
                    head_scores[hname].append(float(hmod(last_w).item()))
                if mode in ("static18", "dynamic-full"):
                    short = False
                elif mode == "dynamic-short":
                    short = True
                elif mode == "dynamic-online":
                    sc = float(model.route(last_w).item())
                    short = sc <= threshold
                else:
                    raise ValueError(f"Unsupported mode {mode}")
                logits = model.reader.logits(model.reader.read(*state, short=short)[:, -1:])
            token = logits[:, -1].argmax(-1, keepdim=True)
            if step_idx == 0:
                torch.cuda.synchronize(device)
                t_ttft = time.perf_counter()
            tid = int(token.item())
            emitted.append(tid)
            routes.append(0 if mode == "static18" else int(not short))
            if tid in STOP_SET:
                break
        torch.cuda.synchronize(device)
        t_end = time.perf_counter()

    if t_ttft is None:
        t_ttft = t_end
    return {
        "token_ids": emitted,
        "routes": routes,
        "head_scores": head_scores,
        "prefill_ms": (t_ttft - t0) * 1000.0,
        "decode_ms": (t_end - t_ttft) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
    }


_CLAUSE_SPLIT_RE = re.compile(
    r";|,\s+(?=[A-Za-z]{2,}\b)|\s+\b(?:and|or|so|then|where|which|while|since|because|thus|hence|therefore|giving|gives)\b|\\implies|=>",
    re.I,
)


def _line_rhs_intervals(line: str, l_start: int) -> list[tuple[int, int]]:
    """Return character intervals [rhs_start, rhs_end) strictly covering RHS expressions per equation clause."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _CLAUSE_SPLIT_RE.finditer(line):
        seg = line[pos : m.start()]
        if "=" in seg:
            eq_idx = seg.find("=")
            spans.append((l_start + pos + eq_idx + 1, l_start + m.start()))
        pos = m.end()
    tail = line[pos:]
    if "=" in tail:
        eq_idx = tail.find("=")
        spans.append((l_start + pos + eq_idx + 1, l_start + len(line)))
    return spans


def _is_single_letter_english_article(full_text: str, c_start: int, c_end: int, stripped: str) -> bool:
    if stripped not in ("a", "I"):
        return False
    prev_ch = full_text[c_start - 1] if c_start > 0 else " "
    next_rest = full_text[c_end : c_end + 12]
    return prev_ch.isspace() and bool(re.match(r"\s+[a-z]{2,}", next_rest))


def classify_generated_tokens(tok, token_ids, *, pieces=None):
    """Classify each generated token into math evaluation/formula vs structural/template categories."""
    if pieces is None:
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in token_ids]
    roles = []
    # Reconstruct character positions excluding final stop token
    body_end = len(token_ids) - (1 if token_ids and token_ids[-1] in STOP_SET else 0)
    full_text = "".join(pieces[:body_end])

    # Precompute per-line metadata
    line_spans = []
    pos = 0
    for line in full_text.split("\n"):
        l_start = pos
        l_end = pos + len(line)
        is_final = line.lstrip().startswith("####")
        marker_end = -1
        if is_final:
            m = re.search(r"####\s*", line)
            marker_end = l_start + m.end() if m else l_start + 4
        rhs_ivs = [] if is_final else _line_rhs_intervals(line, l_start)
        line_spans.append((l_start, l_end, is_final, marker_end, rhs_ivs))
        pos = l_end + 1  # +1 for '\n'

    cursor = 0
    for idx, (tid, piece) in enumerate(zip(token_ids, pieces, strict=True)):
        if idx >= body_end or tid in STOP_SET:
            roles.append("stop_or_marker")
            continue
        c_start = cursor
        c_end = cursor + len(piece)
        cursor = c_end

        if piece.strip() == "":
            roles.append("newline_or_ws")
            continue

        # Locate line containing midpoint of token
        mid = (c_start + c_end - 1) // 2
        in_final = False
        marker_end = -1
        rhs_ivs = ()
        for ls, le, is_f, m_end, r_ivs in line_spans:
            if ls <= mid <= le:
                in_final = is_f
                marker_end = m_end
                rhs_ivs = r_ivs
                break

        stripped = piece.strip()
        if in_final:
            if c_start < marker_end and "#" in stripped:
                roles.append("stop_or_marker")
            elif OP_PUNCT_RE.fullmatch(stripped):
                roles.append("operator_or_punct")
            else:
                roles.append("final_answer_value")
            continue

        if "#" in stripped and stripped.startswith("#"):
            roles.append("stop_or_marker")
            continue
        if OP_PUNCT_RE.fullmatch(stripped):
            roles.append("operator_or_punct")
            continue

        is_prose = (PROSE_WORD_RE.fullmatch(stripped) is not None and len(stripped) >= 2) or _is_single_letter_english_article(
            full_text, c_start, c_end, stripped
        )
        if is_prose:
            roles.append("prose_word")
        elif any(rs <= mid < re_end for rs, re_end in rhs_ivs):
            roles.append("rhs_result_value")
        else:
            roles.append("lhs_number_or_formula")
    return roles


def summarize_routing_roles(tok, raw_rows):
    counts = Counter()
    deep_counts = Counter()
    for r in raw_rows:
        tids = r["token_ids"]
        routes = r["routes"]
        roles = classify_generated_tokens(tok, tids)
        for role, rt in zip(roles, routes, strict=True):
            counts[role] += 1
            deep_counts[role] += int(rt)

    by_role = {
        role: {
            "tokens": counts[role],
            "deep_tokens": deep_counts[role],
            "deep_rate": round(deep_counts[role] / counts[role], 4) if counts[role] else 0.0,
        }
        for role in sorted(counts)
    }

    eval_roles = ("rhs_result_value", "final_answer_value", "lhs_number_or_formula")
    rhs_and_final = ("rhs_result_value", "final_answer_value")
    struct_roles = ("operator_or_punct", "newline_or_ws", "stop_or_marker")

    def group_stat(keys):
        t = sum(counts[k] for k in keys)
        d = sum(deep_counts[k] for k in keys)
        return {"tokens": t, "deep_tokens": d, "deep_rate": round(d / t, 4) if t else 0.0}

    total_t = sum(counts.values())
    total_d = sum(deep_counts.values())
    g_rhs = group_stat(rhs_and_final)
    g_eval = group_stat(eval_roles)
    g_struct = group_stat(struct_roles)

    return {
        "total_tokens": total_t,
        "total_deep_tokens": total_d,
        "overall_deep_rate": round(total_d / max(total_t, 1), 4),
        "overall_skip_rate": round(1.0 - total_d / max(total_t, 1), 4),
        "mean_layers": round(15.0 + 9.0 * (total_d / max(total_t, 1)), 3),
        "rollups": {
            "rhs_and_final_value": g_rhs,
            "all_math_eval_and_formula": g_eval,
            "structural_and_template": g_struct,
            "prose_words": group_stat(("prose_word",)),
            "deep_rate_ratio_rhs_vs_structural": (
                round(g_rhs["deep_rate"] / max(g_struct["deep_rate"], 1e-6), 2) if g_struct["tokens"] else None
            ),
        },
        "by_category": by_role,
    }


def run_shard_decode(a):
    plan = json.loads((a.data / "plan.json").read_text())
    prompt_file = a.data / "pilot-prompts.jsonl"
    if digest(prompt_file) != plan["sha256"][prompt_file.name]:
        raise ValueError("pilot-prompts.jsonl SHA256 mismatch")
    all_prompts = read_jsonl(prompt_file)
    shard_prompts = all_prompts[a.shard_index :: a.num_shards]

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    pids = [
        tok.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        for r in shard_prompts
    ]

    if True:
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)

        arm_for_load = "dynamic" if a.mode.startswith("dynamic") else a.mode
        model, _ = load_arm_model(a.model, arm_for_load, a.ckpt, device)

        extra_heads = {}
        if a.probe_file is not None and arm_for_load == "dynamic":
            width = model.route[0].in_features
            model.route = load_probe_head(width, a.probe_file, device)
        if a.record_probes_dir is not None and arm_for_load == "dynamic":
            width = model.route[0].in_features
            for pt_file in sorted(a.record_probes_dir.glob("*.pt")):
                extra_heads[pt_file.stem] = load_probe_head(width, pt_file, device)

        rows = []
        for row, prompt_ids in zip(shard_prompts, pids, strict=True):
            res = greedy_decode_one(
                model,
                a.mode,
                prompt_ids,
                a.max_tokens,
                device,
                threshold=a.threshold,
                extra_heads=extra_heads if extra_heads else None,
            )
            tids = res["token_ids"]
            stopped = bool(tids and tids[-1] in STOP_SET)
            body_ids = tids[:-1] if stopped else tids
            text = sanitize_inline_breaks(tok.decode(body_ids, skip_special_tokens=False))
            rec = {
                "id": row["id"],
                "sample": 0,
                "text": text,
                "finish_reason": "stop" if stopped else "length",
                "completion_tokens": len(tids),
                "token_ids": tids,
                "routes": res["routes"],
            }
            if res["head_scores"]:
                rec["head_scores"] = res["head_scores"]
            rows.append(rec)

        shard_dir = a.out / f"shard-{a.shard_index}-of-{a.num_shards}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(shard_dir / "raw.jsonl", rows)
        print(f"[{a.mode} shard {a.shard_index}/{a.num_shards}] wrote {len(rows)} completions", flush=True)


def paired_accuracy_comparison(arm_b_correct, arm_a_correct, ids, seed=129, *, full_precision=False):
    """Compare arm B vs arm A (returns B - A, paired 95% bootstrap CI, exact McNemar p)."""
    paired = [(int(arm_a_correct[qid]), int(arm_b_correct[qid])) for qid in ids]
    n_items = len(paired)
    if n_items == 0:
        return {"count": 0}
    arr_a = np.asarray([x[0] for x in paired], dtype=np.float64)
    arr_b = np.asarray([x[1] for x in paired], dtype=np.float64)
    diff = arr_b - arr_a
    draws = np.random.default_rng(seed).integers(n_items, size=(4096, n_items))
    ci = np.quantile(diff[draws].mean(-1), [0.025, 0.975]).tolist()
    b_only = sum(a == 0 and b == 1 for a, b in paired)
    a_only = sum(a == 1 and b == 0 for a, b in paired)
    disc = b_only + a_only
    numerator = min(1 << disc, 2 * sum(math.comb(disc, k) for k in range(min(b_only, a_only) + 1)))
    denominator = 1 << disc
    p_mcnemar = numerator / denominator
    out = {
        "count": n_items,
        "arm_a_acc": round(float(arr_a.mean()), 4),
        "arm_b_acc": round(float(arr_b.mean()), 4),
        "diff_b_minus_a": round(float(diff.mean()), 4),
        "paired_ci95": [round(ci[0], 4), round(ci[1], 4)],
        "b_only_wins": b_only,
        "a_only_wins": a_only,
        "mcnemar_exact_p": p_mcnemar if full_precision else round(p_mcnemar, 6),
    }
    if full_precision:
        out["mcnemar_log10_p"] = math.log10(numerator) - math.log10(denominator)
    return out


def merge_and_score_mode(data_dir, mode_dir, num_shards, tok):
    install_latex_parser()
    prompts = read_jsonl(data_dir / "pilot-prompts.jsonl")
    order = {r["id"]: idx for idx, r in enumerate(prompts)}
    raw_path = mode_dir / "raw.jsonl"
    if raw_path.is_file() and len(existing := read_jsonl(raw_path)) == len(prompts):
        merged = sorted(existing, key=lambda r: order[r["id"]])
    else:
        merged = []
        for s in range(num_shards):
            merged.extend(read_jsonl(mode_dir / f"shard-{s}-of-{num_shards}" / "raw.jsonl"))
        if len(merged) != len(prompts):
            raise ValueError(f"Expected {len(prompts)} pilot rows in {mode_dir}, got {len(merged)}")
        merged.sort(key=lambda r: order[r["id"]])
        write_jsonl(raw_path, merged)

    verify_completions(
        SimpleNamespace(
            data=data_dir,
            partition="pilot",
            raw=raw_path,
            out=mode_dir,
            filter_backtracking=False,
        )
    )
    audit_rows = read_jsonl(mode_dir / "audit.jsonl")
    correct_map = {a["id"]: (a["status"] in ("answer_verified", "duplicate_correct_trace")) for a in audit_rows}
    status_counts = dict(Counter(a["status"] for a in audit_rows))
    tok_lens = [r["completion_tokens"] for r in merged]

    slice_defs = {
        "all": lambda r: True,
        "math": lambda r: r["dataset"] == "math",
        "mathqa": lambda r: r["dataset"] == "mathqa",
        "math/Level 1": lambda r: r["dataset"] == "math" and r.get("level") == "Level 1",
        "math/Level 2": lambda r: r["dataset"] == "math" and r.get("level") == "Level 2",
        "math/Level 3": lambda r: r["dataset"] == "math" and r.get("level") == "Level 3",
        "math/algebra": lambda r: r["dataset"] == "math" and r["category"] == "algebra",
        "math/geometry": lambda r: r["dataset"] == "math" and r["category"] == "geometry",
        "mathqa/geometry": lambda r: r["dataset"] == "mathqa" and r["category"] == "geometry",
        "mathqa/physics": lambda r: r["dataset"] == "mathqa" and r["category"] == "physics",
        "mathqa/general": lambda r: r["dataset"] == "mathqa" and r["category"] == "general",
        "mathqa/gain": lambda r: r["dataset"] == "mathqa" and r["category"] == "gain",
        "all_geometry": lambda r: r["category"] == "geometry",
    }
    slices = {}
    for sname, pred in slice_defs.items():
        ids = [r["id"] for r in prompts if pred(r)]
        if not ids:
            continue
        n_ok = sum(correct_map[qid] for qid in ids)
        slices[sname] = {
            "count": len(ids),
            "correct": n_ok,
            "accuracy": round(n_ok / len(ids), 4),
        }

    routing = summarize_routing_roles(tok, merged)
    summary = {
        "count": len(prompts),
        "accuracy": slices["all"]["accuracy"],
        "correct": slices["all"]["correct"],
        "status_counts": status_counts,
        "truncation_rate": round(status_counts.get("truncated", 0) / len(prompts), 4),
        "completion_tokens": {**numeric_stats(tok_lens), "mean": round(sum(tok_lens) / len(tok_lens), 2)},
        "slices": slices,
        "routing": routing,
    }

    # Extract pilot quantile thresholds if head_scores were recorded
    if merged and merged[0].get("head_scores"):
        head_quantiles = {}
        for hname in merged[0]["head_scores"]:
            all_sc = np.asarray([s for r in merged for s in r["head_scores"][hname]], dtype=np.float64)
            head_quantiles[hname] = {
                f"deep_{int(rate * 100)}": float(np.quantile(all_sc, 1.0 - rate))
                for rate in (0.25, 0.28, 0.30, 0.32, 0.35)
            }
        summary["diagnostic_pilot_score_quantiles"] = {
            "warning": "Oracle post-hoc pilot quantiles; NEVER use for online routing threshold calibration (use sub-val).",
            "heads": head_quantiles,
        }

    write_json(mode_dir / "mode-report.json", summary)
    return summary, correct_map


def run_merge_mode(a):
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    summary, _ = merge_and_score_mode(a.data, a.mode_dir, a.num_shards, tok)
    print(json.dumps({k: summary[k] for k in ("accuracy", "correct", "truncation_rate", "completion_tokens")}, indent=2), flush=True)
    if "pilot_head_thresholds" in summary:
        print("pilot_head_thresholds:", json.dumps(summary["pilot_head_thresholds"], indent=2), flush=True)


def run_build_report(a):
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    prompts = read_jsonl(a.data / "pilot-prompts.jsonl")
    mode_reports = {}
    correct_maps = {}
    for name in a.modes:
        mdir = a.eval_root / name
        rep, cmap = merge_and_score_mode(a.data, mdir, a.num_shards, tok)
        mode_reports[name] = rep
        correct_maps[name] = cmap

    slice_preds = {
        "all": lambda r: True,
        "math": lambda r: r["dataset"] == "math",
        "mathqa": lambda r: r["dataset"] == "mathqa",
        "math/Level 3": lambda r: r["dataset"] == "math" and r.get("level") == "Level 3",
        "all_geometry": lambda r: r["category"] == "geometry",
        "mathqa/physics": lambda r: r["dataset"] == "mathqa" and r["category"] == "physics",
        "mathqa/general": lambda r: r["dataset"] == "mathqa" and r["category"] == "general",
    }

    def compare_pair(b_name, a_name):
        if b_name not in correct_maps or a_name not in correct_maps:
            return None
        return {
            sname: paired_accuracy_comparison(
                correct_maps[b_name],
                correct_maps[a_name],
                [r["id"] for r in prompts if pred(r)],
            )
            for sname, pred in slice_preds.items()
        }

    comparisons = {
        "dynamic_full_vs_static18": compare_pair("dynamic-full", "static18"),
        "dynamic_full_vs_native24": compare_pair("dynamic-full", "native24"),
        "static18_vs_native24": compare_pair("static18", "native24"),
    }
    for mname in a.modes:
        if mname.startswith("dynamic-online"):
            comparisons[f"{mname}_vs_static18"] = compare_pair(mname, "static18")
            comparisons[f"{mname}_vs_dynamic_full"] = compare_pair(mname, "dynamic-full")
            full_acc = mode_reports["dynamic-full"]["accuracy"]
            on_acc = mode_reports[mname]["accuracy"]
            mode_reports[mname]["fraction_of_full_depth_retained"] = round(on_acc / max(full_acc, 1e-6), 4)
            if "dynamic-short" in mode_reports:
                sh_acc = mode_reports["dynamic-short"]["accuracy"]
                gap = full_acc - sh_acc
                mode_reports[mname]["gap_recovered_over_short"] = (
                    round((on_acc - sh_acc) / gap, 4) if abs(gap) >= 1e-4 else None
                )

    out_report = {
        "modes": mode_reports,
        "paired_comparisons": comparisons,
    }
    if a.timing_json and a.timing_json.is_file():
        out_report["timing_4090_batch1"] = json.loads(a.timing_json.read_text())
    write_json(a.eval_root / "pilot-acceptance-report.json", out_report)
    print("Wrote", a.eval_root / "pilot-acceptance-report.json", flush=True)


def select_stratified_timing_prompts(prompts, count, seed=719):
    by_stratum = defaultdict(list)
    for r in prompts:
        key = f"{r['dataset']}/{r.get('level', r['category'])}"
        by_stratum[key].append(r)
    rng = np.random.default_rng(seed)
    total = len(prompts)
    quotas = {}
    rems = []
    for k, items in sorted(by_stratum.items()):
        exact = len(items) * count / total
        base = int(math.floor(exact))
        quotas[k] = base
        rems.append((exact - base, k))
    rem = count - sum(quotas.values())
    for _, k in sorted(rems, key=lambda x: x[0], reverse=True)[:rem]:
        quotas[k] += 1
    chosen = []
    for k, items in sorted(by_stratum.items()):
        perm = rng.permutation(len(items))[: quotas[k]]
        chosen.extend(items[int(i)] for i in perm)
    rng.shuffle(chosen)
    return chosen


def run_timing(a):
    plan = json.loads((a.data / "plan.json").read_text())
    prompt_file = a.data / "pilot-prompts.jsonl"
    if digest(prompt_file) != plan["sha256"][prompt_file.name]:
        raise ValueError("pilot-prompts.jsonl SHA256 mismatch")
    all_prompts = read_jsonl(prompt_file)
    panel = select_stratified_timing_prompts(all_prompts, a.num_prompts, seed=a.seed)

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    panel_pids = [
        tok.apply_chat_template(
            r["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        for r in panel
    ]

    chosen_idx = os.environ["_QWEN_EVAL_CHOSEN_IDX"]
    chosen_uuid = os.environ["_QWEN_EVAL_CHOSEN_UUID"]
    if True:
        os.environ[TIMING_GPU_ENV] = chosen_uuid
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        check_timing_gpu()

        dyn, kernel = load_arm_model(a.model, "dynamic", a.dynamic_ckpt, device)
        st18, _ = load_arm_model(a.model, "static18", a.static18_ckpt, device)
        nat24, _ = load_arm_model(a.model, "native24", a.native24_ckpt, device)

        if a.probe_file is not None:
            width = dyn.route[0].in_features
            dyn.route = load_probe_head(width, a.probe_file, device)

        arms = {
            "static18": (st18, "static18", None),
            "dynamic-online": (dyn, "dynamic-online", a.threshold),
            "dynamic-full": (dyn, "dynamic-full", None),
            "native24": (nat24, "native24", None),
        }

        # Warmup all 4 arms on first 2 prompts
        for w_pids in panel_pids[:2]:
            for m_obj, m_mode, m_th in arms.values():
                greedy_decode_one(m_obj, m_mode, w_pids, min(32, a.max_tokens), device, threshold=m_th)
        torch.cuda.synchronize(device)
        check_timing_gpu()

        rng = np.random.default_rng(a.seed)
        arm_names = list(arms)
        records = {name: [] for name in arm_names}

        for p_idx, (row, pids) in enumerate(zip(panel, panel_pids, strict=True)):
            check_timing_gpu()
            for name in rng.permutation(arm_names):
                m_obj, m_mode, m_th = arms[name]
                res = greedy_decode_one(m_obj, m_mode, pids, a.max_tokens, device, threshold=m_th)
                tids = res["token_ids"]
                stopped = bool(tids and tids[-1] in STOP_SET)
                n_gen = len(tids)
                n_deep = sum(res["routes"])
                mean_l = (
                    18.0
                    if name == "static18"
                    else 24.0
                    if name == "native24"
                    else 15.0 + 9.0 * (n_deep / max(n_gen, 1))
                )
                records[name].append(
                    {
                        "id": row["id"],
                        "dataset": row["dataset"],
                        "category": row["category"],
                        "level": row.get("level"),
                        "prompt_tokens": len(pids),
                        "generated_tokens": n_gen,
                        "truncated": not stopped,
                        "deep_tokens": n_deep,
                        "mean_layers": round(mean_l, 3),
                        "prefill_ms": round(res["prefill_ms"], 3),
                        "decode_ms": round(res["decode_ms"], 3),
                        "total_ms": round(res["total_ms"], 3),
                        "ms_per_token": round(res["total_ms"] / max(n_gen, 1), 3),
                        "decode_ms_per_token": round(res["decode_ms"] / max(n_gen - 1, 1), 3),
                    }
                )
            if (p_idx + 1) % 16 == 0 or p_idx + 1 == len(panel):
                print(f"[timing] completed {p_idx + 1}/{len(panel)} interleaved problems", flush=True)
        check_timing_gpu()

        summary_arms = {}
        for name, trials in records.items():
            tot_ms = [t["total_ms"] for t in trials]
            pre_ms = [t["prefill_ms"] for t in trials]
            dec_ms = [t["decode_ms"] for t in trials]
            gen_toks = [t["generated_tokens"] for t in trials]
            sum_tot_ms = sum(tot_ms)
            sum_dec_ms = sum(dec_ms)
            sum_gen = sum(gen_toks)
            sum_dec_steps = sum(max(g - 1, 0) for g in gen_toks)
            sum_deep = sum(t["deep_tokens"] for t in trials)
            mean_layers = (
                18.0
                if name == "static18"
                else 24.0
                if name == "native24"
                else 15.0 + 9.0 * (sum_deep / max(sum_gen, 1))
            )
            summary_arms[name] = {
                "problems": len(trials),
                "mean_ms_per_problem": round(sum_tot_ms / len(trials), 2),
                "median_ms_per_problem": round(float(np.median(tot_ms)), 2),
                "mean_prefill_ms": round(sum(pre_ms) / len(trials), 2),
                "mean_decode_ms": round(sum_dec_ms / len(trials), 2),
                "overall_ms_per_token": round(sum_tot_ms / max(sum_gen, 1), 3),
                "decode_only_ms_per_token": round(sum_dec_ms / max(sum_dec_steps, 1), 3),
                "mean_generated_tokens": round(sum_gen / len(trials), 2),
                "generated_tokens_stats": numeric_stats(gen_toks),
                "truncation_rate": round(sum(1 for t in trials if t["truncated"]) / len(trials), 4),
                "realized_deep_rate": (
                    round(sum_deep / max(sum_gen, 1), 4) if name.startswith("dynamic") else None
                ),
                "mean_layers": round(mean_layers, 3),
            }

        # Compute speedups vs dynamic-full, native24, and static18
        dyn_on = summary_arms["dynamic-online"]
        speedups = {}
        for ref in ("static18", "dynamic-full", "native24"):
            r_stat = summary_arms[ref]
            speedups[f"dynamic_online_vs_{ref}"] = {
                "per_token_speedup_x": round(r_stat["overall_ms_per_token"] / dyn_on["overall_ms_per_token"], 4),
                "decode_per_token_speedup_x": round(
                    r_stat["decode_only_ms_per_token"] / dyn_on["decode_only_ms_per_token"], 4
                ),
                "per_problem_speedup_x": round(r_stat["mean_ms_per_problem"] / dyn_on["mean_ms_per_problem"], 4),
                "per_problem_delta_ms": round(dyn_on["mean_ms_per_problem"] - r_stat["mean_ms_per_problem"], 2),
            }

        out_data = {
            "gpu_index": int(chosen_idx),
            "gpu_uuid": chosen_uuid,
            "device_name": torch.cuda.get_device_name(device),
            "gdn_kernel": kernel,
            "batch_size": 1,
            "max_new_tokens": a.max_tokens,
            "threshold": a.threshold,
            "probe_file": str(a.probe_file) if a.probe_file else "joint",
            "num_problems": len(panel),
            "arms": summary_arms,
            "speedups": speedups,
            "per_problem_trials": records,
        }
        a.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, out_data)
        print(json.dumps({"arms": summary_arms, "speedups": speedups}, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    fp = sub.add_parser("fit-probes")
    fp.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    fp.add_argument("--dynamic-ckpt", type=Path, required=True)
    fp.add_argument("--sft-data", type=Path, required=True)
    fp.add_argument("--out", type=Path, required=True)
    fp.add_argument("--context", type=int, default=1024)
    fp.add_argument("--fit-questions", type=int, default=1024)
    fp.add_argument("--epochs", type=int, default=4)
    fp.add_argument("--target-deep-rate", type=float, default=0.30)
    fp.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    fp.set_defaults(run=run_fit_probes)

    sd = sub.add_parser("shard-decode")
    sd.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    sd.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    sd.add_argument("--mode", required=True, choices=("dynamic-full", "dynamic-short", "dynamic-online", "static18", "native24"))
    sd.add_argument("--ckpt", type=Path, required=True)
    sd.add_argument("--probe-file", type=Path)
    sd.add_argument("--record-probes-dir", type=Path)
    sd.add_argument("--threshold", type=float)
    sd.add_argument("--max-tokens", type=int, default=384)
    sd.add_argument("--shard-index", type=int, required=True)
    sd.add_argument("--num-shards", type=int, default=8)
    sd.add_argument("--devices", type=int, nargs="+", required=True)
    sd.add_argument("--out", type=Path, required=True)
    sd.set_defaults(run=run_shard_decode)

    mm = sub.add_parser("merge-mode")
    mm.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    mm.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    mm.add_argument("--mode-dir", type=Path, required=True)
    mm.add_argument("--num-shards", type=int, default=8)
    mm.set_defaults(run=run_merge_mode)

    tm = sub.add_parser("timing")
    tm.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    tm.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    tm.add_argument("--dynamic-ckpt", type=Path, required=True)
    tm.add_argument("--static18-ckpt", type=Path, required=True)
    tm.add_argument("--native24-ckpt", type=Path, required=True)
    tm.add_argument("--probe-file", type=Path)
    tm.add_argument("--threshold", type=float, required=True)
    tm.add_argument("--num-prompts", type=int, default=64)
    tm.add_argument("--max-tokens", type=int, default=384)
    tm.add_argument("--seed", type=int, default=719)
    tm.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    tm.add_argument("--out", type=Path, required=True)
    tm.set_defaults(run=run_timing)

    br = sub.add_parser("build-report")
    br.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    br.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    br.add_argument("--eval-root", type=Path, required=True)
    br.add_argument("--modes", nargs="+", required=True)
    br.add_argument("--num-shards", type=int, default=8)
    br.add_argument("--timing-json", type=Path)
    br.set_defaults(run=run_build_report)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

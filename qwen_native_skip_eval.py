"""Scheme A Evaluation: sub-val router probe refit, sharded pilot 400-question decode, and 4090 batch=1 timing."""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from decimal import Decimal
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
        or os.environ.get("_QWEN_NSKIP_EVAL_ISOLATED") == "1"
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
            CUDA_VISIBLE_DEVICES=chosen_uuid,
            OMP_NUM_THREADS="1",
            PYTHONPATH=pp,
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            _QWEN_NSKIP_EVAL_ISOLATED="1",
            _QWEN_NSKIP_CHOSEN_IDX=chosen_idx,
            _QWEN_NSKIP_CHOSEN_UUID=chosen_uuid,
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
from torch.nn import functional as F
from transformers import AutoTokenizer

import qwen_math_cot_v2 as math_verifier
from native_reader_qwen35_pilot import (
    average_ranks,
    configure_delta_kernel,
    grouped_log_probs,
    teacher_terms,
    write_json,
)
from qwen_math_cot_eval import (
    STOP_SET,
    classify_generated_tokens,
    fit_router_probe,
    load_probe_head,
    paired_accuracy_comparison,
    score_probe,
    select_stratified_timing_prompts,
)
from qwen_math_cot_sft import ce_only_terms
from qwen_math_cot_v2 import install_latex_parser, read_jsonl, sanitize_inline_breaks, verify_completions
from qwen_native_skip import NativeSkipLM, load_native_skip_parts, run_layer_range
from qwen_native_skip_sft import collate_math_with_prompt_mask
from teacher_rollouts import digest, numeric_stats, write_jsonl


EVAL_MODES = ("dynamic-full", "dynamic-short", "dynamic-online", "static18", "static24", "native24", "native32")


def text_hidden_size(model):
    config = json.loads((Path(model) / "config.json").read_text())
    return config.get("text_config", config)["hidden_size"]


def load_native_skip_ckpt(base_model_path, ckpt_path, device):
    is_hf_directory = Path(ckpt_path).is_dir()
    text_backbone, head = load_native_skip_parts(ckpt_path if is_hf_directory else base_model_path, text_only=True)
    kernel = configure_delta_kernel(text_backbone, "native")
    if kernel != "fla.ops.gated_delta_rule.chunk":
        raise RuntimeError(f"Expected FLA chunk kernel, got {kernel}")

    if is_hf_directory:
        n_layers = len(text_backbone.layers)
        if n_layers == 32:
            arch_mode = "native32"
        elif n_layers == 24:
            arch_mode = "native24"
        else:
            raise ValueError(f"Unsupported HF directory layer count {n_layers} in {ckpt_path}")
        model = NativeSkipLM(text_backbone, mode=arch_mode, lm_head=head, route_writer_grad=False)
    else:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True, mmap=True)
        design = ckpt.get("design", {})
        sd = ckpt["model"]
        if "mode" in design:
            arch_mode = design["mode"]
        elif design.get("arm") == "native24":
            arch_mode = "native24"
            sd = {(k[5:] if k.startswith("text.") else k): v for k, v in sd.items()}
        else:
            raise ValueError(f"Unrecognized checkpoint design in {ckpt_path}: {design}")

        if "lm_head.weight" not in sd and not design.get("independent_lm_head"):
            head = None
        model = NativeSkipLM(text_backbone, mode=arch_mode, lm_head=head, route_writer_grad=False)
        model.load_state_dict(sd)
    param_dtype = torch.bfloat16 if sum(p.numel() for p in model.parameters()) > 2_000_000_000 else torch.float32
    return model.eval().requires_grad_(False).to(device=device, dtype=param_dtype), kernel, arch_mode


def checkpoint_revision(path):
    if not path.is_dir():
        stat = path.stat()
        return {"checkpoint_bytes": stat.st_size, "checkpoint_mtime_ns": stat.st_mtime_ns}
    weights = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in (".safetensors", ".bin"))
    if not weights:
        raise ValueError(f"No weights found in HF checkpoint directory {path}")
    revisions = {str(file.relative_to(path)): digest(file) for file in weights}
    index_and_config = [path / "config.json", *sorted(path.glob("*.index.json"))]
    return {"checkpoint_files": revisions,
            "checkpoint_config_sha256": {file.name: digest(file) for file in index_and_config}}


@torch.inference_mode()
def collect_native_router_dataset(dynamic_model, examples, context, chunk, device, batch_size=4):
    dynamic_model.eval()
    weight = dynamic_model.output_weight
    feats_list, joint_list, kl_list, ce_deep_list, ce_short_list = [], [], [], [], []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        inputs, labels, prompt_mask = collate_math_with_prompt_mask(batch, context, device)
        decode_mask = (labels != -100) & (~prompt_mask)
        dec_idx = decode_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        if dec_idx.numel() == 0:
            continue
        gold_dec = labels.reshape(-1).index_select(0, dec_idx)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_w, pos_emb, pos_ids, scores = dynamic_model.forward_writer(inputs)
            h_deep, h_short = dynamic_model.forward_from_writer(
                h_w, pos_emb, pos_ids, dual=True, prompt_mask=prompt_mask
            )
            w_dec = h_w.reshape(-1, h_w.shape[-1]).index_select(0, dec_idx)
            d_dec = h_deep.reshape(-1, h_deep.shape[-1]).index_select(0, dec_idx)
            s_dec = h_short.reshape(-1, h_short.shape[-1]).index_select(0, dec_idx)
            j_dec = scores.reshape(-1).index_select(0, dec_idx).float()

            kl_parts, ced_parts, ces_parts = [], [], []
            for offset in range(0, int(gold_dec.numel()), chunk):
                sl = slice(offset, offset + chunk)
                top_ids, target_logp, ce_d = teacher_terms(d_dec[sl], weight, gold_dec[sl], topk=64)
                logits_s = F.linear(s_dec[sl], weight).float()
                logp_s, total_s = grouped_log_probs(logits_s, top_ids)
                ce_s = total_s - logits_s.gather(1, gold_dec[sl][:, None]).squeeze(1)
                kl_s = (target_logp.exp() * (target_logp - logp_s)).sum(-1).clamp_min(0.0)
                ced_parts.append(ce_d)
                ces_parts.append(ce_s)
                kl_parts.append(kl_s)

        feats_list.append(w_dec.to(device="cpu", dtype=torch.bfloat16))
        joint_list.append(j_dec.cpu().numpy())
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


@torch.inference_mode()
def eval_interleaved_subval_ce(dynamic_model, probe_head, subval_examples, tau, context, chunk, device, batch_size=4):
    weight = dynamic_model.output_weight
    ce_sum = 0.0
    n_valid = 0
    deep_dec = 0
    total_dec = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(subval_examples), batch_size):
            batch = subval_examples[start : start + batch_size]
            inputs, labels, prompt_mask = collate_math_with_prompt_mask(batch, context, device)
            valid_idx = (labels.reshape(-1) != -100).nonzero(as_tuple=False).squeeze(-1)
            gold_valid = labels.reshape(-1).index_select(0, valid_idx)
            h_w, pos_emb, pos_ids, joint_scores = dynamic_model.forward_writer(inputs)
            scores = joint_scores.float() if probe_head is None else probe_head(h_w).squeeze(-1).float()
            decode_mask = (labels != -100) & (~prompt_mask)
            routed_dec = (scores > tau) & decode_mask
            active_mask = prompt_mask | routed_dec
            h_inter = dynamic_model.forward_interleaved_from_writer(h_w, pos_emb, pos_ids, active_mask)
            h_v = h_inter.reshape(-1, h_inter.shape[-1]).index_select(0, valid_idx)
            for off in range(0, int(gold_valid.numel()), chunk):
                sl = slice(off, off + chunk)
                ce_sum += float(ce_only_terms(h_v[sl], weight, gold_valid[sl]).sum().item())
            n_valid += int(gold_valid.numel())
            deep_dec += int(routed_dec.sum().item())
            total_dec += int(decode_mask.sum().item())
    return ce_sum / max(n_valid, 1), deep_dec / max(total_dec, 1)


def run_fit_probes(a):
    batch_size = getattr(a, "eval_batch", None)
    if batch_size is None:
        batch_size = 1 if text_hidden_size(a.model) >= 4096 else 4
    if batch_size < 1:
        raise ValueError("--eval-batch must be positive")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    dyn, _, arch_mode = load_native_skip_ckpt(a.model, a.dynamic_ckpt, device)

    train_groups = torch.load(a.sft_data / "math-train-grouped.pt", map_location="cpu", weights_only=False)
    subval_examples = torch.load(a.sft_data / "math-subval-300.pt", map_location="cpu", weights_only=False)
    rng = np.random.default_rng(5028)
    chosen_idx = rng.choice(len(train_groups), size=min(a.fit_questions, len(train_groups)), replace=False)
    fit_examples = [train_groups[int(i)][0] for i in chosen_idx]

    fit_x, fit_joint, fit_kl, fit_ced, fit_ces = collect_native_router_dataset(
        dyn, fit_examples, a.context, 512, device, batch_size=batch_size
    )
    val_x, val_joint, val_kl, val_ced, val_ces = collect_native_router_dataset(
        dyn, subval_examples, a.context, 512, device, batch_size=batch_size
    )

    # Also compute exact full-deep and prefill24+decode-short CE across all subval supervised tokens
    eval_args = (a.context, 512, device)
    full_deep_ce, _ = eval_interleaved_subval_ce(dyn, None, subval_examples, -1e9, *eval_args, batch_size=batch_size)
    full_short_ce, _ = eval_interleaved_subval_ce(dyn, None, subval_examples, 1e9, *eval_args, batch_size=batch_size)

    a.out.mkdir(parents=True, exist_ok=True)
    probes_dir = a.out / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in dyn.route.state_dict().items()}, probes_dir / "joint.pt")

    candidates = {"joint": (val_joint, None)}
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
        candidates[name] = (score_probe(pr, val_x, device), pr)
        torch.save({k: v.cpu() for k, v in pr.state_dict().items()}, probes_dir / f"{name}.pt")

    eval_table = {}
    gap = full_short_ce - full_deep_ce
    for name, (sc, pr_mod) in candidates.items():
        rs = average_ranks(sc)
        rkl = average_ranks(val_kl)
        rce = average_ranks(val_ces - val_ced)
        sp_kl = float(np.corrcoef(rs, rkl)[0, 1]) if rs.std() > 0 and rkl.std() > 0 else 0.0
        sp_ce = float(np.corrcoef(rs, rce)[0, 1]) if rs.std() > 0 and rce.std() > 0 else 0.0
        tau = float(np.quantile(sc, 1.0 - a.target_deep_rate))
        inter_ce, realized_rate = eval_interleaved_subval_ce(
            dyn, pr_mod, subval_examples, tau, *eval_args, batch_size=batch_size
        )
        eval_table[name] = {
            "spearman_kl": round(sp_kl, 5),
            "spearman_ce": round(sp_ce, 5),
            "subval_interleaved_ce": round(inter_ce, 6),
            "subval_interleaved_gap_recovered": round((full_short_ce - inter_ce) / gap, 5) if gap > 1e-6 else None,
            "subval_realized_decode_deep_rate": round(realized_rate, 4),
            "subval_threshold": tau,
        }

    best_refit = min(
        (k for k in eval_table if k != "joint"),
        key=lambda k: (eval_table[k]["subval_interleaved_ce"], -eval_table[k]["spearman_kl"]),
    )
    best_overall = min(
        eval_table,
        key=lambda k: (eval_table[k]["subval_interleaved_ce"], -eval_table[k]["spearman_kl"]),
    )
    summary = {
        "arch_mode": arch_mode,
        "short_depth": dyn.short_depth,
        "full_depth": dyn.full_depth,
        "fit_questions": len(fit_examples),
        "fit_decode_tokens": int(len(fit_kl)),
        "subval_questions": len(subval_examples),
        "subval_decode_tokens": int(len(val_kl)),
        "target_deep_rate": a.target_deep_rate,
        "subval_full_deep_ce": round(full_deep_ce, 6),
        "subval_prefill24_short_ce": round(full_short_ce, 6),
        "subval_mean_decode_kl_gain": round(float(val_kl.mean()), 6),
        "probes": eval_table,
        "best_refit_head": best_refit,
        "best_overall_head": best_overall,
    }
    write_json(a.out / "probe-selection.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


@torch.inference_mode()
def greedy_decode_native(model, eval_mode, prompt_ids, max_new_tokens, device, *, threshold=None, extra_heads=None):
    prompt = torch.tensor([prompt_ids], dtype=torch.int64, device=device)
    cache = model.make_cache()
    p_len = len(prompt_ids)
    emitted = []
    decode_routes = []
    head_scores = {k: [] for k in (extra_heads or {})}

    if eval_mode == "dynamic-full":
        force_deep = True
    elif eval_mode == "dynamic-short":
        force_deep = False
    else:
        force_deep = None

    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        logits = model.prefill_and_first_token(prompt, cache)
        token = logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize(device)
        t_ttft = time.perf_counter()

        tid = int(token.item())
        emitted.append(tid)
        if tid not in STOP_SET:
            for step_idx in range(1, max_new_tokens):
                global_pos = p_len - 1 + step_idx
                if extra_heads and model.is_dynamic:
                    h = model.embed_tokens(token)
                    pos_ids = torch.tensor([[global_pos]], device=device, dtype=torch.int64)
                    pos_emb = model.rotary_emb(h, pos_ids)
                    h = run_layer_range(model.writer, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
                    last_w = h[:, -1]
                    for hname, hmod in extra_heads.items():
                        head_scores[hname].append(float(hmod(last_w).item()))
                    if force_deep is not None:
                        go_deep = bool(force_deep)
                    elif threshold is None:
                        go_deep = True
                    else:
                        go_deep = float(model.route(last_w).item()) > threshold
                    if go_deep:
                        h = run_layer_range(model.middle, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
                    h = run_layer_range(model.tail, h, pos_emb, pos_ids, cache=cache, grad_ckpt=False)
                    logits = model.logits(model.norm(h))
                else:
                    logits, go_deep, _ = model.decode_step(
                        token,
                        cache,
                        global_pos,
                        threshold=threshold if eval_mode == "dynamic-online" else None,
                        force_deep=force_deep,
                    )
                token = logits[:, -1].argmax(-1, keepdim=True)
                tid = int(token.item())
                emitted.append(tid)
                decode_routes.append(0 if eval_mode in ("static18", "static24") else int(go_deep))
                if tid in STOP_SET:
                    break
        torch.cuda.synchronize(device)
        t_end = time.perf_counter()

    first_route = 0 if eval_mode in ("static18", "static24") else 1
    routes = [first_route, *decode_routes]
    return {
        "token_ids": emitted,
        "routes": routes,
        "decode_routes": decode_routes,
        "head_scores": head_scores,
        "prefill_ms": (t_ttft - t0) * 1000.0,
        "decode_ms": (t_end - t_ttft) * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
    }


SIMPLE_NUMBER = r"[+\-−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)"
NUMBER_IN_TEXT = re.compile(rf"(?<![\w.]){SIMPLE_NUMBER}(?!\w|\.\d)")
TERMINAL_RHS_NUMBER = re.compile(rf"\s*(?:\$+\s*)?(?:\\boxed\{{\s*)?(?P<number>{SIMPLE_NUMBER})\s*[}}$%.°\s]*")
ARITHMETIC_OPERATOR = re.compile(r"[+*/^×÷−]|(?<=\d)\s*-\s*(?=\d)|\\(?:times|cdot|div|frac)\b")


def first_rhs_and_final_copy_spans(text):
    """Find newly emitted scalar results and matching final-line copies using only the completion."""
    first_rhs, final_copy = [], []
    seen = set()
    offset = 0

    def number_value(value):
        return Decimal(value.replace(",", "").replace("−", "-"))

    for line in text.splitlines(keepends=True):
        marker = re.match(r"\s*####\s*", line)
        if marker:
            for match in NUMBER_IN_TEXT.finditer(line, marker.end()):
                if number_value(match.group()) in seen:
                    final_copy.append((offset + match.start(), offset + match.end()))
        else:
            lhs, equal, rhs = line.rpartition("=")
            match = TERMINAL_RHS_NUMBER.fullmatch(rhs) if equal and ARITHMETIC_OPERATOR.search(lhs) else None
            earlier = {number_value(item.group()) for item in NUMBER_IN_TEXT.finditer(lhs)}
            if match and number_value(match.group("number")) not in seen | earlier:
                start, end = match.span("number")
                first_rhs.append((offset + len(lhs) + 1 + start, offset + len(lhs) + 1 + end))
            seen.update(number_value(item.group()) for item in NUMBER_IN_TEXT.finditer(line))
        offset += len(line)
    return first_rhs, final_copy


def summarize_native_routing_roles(tok, raw_rows, short_depth=15, full_depth=24, *, first_numeric=False):
    counts = Counter()
    deep_counts = Counter()
    numeric_counts = Counter()
    numeric_deep_counts = Counter()
    total_dec = 0
    deep_dec = 0
    for r in raw_rows:
        tids = r["token_ids"]
        routes = r["routes"]
        dec_routes = r.get("decode_routes", routes[1:])
        total_dec += len(dec_routes)
        deep_dec += sum(int(x) for x in dec_routes)
        pieces = [tok.decode([tid], skip_special_tokens=False) for tid in tids] if first_numeric else None
        roles = classify_generated_tokens(tok, tids, pieces=pieces)
        # Skip index 0 (emitted unconditionally by 24L prefill) when measuring router role selectivity!
        for role, rt in zip(roles[1:], dec_routes, strict=True):
            counts[role] += 1
            deep_counts[role] += int(rt)
        if pieces is not None:
            spans = first_rhs_and_final_copy_spans("".join(pieces))
            start = len(pieces[0]) if pieces else 0
            for piece, route in zip(pieces[1:], dec_routes, strict=True):
                end = start + len(piece)
                for role, intervals in zip(("first_rhs_number", "copied_final_number"), spans, strict=True):
                    if any(
                        any(ch.isdigit() for ch in piece[max(0, left - start):right - start])
                        for left, right in intervals if left < end and right > start
                    ):
                        numeric_counts[role] += 1
                        numeric_deep_counts[role] += int(route)
                start = end

    by_role = {
        role: {
            "tokens": counts[role],
            "deep_tokens": deep_counts[role],
            "deep_rate": round(deep_counts[role] / counts[role], 4) if counts[role] else 0.0,
        }
        for role in sorted(counts)
    }

    def group_stat(keys):
        t = sum(counts[k] for k in keys)
        d = sum(deep_counts[k] for k in keys)
        return {"tokens": t, "deep_tokens": d, "deep_rate": round(d / t, 4) if t else 0.0}

    g_rhs = group_stat(("rhs_result_value", "final_answer_value"))
    g_eval = group_stat(("rhs_result_value", "final_answer_value", "lhs_number_or_formula"))
    g_struct = group_stat(("operator_or_punct", "newline_or_ws", "stop_or_marker"))
    dec_rate = deep_dec / max(total_dec, 1)
    span = float(full_depth) - float(short_depth)

    report = {
        "short_depth": short_depth,
        "full_depth": full_depth,
        "decode_steps": total_dec,
        "decode_deep_steps": deep_dec,
        "decode_deep_rate": round(dec_rate, 4),
        "decode_skip_rate": round(1.0 - dec_rate, 4),
        "decode_mean_layers": round(short_depth + span * dec_rate, 3),
        "rollups": {
            "rhs_and_final_value": g_rhs,
            "all_math_eval_and_formula": g_eval,
            "structural_and_template": g_struct,
            "prose_words": group_stat(("prose_word",)),
            "rhs_vs_final_copy_ratio": (
                round(
                    by_role.get("rhs_result_value", {}).get("deep_rate", 0.0)
                    / max(by_role.get("final_answer_value", {}).get("deep_rate", 0.0), 1e-6),
                    2,
                )
                if by_role.get("final_answer_value", {}).get("tokens", 0) > 0
                else None
            ),
        },
        "by_category": by_role,
    }
    if first_numeric:
        numeric = {
            role: {
                "tokens": numeric_counts[role],
                "deep_tokens": numeric_deep_counts[role],
                "deep_rate": numeric_deep_counts[role] / numeric_counts[role] if numeric_counts[role] else None,
            }
            for role in ("first_rhs_number", "copied_final_number")
        }
        first = numeric["first_rhs_number"]["deep_rate"]
        copy = numeric["copied_final_number"]["deep_rate"]
        report["numeric_result_roles"] = {
            **numeric,
            "rhs_vs_final_copy_ratio": first / copy if first is not None and copy else None,
            "method": "A terminal scalar on the RHS of an arithmetic line, newly present in the derivation, "
                      "versus a numeric span after #### that matches a value already emitted in the derivation.",
        }
    return report


def run_shard_decode(a):
    plan = json.loads((a.data / "plan.json").read_text())
    prompt_file = a.data / f"{a.partition}-prompts.jsonl"
    if digest(prompt_file) != plan["sha256"][prompt_file.name]:
        raise ValueError(f"{prompt_file.name} SHA256 mismatch")
    all_prompts = read_jsonl(prompt_file)
    shard_prompts = all_prompts[a.shard_index :: a.num_shards]
    shard_dir = a.out / f"shard-{a.shard_index}-of-{a.num_shards}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    if not getattr(a, "resume_shard", False):
        decode_native_shard(a, shard_prompts, shard_dir, [])
        return

    with (shard_dir / "write.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        recipe = dict(
            model=str(a.model.resolve()), checkpoint=str(a.ckpt.resolve()),
            **checkpoint_revision(a.ckpt),
            prompts_sha256=plan["sha256"][prompt_file.name], partition=a.partition,
            mode=a.mode, threshold=a.threshold, max_tokens=a.max_tokens,
            probe_file=str(a.probe_file.resolve()) if a.probe_file else None,
            record_probes_dir=str(a.record_probes_dir.resolve()) if a.record_probes_dir else None,
            num_shards=a.num_shards, shard_index=a.shard_index,
        )
        recipe_file = shard_dir / "decode-recipe.json"
        raw = shard_dir / "raw.jsonl"
        partial = shard_dir / "in-progress.jsonl"
        if recipe_file.exists():
            if json.loads(recipe_file.read_text()) != recipe:
                raise ValueError(f"Decode recipe differs in {shard_dir}")
        else:
            if raw.exists() or partial.exists():
                raise ValueError(f"Existing decode rows have no saved recipe in {shard_dir}")
            write_json(recipe_file, recipe)

        if raw.exists():
            rows = read_jsonl(raw)
            if [r["id"] for r in rows] != [r["id"] for r in shard_prompts]:
                raise ValueError(f"Finished shard has different question IDs in {shard_dir}")
            return

        rows = []
        if partial.exists():
            data = partial.read_bytes()
            end = data.rfind(b"\n") + 1
            rows = [json.loads(line) for line in data[:end].splitlines()]
            if end != len(data):
                with partial.open("r+b") as stream:
                    stream.truncate(end)
        if [r["id"] for r in rows] != [r["id"] for r in shard_prompts[:len(rows)]]:
            raise ValueError(f"Partial shard has different question IDs in {shard_dir}")
        if len(rows) == len(shard_prompts):
            write_jsonl(raw, rows)
        else:
            with partial.open("a", encoding="utf-8", buffering=1) as stream:
                decode_native_shard(a, shard_prompts[len(rows):], shard_dir, rows, stream=stream)
        partial.unlink(missing_ok=True)


def decode_native_shard(a, shard_prompts, shard_dir, rows, *, stream=None):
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

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model, _, arch_mode = load_native_skip_ckpt(a.model, a.ckpt, device)
    short_depth = model.short_depth

    extra_heads = {}
    if a.probe_file is not None and model.is_dynamic:
        width = model.route[0].in_features
        model.route = load_probe_head(width, a.probe_file, device)
    if a.record_probes_dir is not None and model.is_dynamic:
        width = model.route[0].in_features
        for pt_file in sorted(a.record_probes_dir.glob("*.pt")):
            extra_heads[pt_file.stem] = load_probe_head(width, pt_file, device)

    for row, prompt_ids in zip(shard_prompts, pids, strict=True):
        res = greedy_decode_native(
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
            "decode_routes": res["decode_routes"],
            "arch_mode": arch_mode,
            "short_depth": short_depth,
            "full_depth": model.full_depth,
        }
        if res["head_scores"]:
            rec["head_scores"] = res["head_scores"]
        rows.append(rec)
        if stream is not None:
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")

    write_jsonl(shard_dir / "raw.jsonl", rows)
    print(f"[{a.mode} shard {a.shard_index}/{a.num_shards}] wrote {len(rows)} completions", flush=True)


def geometry_level_slices():
    return {
        f"math/geometry/Level {number}": (
            lambda row, level=f"Level {number}": row["dataset"] == "math"
            and row["category"] == "geometry" and row.get("level") == level
        )
        for number in range(1, 6)
    }


def merge_and_score_native_mode(data_dir, partition, mode_dir, num_shards, tok):
    install_latex_parser()
    prompts = read_jsonl(data_dir / f"{partition}-prompts.jsonl")
    order = {r["id"]: idx for idx, r in enumerate(prompts)}
    raw_path = mode_dir / "raw.jsonl"
    if raw_path.is_file() and len(existing := read_jsonl(raw_path)) == len(prompts):
        merged = sorted(existing, key=lambda r: order[r["id"]])
    else:
        merged = []
        for s in range(num_shards):
            merged.extend(read_jsonl(mode_dir / f"shard-{s}-of-{num_shards}" / "raw.jsonl"))
        if len(merged) != len(prompts):
            raise ValueError(f"Expected {len(prompts)} {partition} rows in {mode_dir}, got {len(merged)}")
        merged.sort(key=lambda r: order[r["id"]])
        write_jsonl(raw_path, merged)
    if len(merged) != len(order) or {r["id"] for r in merged} != order.keys():
        raise ValueError(f"Decoded IDs do not cover {partition} exactly once in {mode_dir}")

    verify_completions(
        SimpleNamespace(
            data=data_dir,
            partition=partition,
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
        "gsm8k": lambda r: r["dataset"] == "gsm8k",
        "qwen_reserved_263": lambda r: bool(r.get("qwen_reserved_263")),
        "math": lambda r: r["dataset"] == "math",
        "mathqa": lambda r: r["dataset"] == "mathqa",
        "math/Level 1": lambda r: r["dataset"] == "math" and r.get("level") == "Level 1",
        "math/Level 2": lambda r: r["dataset"] == "math" and r.get("level") == "Level 2",
        "math/Level 3": lambda r: r["dataset"] == "math" and r.get("level") == "Level 3",
        "math/Level 4": lambda r: r["dataset"] == "math" and r.get("level") == "Level 4",
        "math/Level 5": lambda r: r["dataset"] == "math" and r.get("level") == "Level 5",
        "math/algebra": lambda r: r["dataset"] == "math" and r["category"] == "algebra",
        "math/geometry": lambda r: r["dataset"] == "math" and r["category"] == "geometry",
        "mathqa/geometry": lambda r: r["dataset"] == "mathqa" and r["category"] == "geometry",
        "mathqa/physics": lambda r: r["dataset"] == "mathqa" and r["category"] == "physics",
        "mathqa/general": lambda r: r["dataset"] == "mathqa" and r["category"] == "general",
        "mathqa/gain": lambda r: r["dataset"] == "mathqa" and r["category"] == "gain",
        "all_geometry": lambda r: r["category"] == "geometry",
    }
    if partition == "test":
        slice_defs.update(geometry_level_slices())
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

    short_depth = int(merged[0].get("short_depth", 15)) if merged else 15
    full_depth = int(merged[0].get("full_depth", 24)) if merged else 24
    routing = summarize_native_routing_roles(
        tok, merged, short_depth=short_depth, full_depth=full_depth, first_numeric=True
    )
    summary = {
        "partition": partition,
        "grader_sha256": digest(Path(math_verifier.__file__)),
        "raw_sha256": digest(raw_path),
        "audit_sha256": digest(mode_dir / "audit.jsonl"),
        "arch_mode": merged[0].get("arch_mode") if merged else None,
        "count": len(prompts),
        "accuracy": slices["all"]["accuracy"],
        "correct": slices["all"]["correct"],
        "status_counts": status_counts,
        "truncation_rate": round(status_counts.get("truncated", 0) / len(prompts), 4),
        "completion_tokens": {**numeric_stats(tok_lens), "mean": round(sum(tok_lens) / len(tok_lens), 2)},
        "slices": slices,
        "routing": routing,
    }

    if merged and merged[0].get("head_scores"):
        head_quantiles = {}
        for hname in merged[0]["head_scores"]:
            all_sc = np.asarray([s for r in merged for s in r["head_scores"][hname]], dtype=np.float64)
            head_quantiles[hname] = {
                f"deep_{int(rate * 100)}": float(np.quantile(all_sc, 1.0 - rate))
                for rate in (0.20, 0.22, 0.25, 0.28, 0.30, 0.32, 0.35)
            }
        summary["diagnostic_pilot_score_quantiles"] = {
            "warning": "Oracle post-hoc pilot quantiles; NEVER use for online routing threshold calibration (use sub-val).",
            "heads": head_quantiles,
        }

    write_json(mode_dir / "mode-report.json", summary)
    return summary, correct_map


def run_merge_mode(a):
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    summary, _ = merge_and_score_native_mode(a.data, a.partition, a.mode_dir, a.num_shards, tok)
    print(
        json.dumps(
            {
                "accuracy": summary["accuracy"],
                "correct": summary["correct"],
                "truncation_rate": summary["truncation_rate"],
                "completion_tokens": summary["completion_tokens"],
                "decode_deep_rate": summary["routing"]["decode_deep_rate"],
                "decode_mean_layers": summary["routing"]["decode_mean_layers"],
            },
            indent=2,
        ),
        flush=True,
    )
    if "pilot_head_thresholds" in summary:
        print("pilot_head_thresholds:", json.dumps(summary["pilot_head_thresholds"], indent=2), flush=True)


def run_timing(a):
    if not a.skip_native_arm and a.native24_ckpt is None:
        raise ValueError("Pass --native24-ckpt for this run or explicitly use --skip-native-arm")
    plan = json.loads((a.data / "plan.json").read_text())
    prompt_file = a.data / "pilot-prompts.jsonl"
    if digest(prompt_file) != plan["sha256"][prompt_file.name]:
        raise ValueError("pilot-prompts.jsonl SHA256 mismatch")
    all_prompts = read_jsonl(prompt_file)
    panel = select_stratified_timing_prompts(all_prompts, a.num_prompts, seed=a.seed)
    if not panel:
        raise ValueError("The timing panel is empty")
    block_size = getattr(a, "timing_block_size", 8)
    if block_size < 1:
        raise ValueError("--timing-block-size must be positive")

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

    chosen_idx = os.environ["_QWEN_NSKIP_CHOSEN_IDX"]
    chosen_uuid = os.environ["_QWEN_NSKIP_CHOSEN_UUID"]
    os.environ[TIMING_GPU_ENV] = chosen_uuid
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    check_timing_gpu()

    staged = text_hidden_size(a.model) >= 4096
    load_device = torch.device("cpu") if staged else device
    dyn, kernel, dyn_arch = load_native_skip_ckpt(a.model, a.dynamic_ckpt, load_device)
    st18, _, st18_arch = load_native_skip_ckpt(a.model, a.static18_ckpt, load_device)
    short_depth = dyn.short_depth
    full_depth = float(dyn.full_depth)
    static_depth = float(st18.short_depth)
    static_name = "static24" if static_depth == 24 else "static18"
    span = full_depth - float(short_depth)

    if a.probe_file is not None:
        width = dyn.route[0].in_features
        dyn.route = load_probe_head(width, a.probe_file, load_device)

    arms = {
        static_name: (st18, static_name, None),
        "dynamic-online": (dyn, "dynamic-online", a.threshold),
    }
    if a.threshold_alt is not None:
        arms["dynamic-online-d32"] = (dyn, "dynamic-online", a.threshold_alt)
    arms["dynamic-full"] = (dyn, "dynamic-full", None)
    if not a.skip_native_arm:
        nat24, _, _ = load_native_skip_ckpt(a.model, a.native24_ckpt, load_device)
        native_name = "native32" if nat24.full_depth == 32 else "native24"
        arms[native_name] = (nat24, native_name, None)

    rng = np.random.default_rng(a.seed)
    arm_names = list(arms)
    records = {name: [] for name in arm_names}

    def warm(names):
        for w_pids in panel_pids[:2]:
            for name in names:
                model, mode, threshold = arms[name]
                greedy_decode_native(model, mode, w_pids, min(32, a.max_tokens), device, threshold=threshold)
        torch.cuda.synchronize(device)
        check_timing_gpu()

    def record(name, row, pids):
        model, mode, threshold = arms[name]
        res = greedy_decode_native(model, mode, pids, a.max_tokens, device, threshold=threshold)
        tids = res["token_ids"]
        n_gen = len(tids)
        n_dec = len(res["decode_routes"])
        n_deep_dec = sum(res["decode_routes"])
        mean_l = (static_depth if name == static_name else full_depth
                  if name in ("native24", "native32", "dynamic-full")
                  else short_depth + span * (n_deep_dec / max(n_dec, 1)))
        records[name].append({
            "id": row["id"], "dataset": row["dataset"], "category": row["category"], "level": row.get("level"),
            "prompt_tokens": len(pids), "generated_tokens": n_gen, "truncated": not (tids and tids[-1] in STOP_SET),
            "decode_steps": n_dec, "decode_deep_steps": n_deep_dec, "decode_mean_layers": round(mean_l, 3),
            "prefill_ms": round(res["prefill_ms"], 3), "decode_ms": round(res["decode_ms"], 3),
            "total_ms": round(res["total_ms"], 3), "ms_per_token": round(res["total_ms"] / max(n_gen, 1), 3),
            "decode_ms_per_token": round(res["decode_ms"] / max(n_dec, 1), 3),
        })

    prompts = list(zip(panel, panel_pids, strict=True))
    if staged:
        names_by_model = {}
        for name, (model, _, _) in arms.items():
            names_by_model.setdefault(model, []).append(name)
        groups = list(names_by_model.items())
        for start in range(0, len(prompts), block_size):
            block = prompts[start:start + block_size]
            for index in rng.permutation(len(groups)):
                model, names = groups[index]
                check_timing_gpu()
                model.to(device)
                try:
                    warm(names)
                    for row, pids in block:
                        check_timing_gpu()
                        for name in rng.permutation(names):
                            record(name, row, pids)
                finally:
                    model.to("cpu")
                    torch.cuda.empty_cache()
            print(f"[timing] completed {start + len(block)}/{len(panel)} problems in randomized model blocks", flush=True)
    else:
        warm(arm_names)
        for p_idx, (row, pids) in enumerate(prompts):
            check_timing_gpu()
            for name in rng.permutation(arm_names):
                record(name, row, pids)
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
        sum_dec_steps = sum(t["decode_steps"] for t in trials)
        sum_deep_dec = sum(t["decode_deep_steps"] for t in trials)
        mean_layers = (
            static_depth
            if name == static_name
            else full_depth
            if name in ("native24", "native32", "dynamic-full")
            else short_depth + span * (sum_deep_dec / max(sum_dec_steps, 1))
        )
        summary_arms[name] = {
            "problems": len(trials),
            "mean_ms_per_problem": round(sum_tot_ms / len(trials), 2),
            "median_ms_per_problem": round(float(np.median(tot_ms)), 2),
            "mean_prefill_ms": round(sum(pre_ms) / len(trials), 2),
            "mean_decode_ms": round(sum(dec_ms) / len(trials), 2),
            "overall_ms_per_token": round(sum_tot_ms / max(sum_gen, 1), 3),
            "decode_only_ms_per_token": round(sum_dec_ms / max(sum_dec_steps, 1), 3),
            "mean_generated_tokens": round(sum_gen / len(trials), 2),
            "generated_tokens_stats": numeric_stats(gen_toks),
            "truncation_rate": round(sum(1 for t in trials if t["truncated"]) / len(trials), 4),
            "realized_decode_deep_rate": (
                round(sum_deep_dec / max(sum_dec_steps, 1), 4) if name.startswith("dynamic") else None
            ),
            "decode_mean_layers": round(mean_layers, 3),
        }

    speedups = {}
    for dyn_arm_name in ("dynamic-online", "dynamic-online-d32"):
        if dyn_arm_name not in summary_arms:
            continue
        dyn_on = summary_arms[dyn_arm_name]
        prefix = dyn_arm_name.replace("-", "_")
        for ref in (static_name, "dynamic-full", "native24", "native32"):
            if ref not in summary_arms:
                continue
            r_stat = summary_arms[ref]
            speedups[f"{prefix}_vs_{ref}"] = {
                "per_token_speedup_x": round(r_stat["overall_ms_per_token"] / dyn_on["overall_ms_per_token"], 4),
                "decode_per_token_speedup_x": round(
                    r_stat["decode_only_ms_per_token"] / dyn_on["decode_only_ms_per_token"], 4
                ) if dyn_on["decode_only_ms_per_token"] > 0 else None,
                "per_problem_speedup_x": round(r_stat["mean_ms_per_problem"] / dyn_on["mean_ms_per_problem"], 4),
                "per_problem_delta_ms": round(dyn_on["mean_ms_per_problem"] - r_stat["mean_ms_per_problem"], 2),
            }

    out_data = {
        "gpu_index": int(chosen_idx),
        "gpu_uuid": chosen_uuid,
        "device_name": torch.cuda.get_device_name(device),
        "gdn_kernel": kernel,
        "dynamic_arch": dyn_arch,
        f"{static_name}_arch": st18_arch,
        "batch_size": 1,
        "max_new_tokens": a.max_tokens,
        "threshold": a.threshold,
        "threshold_alt": a.threshold_alt,
        "probe_file": str(a.probe_file) if a.probe_file else "joint",
        "num_problems": len(panel),
        "timing_schedule": "randomized_model_blocks" if staged else "randomized_per_problem",
        "arms": summary_arms,
        "speedups": speedups,
        "per_problem_trials": records,
    }
    if staged:
        out_data["timing_block_size"] = block_size
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, out_data)
    print(json.dumps({"arms": summary_arms, "speedups": speedups}, indent=2), flush=True)


def run_build_report(a):
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    prompts = read_jsonl(a.data / f"{a.partition}-prompts.jsonl")
    prompt_ids = {row["id"] for row in prompts}
    mode_reports = {}
    correct_maps = {}
    grader_sha256 = digest(Path(math_verifier.__file__))

    for name in a.modes:
        mdir = a.eval_root / name
        explicit = getattr(a, f"existing_{name}_dir", None) if name in ("native24", "native32") else None
        if not mdir.exists() and explicit is not None:
            if not explicit.is_dir():
                raise ValueError(f"Native baseline directory does not exist: {explicit}")
            mdir = explicit
        cached_report = mdir / "mode-report.json"
        cached_audit = mdir / "audit.jsonl"
        if not getattr(a, "rescore", False) and cached_report.is_file() and cached_audit.is_file():
            rep = json.loads(cached_report.read_text())
            raw = mdir / "raw.jsonl"
            if (rep.get("grader_sha256") != grader_sha256 or rep.get("audit_sha256") != digest(cached_audit)
                    or not raw.is_file() or rep.get("raw_sha256") != digest(raw)):
                raise ValueError(f"Stale or unaudited scores in {mdir}. Use --rescore to grade the saved completions.")
            audit_rows = read_jsonl(cached_audit)
            cmap = {r["id"]: (r["status"] in ("answer_verified", "duplicate_correct_trace")) for r in audit_rows}
        else:
            rep, cmap = merge_and_score_native_mode(a.data, a.partition, mdir, a.num_shards, tok)
        if rep["partition"] != a.partition or cmap.keys() != prompt_ids:
            raise ValueError(f"Report for {name} does not match the requested partition")
        mode_reports[name] = rep
        correct_maps[name] = cmap

    slice_preds = {
        "all": lambda r: True,
        "gsm8k": lambda r: r["dataset"] == "gsm8k",
        "qwen_reserved_263": lambda r: bool(r.get("qwen_reserved_263")),
        "math": lambda r: r["dataset"] == "math",
        "mathqa": lambda r: r["dataset"] == "mathqa",
        "math/Level 1": lambda r: r["dataset"] == "math" and r.get("level") == "Level 1",
        "math/Level 2": lambda r: r["dataset"] == "math" and r.get("level") == "Level 2",
        "math/Level 3": lambda r: r["dataset"] == "math" and r.get("level") == "Level 3",
        "math/Level 4": lambda r: r["dataset"] == "math" and r.get("level") == "Level 4",
        "math/Level 5": lambda r: r["dataset"] == "math" and r.get("level") == "Level 5",
        "math/geometry": lambda r: r["dataset"] == "math" and r["category"] == "geometry",
        "all_geometry": lambda r: r["category"] == "geometry",
        "mathqa/physics": lambda r: r["dataset"] == "mathqa" and r["category"] == "physics",
        "mathqa/general": lambda r: r["dataset"] == "mathqa" and r["category"] == "general",
    }
    if a.partition == "test":
        slice_preds.update(geometry_level_slices())

    def compare_pair(b_name, a_name):
        if b_name not in correct_maps or a_name not in correct_maps:
            return None
        out_cmp = {}
        for sname, pred in slice_preds.items():
            ids = [r["id"] for r in prompts if pred(r)]
            if not ids:
                continue
            out_cmp[sname] = paired_accuracy_comparison(
                correct_maps[b_name], correct_maps[a_name], ids, full_precision=a.partition == "test"
            )
        return out_cmp

    static_name = "static24" if "static24" in mode_reports else "static18"
    native_name = "native32" if "native32" in mode_reports else "native24"
    comparisons = {
        f"dynamic_full_vs_{static_name}": compare_pair("dynamic-full", static_name),
        f"dynamic_full_vs_{native_name}": compare_pair("dynamic-full", native_name),
        f"{static_name}_vs_{native_name}": compare_pair(static_name, native_name),
    }
    for mname in a.modes:
        if mname.startswith("dynamic-online"):
            comparisons[f"{mname}_vs_{static_name}"] = compare_pair(mname, static_name)
            comparisons[f"{mname}_vs_dynamic_full"] = compare_pair(mname, "dynamic-full")
            comparisons[f"{mname}_vs_{native_name}"] = compare_pair(mname, native_name)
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
        "partition": a.partition,
        "modes": mode_reports,
        "paired_comparisons": comparisons,
    }
    if a.timing_json and a.timing_json.is_file():
        out_report["timing_4090_batch1"] = json.loads(a.timing_json.read_text())
    out_file = a.eval_root / f"{a.partition}-acceptance-report.json"
    write_json(out_file, out_report)
    print("Wrote", out_file, flush=True)


def _query_free_mib(devices):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    free_map = {}
    for line in out.strip().splitlines():
        idx_s, free_s = [x.strip() for x in line.split(",")]
        free_map[int(idx_s)] = int(free_s)
    return {d: free_map[d] for d in devices}


def run_decode_mode(a):
    """Spawn `len(devices) * workers_per_gpu` parallel shard-decode workers with VRAM headroom check."""
    from qwen_math_cot_rollout import reserve_cards

    free_map = _query_free_mib(a.devices)
    width = text_hidden_size(a.model)
    per_worker_mib = 19500 if width >= 4096 else (10500 if width >= 2560 else 4100)
    workers_per_gpu = min(a.workers_per_gpu, 1) if width >= 4096 else a.workers_per_gpu
    slot_devices = []
    for dev in a.devices:
        max_fit = max(0, (free_map[dev] - 2048) // per_worker_mib)
        k_dev = min(workers_per_gpu, max_fit)
        if k_dev <= 0:
            raise RuntimeError(f"GPU {dev} only has {free_map[dev]} MiB free; cannot safely stack worker without OOM")
        slot_devices.extend([dev] * k_dev)

    num_shards = len(slot_devices)
    prev_pp = os.environ.get("PYTHONPATH", "")
    pp = f"{FLA_RUNTIME}:{prev_pp}" if prev_pp else str(FLA_RUNTIME)
    print(
        f"[decode-mode {a.mode}] Spawning {num_shards} parallel shards across GPUs {slot_devices} (free_mib={free_map})",
        flush=True,
    )
    procs = []
    leases = []
    try:
        if a.allow_stack:
            uuids = gpu_uuids(a.devices)
        else:
            _, uuids, leases = reserve_cards(len(a.devices), a.devices)
        visible = dict(zip(a.devices, uuids, strict=True))
        for s_idx, dev in enumerate(slot_devices):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=visible[dev],
                OMP_NUM_THREADS="1",
                PYTHONPATH=pp,
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                _QWEN_NSKIP_EVAL_ISOLATED="1",
            )
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "shard-decode",
                "--data",
                str(a.data),
                "--partition",
                a.partition,
                "--model",
                str(a.model),
                "--mode",
                a.mode,
                "--ckpt",
                str(a.ckpt),
                "--max-tokens",
                str(a.max_tokens),
                "--shard-index",
                str(s_idx),
                "--num-shards",
                str(num_shards),
                "--devices",
                str(dev),
                "--out",
                str(a.out),
            ]
            if a.probe_file is not None:
                cmd.extend(["--probe-file", str(a.probe_file)])
            if a.record_probes_dir is not None:
                cmd.extend(["--record-probes-dir", str(a.record_probes_dir)])
            if a.threshold is not None:
                cmd.extend(["--threshold", str(a.threshold)])
            procs.append((s_idx, dev, subprocess.Popen(cmd, env=env)))
        for s_idx, dev, pr in procs:
            rc = pr.wait()
            if rc != 0:
                raise RuntimeError(f"shard-decode {s_idx}/{num_shards} on GPU {dev} failed with exit code {rc}")
    finally:
        for _, _, pr in procs:
            if pr.poll() is None:
                pr.terminate()
        for ls in leases:
            ls.close()

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    summary, _ = merge_and_score_native_mode(a.data, a.partition, a.out, num_shards, tok)
    print(
        json.dumps(
            {
                "mode": a.mode,
                "accuracy": summary["accuracy"],
                "correct": summary["correct"],
                "truncation_rate": summary["truncation_rate"],
                "completion_tokens": summary["completion_tokens"],
                "decode_deep_rate": summary["routing"]["decode_deep_rate"],
                "decode_mean_layers": summary["routing"]["decode_mean_layers"],
            },
            indent=2,
        ),
        flush=True,
    )
    if "pilot_head_thresholds" in summary:
        print("pilot_head_thresholds:", json.dumps(summary["pilot_head_thresholds"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    fp = sub.add_parser("fit-probes")
    fp.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    fp.add_argument("--dynamic-ckpt", type=Path, required=True)
    fp.add_argument(
        "--sft-data",
        type=Path,
        default=Path("/data/zhuoxu/hipfire/skipllm/results/qwen35-math-cot-v2-sft/tokenized"),
    )
    fp.add_argument("--out", type=Path, required=True)
    fp.add_argument("--context", type=int, default=1024)
    fp.add_argument("--fit-questions", type=int, default=1024)
    fp.add_argument("--epochs", type=int, default=4)
    fp.add_argument("--eval-batch", type=int, help="Evaluation batch size (defaults to 1 for 9B, otherwise 4)")
    fp.add_argument("--target-deep-rate", type=float, default=0.30)
    fp.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    fp.set_defaults(run=run_fit_probes)

    sd = sub.add_parser("shard-decode")
    sd.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    sd.add_argument("--partition", default="pilot", choices=("pilot", "test"))
    sd.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    sd.add_argument(
        "--mode",
        required=True,
        choices=EVAL_MODES,
    )
    sd.add_argument("--ckpt", type=Path, required=True)
    sd.add_argument("--probe-file", type=Path)
    sd.add_argument("--record-probes-dir", type=Path)
    sd.add_argument("--threshold", type=float)
    sd.add_argument("--max-tokens", type=int, default=384)
    sd.add_argument("--shard-index", type=int, required=True)
    sd.add_argument("--num-shards", type=int, default=8)
    sd.add_argument("--resume-shard", action="store_true", help="Save completed questions before the shard finishes")
    sd.add_argument("--devices", type=int, nargs="+", required=True)
    sd.add_argument("--out", type=Path, required=True)
    sd.set_defaults(run=run_shard_decode)

    dm = sub.add_parser("decode-mode")
    dm.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    dm.add_argument("--partition", default="pilot", choices=("pilot", "test"))
    dm.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    dm.add_argument(
        "--mode",
        required=True,
        choices=EVAL_MODES,
    )
    dm.add_argument("--ckpt", type=Path, required=True)
    dm.add_argument("--probe-file", type=Path)
    dm.add_argument("--record-probes-dir", type=Path)
    dm.add_argument("--threshold", type=float)
    dm.add_argument("--max-tokens", type=int, default=384)
    dm.add_argument("--workers-per-gpu", type=int, default=4)
    dm.add_argument("--allow-stack", action="store_true")
    dm.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    dm.add_argument("--out", type=Path, required=True)
    dm.set_defaults(run=run_decode_mode)

    mm = sub.add_parser("merge-mode")
    mm.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    mm.add_argument("--partition", default="pilot", choices=("pilot", "test"))
    mm.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    mm.add_argument("--mode-dir", type=Path, required=True)
    mm.add_argument("--num-shards", type=int, default=8)
    mm.set_defaults(run=run_merge_mode)

    tm = sub.add_parser("timing")
    tm.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    tm.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    tm.add_argument("--dynamic-ckpt", type=Path, required=True)
    tm.add_argument("--static18-ckpt", type=Path, required=True)
    tm.add_argument(
        "--native24-ckpt",
        type=Path,
        help="Native full-depth checkpoint from this run",
    )
    tm.add_argument("--probe-file", type=Path)
    tm.add_argument("--threshold", type=float, required=True)
    tm.add_argument("--threshold-alt", type=float)
    tm.add_argument("--skip-native-arm", action="store_true")
    tm.add_argument("--num-prompts", type=int, default=48)
    tm.add_argument("--timing-block-size", type=int, default=8, help="Problem block size for models staged on the CPU")
    tm.add_argument("--max-tokens", type=int, default=384)
    tm.add_argument("--seed", type=int, default=719)
    tm.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    tm.add_argument("--out", type=Path, required=True)
    tm.set_defaults(run=run_timing)

    br = sub.add_parser("build-report")
    br.add_argument("--data", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    br.add_argument("--partition", default="pilot", choices=("pilot", "test"))
    br.add_argument("--model", type=Path, default=Path("/data/zhuoxu/models/qwen3.5/Qwen3.5-0.8B"))
    br.add_argument("--eval-root", type=Path, required=True)
    br.add_argument("--modes", nargs="+", required=True)
    br.add_argument("--num-shards", type=int, default=8)
    br.add_argument("--timing-json", type=Path)
    br.add_argument("--rescore", action="store_true", help="Grade the saved completions using this run's verifier")
    br.add_argument(
        "--existing-native24-dir",
        type=Path,
        default=None,
    )
    br.add_argument("--existing-native32-dir", type=Path)
    br.set_defaults(run=run_build_report)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

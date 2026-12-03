"""Compare report attention on matched prompts for the 331 and 147 Reader checkpoints."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import native_reader_capacity as cap
from native_reader_capacity_ffn import narrow_factory
from native_reader_capacity_layer_probe import auc
from native_reader_model import rotate
from native_reader_pointer import write_json


def matched_reports(seeds, count):
    rng = np.random.default_rng(863302)
    entities = rng.choice(np.arange(9, 40000, 10), count, replace=False)
    attrs = rng.random((count, cap.ATTRIBUTES)).argsort(axis=1)[:, :cap.REPORT_FIELDS]
    batches = [cap.make_report(cap.fact_table(40000, seed), entities, attrs,
                               np.random.default_rng(863303), "dev") for seed in seeds]
    left, right = batches
    q = np.argmax(left[1] > 1, axis=1) + cap.PREFIX
    if not np.array_equal(left[1], right[1]) or not all(
        np.array_equal(a[:pos], b[:pos]) for a, b, pos in zip(left[0], right[0], q)
    ):
        raise RuntimeError("The paired report prompts and first-value query prefixes must match")
    return batches


def attention_readout(net, ids, q_projection, kv_projection, actual):
    batch, length = ids.shape
    shape = net.s
    cos, sin = net.cos[:length], net.sin[:length]
    q = q_projection.reshape(batch, length, shape.heads, shape.dim).transpose(1, 2)
    k, v = [x.reshape(batch, length, shape.kv_heads, shape.dim).transpose(1, 2)
            for x in kv_projection.chunk(2, dim=-1)]
    q = rotate(q, cos, sin)[:, :, cap.PREFIX - 1:]
    k = rotate(k, cos, sin)
    expand = shape.heads // shape.kv_heads
    scores = q.float() @ k.repeat_interleave(expand, dim=1).float().transpose(-1, -2) / math.sqrt(shape.dim)
    pos = torch.arange(length, device=ids.device)
    visible = pos[None, :] <= pos[cap.PREFIX - 1:, None]
    probs = scores.masked_fill(~visible, -torch.inf).softmax(-1)
    recovered = (probs @ v.repeat_interleave(expand, dim=1).float()).transpose(1, 2).reshape(
        batch, -1, shape.width
    )
    actual = actual[:, cap.PREFIX - 1:].float()
    error = float((recovered - actual).norm() / actual.norm().clamp_min(1e-6))
    if error > .01:
        raise RuntimeError(f"Attention probabilities disagree with the executed attention output: {error:.4f}")

    fields = (torch.arange(probs.shape[2], device=ids.device) // 4).clamp_max(cap.REPORT_FIELDS - 1)
    own_attr = 5 + 2 * fields
    own_value = own_attr + 1
    syntax_token = torch.zeros_like(ids, dtype=torch.bool)
    for token in (cap.BOS, cap.REPORT, cap.START, cap.IS, cap.STOP, cap.STYLE, cap.STYLE + 1):
        syntax_token |= ids == token
    supplied = (pos < cap.PREFIX) & (ids >= cap.VALUE) & (ids < cap.VALUE + cap.VALUES)
    value_positions = torch.arange(6, cap.PREFIX - 1, 2, device=ids.device)
    own_score = scores[:, :, torch.arange(len(fields), device=ids.device), own_value]
    other_mean = (scores.index_select(-1, value_positions).sum(-1) - own_score) / (cap.REPORT_FIELDS - 1)
    readout = dict(matching_value=probs[:, :, torch.arange(len(fields), device=ids.device), own_value],
                   matching_attribute=probs[:, :, torch.arange(len(fields), device=ids.device), own_attr],
                   matching_value_logit_gap=own_score - other_mean,
                   entity_key=probs[..., 2:4].sum(-1), syntax=(probs * syntax_token[:, None, None]).sum(-1),
                   supplied_prompt_values=(probs * supplied[:, None, None]).sum(-1))
    return {name: value.transpose(1, 2).cpu().numpy() for name, value in readout.items()}, error


@torch.inference_mode()
def collect(path, seed, reports):
    net = narrow_factory(1.0)("full36", seed)
    net.load_state_dict(load_file(str(path)))
    net = net.to(device="cuda", dtype=torch.bfloat16).eval()
    taps = {}
    handles = []
    layers = (18, 19)
    for layer in layers:
        block = net.blocks[layer - 1]
        kv = net.bank_proj if block.kv is None else block.kv
        for module, name in ((block.q, "q"), (kv, "kv")):
            handles.append(module.register_forward_hook(
                lambda _m, _i, z, key=(layer, name): taps.__setitem__(key, z)
            ))
        handles.append(block.out.register_forward_pre_hook(
            lambda _m, x, key=(layer, "out"): taps.__setitem__(key, x[0])
        ))
    rows = {layer: [] for layer in layers}
    errors = {layer: [] for layer in layers}
    last = torch.tensor([reports.shape[1] - 2], device="cuda")
    try:
        for x in torch.from_numpy(reports[:, :-1]).split(64):
            x = x.cuda()
            net(x, output_positions=last)
            for layer in layers:
                summary, error = attention_readout(net, x, *(taps[layer, key] for key in ("q", "kv", "out")))
                rows[layer].append(summary)
                errors[layer].append(error)
    finally:
        for hook in handles:
            hook.remove()
    return {layer: {key: np.concatenate([chunk[key] for chunk in rows[layer]]) for key in rows[layer][0]}
            for layer in layers}, {layer: max(errors[layer]) for layer in layers}


def summarize(data, kinds):
    first = np.argmax(kinds > 1, axis=1)
    row = np.arange(len(kinds))
    results = {}
    for layer, regions in data.items():
        outputs = {}
        for group, role in (("copy", 3), ("closed", 6), ("format", 1)):
            all_slots = kinds == role
            first_roles = kinds[row, first] == role
            by_region = {}
            for region, values in regions.items():
                mean = values[all_slots].mean(0)
                by_region[region] = dict(mean=float(mean.mean()), per_head=mean.tolist())
                if first_roles.any():
                    by_region[region]["first_value_only"] = float(values[row, first][first_roles].mean())
            outputs[group] = {"slots": int(all_slots.sum()), "first_value_slots": int(first_roles.sum()), "regions": by_region}
        v = regions["matching_value"]
        outputs["matching_value_auc_copy_vs_closed"] = [auc(v[kinds == 3, h], v[kinds == 6, h])
                                                         for h in range(v.shape[-1])]
        results[layer] = outputs
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--b331", type=Path, required=True)
    p.add_argument("--ref147", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=False)
    pairs = matched_reports((331, 147), 512)
    results = {}
    for label, seed, path, (ids, kinds) in zip(("b331", "ref147"), (331, 147), (a.b331, a.ref147), pairs):
        values, errors = collect(path, seed, ids)
        results[label] = dict(weight=str(path), attention_output_relative_error=errors, layers=summarize(values, kinds))
    write_json(a.out / "attention.json", dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
               reports=512, matched_prefix_through_first_value_query=True,
               protocol="Held-out dev entities. Same prompts; later closed-book histories use each checkpoint's own fact table.",
               checkpoints=results))


if __name__ == "__main__":
    main()

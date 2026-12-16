import bundle_ops as bo
"""Nested native Qwen3.5 routes with one Writer decision and four depth endpoints."""

from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from qwen_math_cot_sft import ce_only_terms, deep_ce_and_targets, short_kl_terms
from qwen_native_skip import NativeSkipLM, build_gather_scatter_indices, run_layer_range


MODE = "dyn20_24_28_32"
DEPTHS = (20, 24, 28, 32)
QUOTAS = (0.48, 0.30, 0.12)
SHORT_WEIGHTS = (0.52 / 0.88, 0.18 / 0.88, 0.18 / 0.88)


def nested_ranks(scores, quotas=QUOTAS):
    size = scores.size(0)
    candidates = torch.arange(size, device=scores.device)
    for gate, rate in enumerate(quotas):
        keep = min(candidates.numel(), round(size * rate))
        values = scores[:, gate].index_select(0, candidates)
        order = values.argsort(descending=True, stable=True)
        selected = candidates.index_select(0, order[:keep])
        yield candidates, selected
        candidates = selected


def quota_masks(prompt_mask, decode_indices, scores, quotas=QUOTAS):
    """Select absolute local quotas, conditional on passing the previous gate."""
    masks = []
    for _, candidates in nested_ranks(scores, quotas):
        active = prompt_mask.reshape(-1).clone()
        active.index_fill_(0, decode_indices.index_select(0, candidates), True)
        masks.append(active.reshape_as(prompt_mask))
    return tuple(masks)


def gather_route_rows(values, world, sizes, group=None):
    """Return the global sequence of token rows and the slice for this rank."""
    if world == 1:
        return values, slice(0, values.size(0))
    rank = dist.get_rank(group)
    count = values.size(0)
    if sizes is None:
        local = torch.tensor([count], dtype=torch.long, device=values.device)
        counts = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(counts, local, group=group)
        sizes = [int(n.item()) for n in counts]
    if len(sizes) != world or sizes[rank] != count:
        raise ValueError("Scheduled token counts differ from the nested route batch")
    start = sum(sizes[:rank])
    width = max(sizes)
    if width == 0:
        return values, slice(0, 0)
    padded = F.pad(values, (0, 0, 0, width - count))
    parts = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(parts, padded, group=group)
    return torch.cat([part[:n] for part, n in zip(parts, sizes, strict=True)]), slice(start, start + count)


class RouteThresholdEMA:
    """Track separate conditional boundaries for oracle gaps and router logits."""

    def __init__(self, momentum, warmup=20):
        self.momentum = momentum
        self.warmup = warmup
        self.updates = {}
        self.boundaries = {}

    def observe(self, name, scores):
        if not scores.numel():
            return None
        updates = self.updates.get(name, 0)
        previous = self.boundaries.get(name)
        keep = torch.ones(scores.shape[0], device=scores.device, dtype=torch.bool)
        observed = []
        parent_rate = 1.0
        for gate, rate in enumerate(QUOTAS):
            values = scores[keep, gate]
            if values.numel():
                threshold = torch.quantile(values, 1.0 - rate / parent_rate)
            else:
                threshold = previous[gate] if previous is not None else torch.quantile(
                    scores[:, gate], 1.0 - rate / parent_rate,
                )
            observed.append(threshold)
            keep &= scores[:, gate] > (previous[gate] if previous is not None else threshold)
            parent_rate = rate
        estimate = torch.stack(observed)
        if previous is not None:
            factor = 1.0 / (updates + 1) if updates < self.warmup else 1.0 - self.momentum
            estimate = previous.lerp(estimate, factor)
        self.boundaries[name] = estimate
        self.updates[name] = updates + 1
        return estimate if updates >= self.warmup else None

    def state_dict(self):
        return {"updates": dict(self.updates),
                "boundaries": {k: v.tolist() for k, v in self.boundaries.items()}}

    def load_state_dict(self, state, device):
        self.updates = dict(state["updates"])
        self.boundaries = {k: torch.tensor(v, dtype=torch.float32, device=device)
                           for k, v in state["boundaries"].items()}


def threshold_ranks(scores, thresholds):
    candidates = torch.arange(scores.size(0), device=scores.device)
    for gate, boundary in enumerate(thresholds):
        selected = candidates[scores[candidates, gate] > boundary]
        yield candidates, selected
        candidates = selected


def conditional_route_targets(deficits, thresholds=None):
    """Distance-weighted BCE on the surviving cohort of each oracle gate."""
    if thresholds is not None:
        return bo.bce_targets(deficits,thresholds)
    targets, weights = torch.zeros_like(deficits), torch.zeros_like(deficits)
    ranks = nested_ranks(deficits) if thresholds is None else threshold_ranks(deficits, thresholds)
    for gate, (eligible, selected) in enumerate(ranks):
        if not eligible.numel():
            continue
        values = deficits[:, gate].index_select(0, eligible)
        boundary = (torch.quantile(values, 1 - selected.numel() / eligible.numel())
                    if thresholds is None else thresholds[gate])
        marginal = (values - boundary).abs().clamp_min(1e-6)
        targets[selected, gate] = 1
        weights[eligible, gate] = marginal / marginal.sum()
    return targets, weights


def projected_masks(prompt_mask, decoder, metric, local_slice, thresholds=None):
    if thresholds is not None:
        passed=metric[local_slice]>thresholds
        one=passed[:,0]
        two=passed[:,1] & one
        three=passed[:,2] & two
        flags=torch.stack((one,two,three),dim=0)
        packed=prompt_mask.flatten().expand(3,-1).clone()
        packed.index_copy_(1,decoder,flags)
        return tuple(packed.view(3,*prompt_mask.shape).unbind(0))
    masks = []
    ranks = nested_ranks(metric) if thresholds is None else threshold_ranks(metric, thresholds)
    for _, selected in ranks:
        active_local = torch.zeros(metric.size(0), dtype=torch.bool, device=metric.device)
        active_local[selected] = True
        active = prompt_mask.flatten().clone()
        active[decoder] = active_local[local_slice]
        masks.append(active.reshape_as(prompt_mask))
    return tuple(masks)


def threshold_masks(prompt_mask, decode_mask, scores, thresholds):
    active = decode_mask
    masks = []
    for j, tau in enumerate(thresholds):
        active = active & (scores[..., j].float() > tau)
        masks.append(prompt_mask | active)
    return tuple(masks)


def calibrate_thresholds(scores, quotas=QUOTAS):
    """Use score order statistics only. A BF16 tie takes the nearest attainable count."""
    scores = np.asarray(scores, dtype=np.float32)
    if scores.ndim != 2 or scores.shape[1] != 3 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Calibration expects nonempty finite [positions, 3] routing scores")
    if len(quotas) != 3 or not 1 >= quotas[0] >= quotas[1] >= quotas[2] >= 0:
        raise ValueError("Invalid nested quota vector")
    active = np.ones(len(scores), dtype=bool)
    taus, counts = [], []
    for j, rate in enumerate(quotas):
        values, frequencies = np.unique(scores[active, j], return_counts=True)
        if not len(values):
            tau = float(scores[:, j].max())
        else:
            cutoffs = np.r_[np.nextafter(values[0], np.float32(-np.inf)), values]
            counts_above = len(scores[active]) - np.r_[0, frequencies.cumsum()]
            target = round(rate * len(scores))
            tau = float(cutoffs[np.abs(counts_above - target).argmin()])
        active &= scores[:, j] > tau
        taus.append(tau)
        counts.append(int(active.sum()))
    return taus, counts


class NativeMultiSkipLM(NativeSkipLM):
    """Retain the v4 router trunk and run a prefix of three four-layer middle groups."""

    def __init__(self, text_model, **kwargs):
        super().__init__(text_model, mode="dyn20_32", **kwargs)
        self.mode = MODE
        self.is_multiskip = True
        self.groups = tuple(tuple(self.middle[i:i + 4]) for i in range(0, 12, 4))
        original = self.route[-1]
        self.route[-1] = nn.Linear(original.in_features, 3)
        self.checkpoint_multi_tail = True
        self.branch_open = False

    def open_branch(self):
        if not self.seam_only or self.route_writer_grad or self.writer_end != 16:
            raise ValueError("Expected a frozen h16 seam")
        self.writer[12:].requires_grad_(True)
        self.middle[:4].requires_grad_(True)
        self.branch_open = True

    def writer_features(self, ids):
        if not self.branch_open:
            return super().writer_features(ids)
        with torch.no_grad():
            h, rotary, positions = self.writer_inputs(ids)
            h = run_layer_range(self.writer[:12], h, rotary, positions)
        h = run_layer_range(self.writer[12:], h, rotary, positions,
                            grad_ckpt=self.training and ids.size(1) > self.long_seq_ckpt_threshold)
        return h, rotary, positions

    def full_middle_features(self, h_w, pos_emb, pos_ids):
        # DDP bucket warm-up and the direct full path need the same active parameters.
        if not self.branch_open:
            return super().full_middle_features(h_w, pos_emb, pos_ids)
        return run_layer_range(self.middle, h_w, pos_emb, pos_ids,
                               grad_ckpt=self.training and h_w.size(1) > self.long_seq_ckpt_threshold)


    def tail_features(self, h, rotary, positions):
        return self.norm(run_layer_range(
            self.tail, h, rotary, positions,
            grad_ckpt=(self.training and self.checkpoint_multi_tail
                       and h.size(1) > self.long_seq_ckpt_threshold),
        ))

    def dense_taps(self, h, rotary, positions):
        taps = [h]
        recompute = self.training and h.size(1) > self.long_seq_ckpt_threshold
        with torch.no_grad() if self.seam_only and not self.branch_open else nullcontext():
            for layers in self.groups:
                h = run_layer_range(layers, h, rotary, positions, grad_ckpt=recompute)
                taps.append(h)
        return taps

    def nested_middle(self, h, rotary, positions, masks):
        seq_len = h.size(1)
        with torch.no_grad() if self.seam_only and not self.branch_open else nullcontext():
            if h.size(0)==1:
                packed=torch.stack(masks,dim=0).flatten(1)
                widths=packed.sum(1).tolist()
                if min(widths)>0:
                    order=torch.argsort((~packed).to(torch.int32),dim=1,stable=True)
                    for layers,w,idx in zip(self.groups,widths,order,strict=True):
                        idx=idx[:w]
                        hp=h.index_select(1,idx)
                        rp=tuple(r.index_select(1,idx) for r in rotary)
                        pp=positions.index_select(1,idx)
                        values=run_layer_range(layers,hp,rp,pp,grad_ckpt=self.training and w>self.long_seq_ckpt_threshold)
                        h=h.index_copy(1,idx,values)
                    return h
            for layers, active in zip(self.groups, masks, strict=True):
                gather, scatter, valid = build_gather_scatter_indices(active)
                h_in = h.gather(1, gather.unsqueeze(-1).expand(-1, -1, h.size(-1)))
                rotary_part = tuple(component.gather(1, gather.unsqueeze(-1).expand(-1, -1, component.size(-1)))
                                    for component in rotary)
                pos_part = positions.gather(1, gather)
                recompute = self.training and gather.size(1) > self.long_seq_ckpt_threshold
                result = run_layer_range(layers, h_in, rotary_part, pos_part, grad_ckpt=recompute)
                result = result.masked_fill(~valid.unsqueeze(-1), 0)
                canvas = torch.cat((h, h.new_zeros(h.size(0), 1, h.size(-1))), dim=1)
                h = canvas.scatter(1, scatter.unsqueeze(-1).expand_as(result), result)[:, :seq_len]
        return h

    def forward(self, ids, *, prompt_mask=None, project_fixed=None, plan_masks=None, dual=True):
        if project_fixed is None:
            return super().forward(ids, dual=dual, prompt_mask=prompt_mask)
        h, rotary, positions, scores = self.forward_writer(ids)
        taps = self.dense_taps(h, rotary, positions)
        # All fixed endpoints share the full-depth prefill, including the last prompt token.
        tail_inputs = [taps[-1], *(torch.where(prompt_mask.unsqueeze(-1), taps[-1], tap) for tap in taps[:-1])]
        if (self.training and getattr(self, "batch_fixed_tails", False)
                and ids.size(0) == 1 and ids.size(1) <= min(512, self.long_seq_ckpt_threshold)):
            # The batch axis isolates each endpoint's recurrence, convolution and attention.
            packed_rotary = tuple(component.repeat(len(tail_inputs), 1, 1) for component in rotary)
            fixed = self.tail_features(torch.cat(tail_inputs), packed_rotary,
                                       positions.repeat(len(tail_inputs), 1)).split(1, dim=0)
        else:
            fixed = [self.tail_features(tap, rotary, positions) for tap in tail_inputs]
        projected = project_fixed(fixed)
        if plan_masks is None:
            return projected, scores, None, None
        masks = plan_masks(scores, projected)
        merged = self.nested_middle(h, rotary, positions, masks)
        return projected, scores, self.tail_features(merged, rotary, positions), masks

    @torch.inference_mode()
    def decode_step(self, token_tensor, cache, global_pos, *, thresholds=None, force_depth=None):
        h = self.embed_tokens(token_tensor)
        positions = torch.tensor([[global_pos]], device=h.device, dtype=torch.long)
        rotary = self.rotary_emb(h, positions)
        h = run_layer_range(self.writer, h, rotary, positions, cache=cache)
        scores = ()
        if force_depth is not None:
            groups = DEPTHS.index(force_depth)
        elif thresholds is None:
            groups = len(self.groups)
        else:
            scores = tuple(self.route(h[:, -1]).float()[0].tolist())
            groups = 0
            for score, tau in zip(scores, thresholds, strict=True):
                if score <= tau:
                    break
                groups += 1
        for layers in self.groups[:groups]:
            h = run_layer_range(layers, h, rotary, positions, cache=cache)
        h = run_layer_range(self.tail, h, rotary, positions, cache=cache)
        return self.logits(self.norm(h)), DEPTHS[groups], scores


def vocabulary_terms(loss, hidden, weight, *targets, recompute):
    if recompute:
        return checkpoint(loss, hidden, weight, *targets, use_reentrant=False)
    return loss(hidden, weight, *targets)


def chunked_terms(hiddens, weight, gold, valid, chunk, recompute, *, project=None):
    """Keep four vectors plus a shared top-64 tail-bucket teacher, with chunked projection."""
    hiddens = tuple(h.flatten(0, 1).index_select(0, valid) for h in hiddens)
    ce = [[], [], [], []]
    kl, targets = [[], [], []], []
    if project is None:
        def project(loss, hidden, weight, *parts):
            return vocabulary_terms(loss, hidden, weight, *parts, recompute=recompute)
    for offset in range(0, gold.numel(), chunk):
        sl = slice(offset, offset + chunk)
        deep_ce, top_ids, logp = project(deep_ce_and_targets, hiddens[0][sl], weight, gold[sl])
        ce[3].append(deep_ce)
        targets.append((top_ids, logp))
        for j, shallow in enumerate(hiddens[1:]):
            shallow_ce, deficit = project(short_kl_terms, shallow[sl], weight, top_ids, logp, gold[sl])
            ce[j].append(shallow_ce)
            kl[j].append(deficit)
    ce = torch.stack(tuple(torch.cat(parts) for parts in ce), dim=-1)
    kl = torch.stack(tuple(torch.cat(parts) for parts in kl), dim=-1)
    return ce, kl, targets


def multiskip_loss(student, model, inputs, labels, prompt_mask, *, inter_weight, deep_weight, short_weight,
                   use_router, chunk, training, is_math_batch, token_indices=None,
                   inter_kl_weight=0.0, world=1, route_sizes=None):
    if token_indices is None:
        valid = labels.flatten().ne(-100).nonzero(as_tuple=True)[0]
        decode_positions = (~prompt_mask.flatten().index_select(0, valid)).nonzero(as_tuple=True)[0]
    else:
        valid, decode_positions = token_indices
    gold = labels.flatten().index_select(0, valid)
    decoder = valid.index_select(0, decode_positions)
    recompute = training and model.checkpoint_vocab
    distill = training and is_math_batch and inter_kl_weight > 0
    weight = model.output_weight
    supervise_router = is_math_batch or (model.seam_only and training)
    running = getattr(model, "route_threshold_ema", None) if training and is_math_batch else None
    route_targets = None
    if running is not None and not hasattr(model,"route_ratios"):
        model.route_ratios=torch.tensor([1.-q/p for q,p in zip(QUOTAS,(1.,*QUOTAS))],device=inputs.device)
    compact_losses = getattr(model, "compact_vocab_losses", None) if training else None
    retain_projection = (is_math_batch and gold.numel() <= 512
                         and getattr(model, "retain_math_vocab_projection", False))

    def project_terms(loss, hidden, weight, *parts):
        if compact_losses is None:
            return vocabulary_terms(loss, hidden, weight, *parts, recompute=recompute)

        def projected(x, w, *targets):
            return compact_losses[loss](F.linear(x, w), *targets)

        return vocabulary_terms(projected, hidden, weight, *parts,
                                recompute=recompute and not retain_projection)

    def project(fixed):
        if compact_losses is not None and retain_projection and 0 < gold.numel() <= min(512,chunk):
            # At most 4 x 512 rows. The teacher stays detached exactly as with separate heads.
            inputs = torch.cat([h.flatten(0,1).index_select(0,valid) for h in fixed],dim=0)
            scores = F.linear(inputs,weight).split(gold.numel(),dim=0)
            ce, ids, logp = compact_losses[deep_ce_and_targets](scores[0],gold)
            pairs = [compact_losses[short_kl_terms](part,ids,logp,gold) for part in scores[1:]]
            ces = torch.stack([pair[0] for pair in pairs]+[ce],dim=1)
            kls = torch.stack([pair[1] for pair in pairs],dim=1)
            return ces,kls,[(ids,logp)]
        return chunked_terms(fixed, weight, gold, valid, chunk, recompute, project=project_terms)

    @torch.no_grad()
    def plan(scores, projected):
        nonlocal route_targets
        deficits = projected[1].detach().index_select(0, decode_positions)
        values = []
        if supervise_router or not use_router:
            values.append(deficits)
        if use_router or running is not None:
            metric = scores.reshape(-1, 3).detach().index_select(0, decoder).float()
            if training and use_router and decoder.numel():
                noise = torch.randn_like(metric)
                metric = metric + 0.15 * metric.std(dim=0, correction=0).clamp_min(1e-4) * noise
            values.append(metric)
        pair = getattr(model, "parallel_pair", None)
        if pair is None:
            joined, local = gather_route_rows(torch.cat(values,dim=1), world,route_sizes,model.training_route_group)
            windows=(joined,)
            chosen=0
        else:
            chosen,sizes=pair
            both,local=gather_route_rows(torch.cat(values,dim=1),8,sizes,None)
            cut=sum(sizes[:4])
            windows=(both[:cut],both[cut:])
            shift=chosen*cut
            local=slice(local.start-shift, local.stop-shift)
            joined=windows[chosen]
        oracle_boundaries,router_boundaries=None,None
        if running is not None:
            for j,window in enumerate(windows):
                oracle=bo.observe(running,"oracle",window[:,:3],model.route_ratios)
                router=bo.observe(running,"router",window[:,3:],model.route_ratios)
                if j==chosen:
                    oracle_boundaries,router_boundaries=oracle,router
        if supervise_router:
            targets, weights = conditional_route_targets(joined[:, :3], oracle_boundaries)
            route_targets = (targets[local], weights[local])
        mask_metric = joined[:, -3:] if use_router else joined[:, :3]
        return projected_masks(prompt_mask, decoder, mask_metric, local,
                               router_boundaries if use_router else oracle_boundaries)

    with torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=inputs.is_cuda):
        (ce, kl, targets), scores, inter, masks = student(
            inputs, prompt_mask=prompt_mask, project_fixed=project,
            plan_masks=plan,
        )
        scores_dec = scores.reshape(-1, 3).index_select(0, decoder).float()
        route_loss = scores_dec.sum() * 0.
        if route_targets is not None:
            target, weight_gate = route_targets
            bce = F.binary_cross_entropy_with_logits(scores_dec, target, reduction="none")
            route_loss = (bce * weight_gate).sum() * (world / len(QUOTAS))

        zeros = ce.new_zeros(())
        sum_inter_ce, sum_inter_kl, kl_count = zeros, zeros, zeros
        h = inter.flatten(0, 1).index_select(0, valid)
        skipped = (~masks[-1] & ~prompt_mask).flatten().index_select(0, valid) if distill else None
        for offset in range(0, gold.numel(), chunk):
            sl = slice(offset, offset + chunk)
            if distill:
                top_ids, logp = targets[offset // chunk]
                ce_i, kl_i = project_terms(short_kl_terms, h[sl], weight, top_ids, logp, gold[sl])
                sum_inter_kl = sum_inter_kl + (kl_i * skipped[sl]).sum()
            else:
                ce_i = project_terms(ce_only_terms, h[sl], weight, gold[sl])
            sum_inter_ce = sum_inter_ce + ce_i.sum()
        weighted_short = ((0.5 * ce[:, :3] + 0.5 * kl) * ce.new_tensor(SHORT_WEIGHTS)).sum()
        loss = deep_weight * ce[:, 3].sum() + inter_weight * sum_inter_ce + short_weight * weighted_short
        if distill:
            kl_count = skipped.sum()
            loss = loss + inter_kl_weight * gold.numel() * sum_inter_kl / kl_count.clamp_min(1)

    return loss, route_loss, {
        "deep_ce_sum": ce[:, 3].sum().detach(), "short_ce_sum": ce[:, 0].sum().detach(),
        "short_kl_sum": kl[:, 0].sum().detach(), "inter_ce_sum": sum_inter_ce.detach(),
        "inter_kl_sum": sum_inter_kl.detach(), "inter_kl_tokens": kl_count.detach(),
        "route_loss": route_loss.detach(), "n_valid": gold.numel(),
    }


@torch.inference_mode()
def evaluate_multiskip(model, examples, replay, args, device, collate):
    was_training = model.training
    model.eval()
    count = 0
    pure_sums = np.zeros(4, dtype=np.float64)
    all_scores = []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for start in range(0, len(examples), args.eval_batch):
            x, y, p = collate(examples[start:start + args.eval_batch], args.context, device)
            valid = y.flatten().ne(-100).nonzero(as_tuple=True)[0]
            gold = y.flatten().index_select(0, valid)
            def project(fixed):
                return chunked_terms(fixed, model.output_weight, gold, valid, args.chunk, False)
            (ce, _, _), scores, _, _ = model(x, prompt_mask=p, project_fixed=project)
            pure_sums += ce.sum(0).cpu().numpy()
            count += gold.numel()
            all_scores.append(scores[y.ne(-100) & ~p].float().cpu().numpy())

        score_table = np.concatenate(all_scores)
        thresholds, counts = calibrate_thresholds(score_table)
        inter_sum = 0.0
        for start in range(0, len(examples), args.eval_batch):
            x, y, p = collate(examples[start:start + args.eval_batch], args.context, device)
            h, rotary, positions, scores = model.forward_writer(x)
            masks = threshold_masks(p, y.ne(-100) & ~p, scores, thresholds)
            tail = model.tail_features(model.nested_middle(h, rotary, positions, masks), rotary, positions)
            selected, gold = tail[y.ne(-100)], y[y.ne(-100)]
            inter_sum += sum(float(ce_only_terms(part, model.output_weight, label).sum())
                             for part, label in zip(selected.split(args.chunk), gold.split(args.chunk), strict=True))

        replay_sum, replay_tokens = 0.0, 0
        for row in replay[:32]:
            batch = torch.as_tensor(row[None, :].astype(np.int64), device=device)
            x, gold = batch[:, :-1], batch[0, 1:]
            h, rotary, positions = model.writer_features(x)
            tail = model.tail_features(model.dense_taps(h, rotary, positions)[-1], rotary, positions)[0]
            replay_sum += sum(float(ce_only_terms(part, model.output_weight, label).sum())
                              for part, label in zip(tail.split(args.chunk), gold.split(args.chunk), strict=True))
            replay_tokens += gold.numel()

    pure = pure_sums / count
    rates = [c / len(score_table) for c in counts]
    model.train(was_training)
    return {
        "subval_math_tokens": count, "subval_deep_ce": round(float(pure[3]), 6),
        "subval_short_ce": round(float(pure[0]), 6), "subval_inter_ce": round(inter_sum / count, 6),
        "subval_fixed_ce": {str(depth): round(float(value), 6) for depth, value in zip(DEPTHS, pure, strict=True)},
        "subval_thresholds": thresholds, "subval_exceedances": rates,
        "subval_decode_mean_layers": 20 + 4 * sum(rates),
        f"fineweb_{args.context}_ce": round(replay_sum / replay_tokens, 6),
    }

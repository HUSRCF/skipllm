"""Mid-training with mixed report recall, continued from a finished 12.8 Mbit multicopy mother checkpoint.

A teacher-forced ladder (native_reader_capacity_ladder.py) starts from the statement layout. On mothers
with strong statement recall, inserting a single (attribute, BLANK) pair drops recall even at the seven
unlisted fields. Three audited mothers give wrong predictions at those fields with mean top wrong-value
probabilities of 0.48-0.69 within the legal values. Earlier context values, other attributes of the same
entity, and matches to a consistent wrong entity account for few errors. The intervention disrupts
entity-to-value retrieval across the report. The computation producing the wrong values remains undetermined.

Following mixed training in Allen-Zhu & Li (Physics of LMs 3.1), keep the multicopy stream unchanged and add one
standard report batch (6 BLANK recall fields, 2 copied random values, cap.make_report weights) after every
fourth batch of that stream. The stream has 320 fact batches and 80 copy-only report batches per exposure,
so 100 mixed report batches are added. Mixed-report subjects come only from the report pool
(entity % 10 != 9). Held-out entities still appear as subjects of the copy-only reports, whose values are
random and unrelated to the table; they never appear in a report with BLANK (closed-book) fields. Held-out
report recall therefore measures transfer of closed-book report retrieval.

Schedule: fresh AdamW from the mother's e1040 weights, stable LR 3e-4 for --stable exposures, cosine to 10%
over the next 40. Branch ffn1-<recipe>-fmt-multicopy-mixrep next to the mother.

--from-mixrep --start 1140 restarts AdamW from the mixed run's e1140 weights and writes a separate
branch. The stable exposure count is measured from that milestone.

--scratch trains the same mixed stream from random initialisation instead (WSD: LR 1e-3 to exposure
--stable, default 1000, cosine to 10% over 40), branch ffn1-<recipe>-fmt-mixrep, to test the effect of
introducing mixed reports at initialization.

--writer-aux adds a loss at the raw Writer exit while keeping the full-depth objective on every batch.
copy-exit uses the tied vocabulary projection on copy-only value slots. role supervises a linear head
on mixed-report value slots. Neither auxiliary term traverses the Reader stack.

--from-scratch-run restarts AdamW from a --scratch run's milestone (e.g. e1000, before its anneal) to extend
the stable phase, branch ffn1-<recipe>-fmt-mixrep-restart-eXXXX-lr<lr>-stable<stable>.
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import native_reader_capacity as cap
from native_reader_capacity_ffn import RECIPES, narrow_factory
from native_reader_capacity_multiformat import held_out, make_batches


class WriterReportLoss(nn.Module):
    def __init__(self, mode, weight):
        super().__init__()
        self.mode = mode
        self.weight = weight
        if mode == "role":
            with torch.random.fork_rng(devices=[]):
                self.route = nn.Linear(cap.SHAPE.width, 1)
            nn.init.zeros_(self.route.weight)
            nn.init.zeros_(self.route.bias)

    def applies(self, known_facts, weights):
        if known_facts or weights is None:
            return False
        mixed_report = bool(np.any(weights == 6))
        return mixed_report == (self.mode == "role")

    def forward(self, net, states, labels, weights):
        # Each four-token field has one weighted value, followed by the report EOS.
        starts = 4 * torch.arange(cap.REPORT_FIELDS, device=weights.device)
        fields = weights[:, :-1].reshape(len(weights), cap.REPORT_FIELDS, 4)
        slots = starts + fields.argmax(-1)
        values = states.gather(1, slots.unsqueeze(-1).expand(-1, -1, states.shape[-1]))
        if self.mode == "copy-exit":
            logits = F.linear(net.final(values), net.embed.weight)
            return F.cross_entropy(logits.flatten(0, 1), labels.gather(1, slots).flatten())
        logits = self.route(values).squeeze(-1)
        return F.binary_cross_entropy_with_logits(logits, (weights.gather(1, slots) == 6).to(logits.dtype))


def mixed_batches(entities):
    base = make_batches("multicopy")
    pool = np.arange(entities)[~held_out(np.arange(entities))]

    def training_batches(db, seed, exposure, batch_size, packing):
        rng = np.random.default_rng([915307, seed, exposure])
        for index, batch in enumerate(base(db, seed, exposure, batch_size, packing)):
            yield batch
            if index % 4 == 2:
                subjects = pool[rng.integers(len(pool), size=batch_size)]
                attrs = rng.random((batch_size, cap.ATTRIBUTES)).argsort(axis=-1)[:, :cap.REPORT_FIELDS]
                ids, weights = cap.make_report(db, subjects, attrs, rng, "train")
                yield (ids[:, :-1], np.ascontiguousarray(ids[:, 1:][:, cap.PREFIX-1:]), slice(cap.PREFIX-1, None),
                       weights, 0)
    return training_batches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("static26", "full36"))
    p.add_argument("recipe", choices=RECIPES)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--entities", type=int, default=40000)
    p.add_argument("--start", type=int, default=1040)
    p.add_argument("--stable", type=int, default=100, help="stable exposures before the 40-exposure anneal")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--writer-aux", choices=("copy-exit", "role"))
    p.add_argument("--writer-aux-weight", type=float, help="defaults to .25 for copy-exit and .1 for role")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--scratch", action="store_true")
    init.add_argument("--from-mixrep", action="store_true",
                      help="restart AdamW from the original mixed run's weights at --start")
    init.add_argument("--from-scratch-run", action="store_true",
                      help="restart AdamW from the --scratch run's weights at --start (use --lr 1e-3 to match it)")
    a = p.parse_args()
    if a.writer_aux and (not a.scratch or a.arm != "full36"):
        p.error("--writer-aux applies to full36 --scratch runs")
    if a.writer_aux_weight is not None and (not a.writer_aux or not 0 < a.writer_aux_weight < math.inf):
        p.error("--writer-aux-weight requires an auxiliary loss and a finite positive weight")
    if a.scratch:
        cap.model = narrow_factory(1.0)
        cap.training_batches = mixed_batches(a.entities)
        end = a.stable+40
        cap.MILESTONES = tuple(sorted(set(cap.MILESTONES) | {200, 300, 400, 500, 600, 700, 800, 900, a.stable, end}))
        recipe = RECIPES[a.recipe]
        branch = f"ffn1-{a.recipe}-fmt-mixrep"
        auxiliary = None
        if a.writer_aux:
            weight = a.writer_aux_weight or {"copy-exit": .25, "role": .1}[a.writer_aux]
            auxiliary = WriterReportLoss(a.writer_aux, weight)
            branch += f"-h18-{a.writer_aux}{weight:g}"
        cap.train(argparse.Namespace(arm=a.arm, seed=a.seed, entities=a.entities, exposures=end, batch=125, lr=1e-3,
                                     weight_decay=recipe["weight_decay"], updates_per_batch=recipe["updates_per_batch"],
                                     cuda_graphs=True, recall_only=True, packing="queries",
                                     branch=branch, parent=None, wsd_decay=(a.stable, end),
                                     writer_auxiliary=auxiliary))
        return
    setting = cap.ROOT/f"d192-n{a.entities}-s{a.seed}"
    mother_branch = f"ffn1-{a.recipe}-fmt-multicopy"
    branch = f"{mother_branch}-mixrep"
    if a.from_scratch_run:
        branch = f"ffn1-{a.recipe}-fmt-mixrep"
        parent = setting/branch/a.arm/f"e{a.start:04d}.safetensors"
        branch += f"-restart-e{a.start:04d}-lr{a.lr:g}-stable{a.stable}"
    elif a.from_mixrep:
        parent = setting/branch/a.arm/f"e{a.start:04d}.safetensors"
        branch += f"-restart-e{a.start:04d}-lr{a.lr:g}-stable{a.stable}"
    else:
        parent = setting/mother_branch/a.arm/f"done-e{a.start}.json"
    if not parent.exists():
        raise FileNotFoundError(parent)
    cap.model = narrow_factory(1.0)
    cap.training_batches = mixed_batches(a.entities)
    decay = a.start+a.stable
    end = decay+40
    cap.MILESTONES = tuple(sorted(set(range(a.start, end+1, 20)) | {decay, end}))
    recipe = RECIPES[a.recipe]
    cap.train(argparse.Namespace(arm=a.arm, seed=a.seed, entities=a.entities, exposures=end, batch=125, lr=a.lr,
                                 weight_decay=recipe["weight_decay"], updates_per_batch=recipe["updates_per_batch"],
                                 cuda_graphs=True, recall_only=True, packing="queries",
                                 branch=branch, parent=parent,
                                 wsd_decay=(decay, end)))


if __name__ == "__main__":
    sys.exit(main())

"""Wire paired vocabulary dX into a private production SFT copy."""

from pathlib import Path


path = Path("qwen_native_skip_sft.py")
source = path.read_text()


def replace_once(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(f"{path}: Expected one copy of {old!r}")
    source = source.replace(old, new)


replace_once(
    "    replay_project = None\n",
    "    replay_project = None\n    grouped_project = None\n    grouped_dx = False\n",
)
replace_once(
    """        replay_project = replay_vocabulary_projector(
            weight, paired=getattr(raw_model, "paired_replay_vocab_gradient", False),
        )""",
    """        grouped_dx = bool(getattr(raw_model, "grouped_replay_dx", False))
        if not grouped_dx:
            replay_project = replay_vocabulary_projector(
                weight, paired=getattr(raw_model, "paired_replay_vocab_gradient", False),
            )""",
)
replace_once(
    "    def project_terms(loss, hidden, *args, offset):",
    "    def project_terms(loss, hidden, *args, offset, path=None):",
)
replace_once(
    "            logits = replay_project(hidden) if replay_project is not None else F.linear(hidden, weight)",
    """            if grouped_project is not None:
                logits = grouped_project(path, offset, hidden.size(0))
            elif replay_project is not None:
                logits = replay_project(hidden)
            else:
                logits = F.linear(hidden, weight)""",
)
replace_once(
    "            inter_valid = inter.reshape(-1, inter.shape[-1]).index_select(0, valid_idx)",
    """            inter_valid = inter.reshape(-1, inter.shape[-1]).index_select(0, valid_idx)
            if grouped_dx:
                from grouped_replay_dx import grouped_vocabulary_projector

                grouped_project = grouped_vocabulary_projector(
                    weight, (deep_valid, short_valid, inter_valid), raw_model.replay_dx_counts,
                )""",
)
replace_once(
    """                else:
                    ce_d, top_ids, target_logp = project_terms(deep_ce_and_targets, deep_valid[sl], gold, offset=offset)
                    ce_s, kl_s = project_terms(short_kl_terms, short_valid[sl], top_ids, target_logp, gold, offset=offset)
                if distill_inter:""",
    """                else:
                    ce_d, top_ids, target_logp = project_terms(
                        deep_ce_and_targets, deep_valid[sl], gold, offset=offset, path=0,
                    )
                    ce_s, kl_s = project_terms(
                        short_kl_terms, short_valid[sl], top_ids, target_logp, gold, offset=offset, path=1,
                    )
                if distill_inter:""",
)
replace_once(
    "                    ce_i = project_terms(ce_only_terms, inter_valid[sl], gold, offset=offset)",
    "                    ce_i = project_terms(ce_only_terms, inter_valid[sl], gold, offset=offset, path=2)",
)
replace_once(
    "    raw_model.paired_replay_vocab_gradient = a.paired_replay_vocab_gradient",
    """    raw_model.paired_replay_vocab_gradient = a.paired_replay_vocab_gradient
    raw_model.grouped_replay_dx = os.environ.get("GROUP_REPLAY_DX") == "1"
    if raw_model.grouped_replay_dx:
        assert a.paired_replay_vocab_gradient and not a.joint_vocab
        raw_model.replay_dx_counts = dict(pairs=0, tails=0)""",
)
replace_once(
    '        design["paired_replay_vocab_gradient"] = True',
    """        design["paired_replay_vocab_gradient"] = True
    if raw_model.grouped_replay_dx:
        design["grouped_replay_dx"] = True""",
)
replace_once(
    '        write_json(a.out / f"benchmark-head-calls-rank-{rank}.json", [',
    """        if raw_model.grouped_replay_dx:
            write_json(a.out / f"benchmark-dx-rank-{rank}.json", raw_model.replay_dx_counts)
        write_json(a.out / f"benchmark-head-calls-rank-{rank}.json", [""",
)
compile(source, str(path), "exec")
path.write_text(source)

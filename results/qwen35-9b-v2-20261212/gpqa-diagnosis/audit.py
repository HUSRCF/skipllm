"""Offline audit of sealed 9B GPQA results. No generation, model loading or regrading in place."""

import ast
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                  OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
RUN = HERE.parent
RESULTS = RUN.parent
REPO = RESULTS.parent
BASE = RESULTS / "qwen35-9b-baseline-eval-20261208"
V1 = RESULTS / "qwen35-9b-multiskip-20261210/evaluation"
V2 = RUN / "evaluation-v2"
PANEL = BASE / "panels/science"
MODEL = REPO / "models/Qwen3.5-9B"
sys.path.insert(0, str(REPO))

from transformers import AutoTokenizer
from qwen_9b_multiskip_eval import prompt_ids
from qwen_math_cot_eval import STOP_SET, paired_accuracy_comparison
from qwen_math_cot_v2 import sanitize_inline_breaks


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file):
    return json.loads(file.read_bytes())


def rows(file):
    with file.open() as f:
        yield from map(json.loads, f)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(tokenizer):
    prepare = load("science_prepare", BASE / "prepare-panels.py")
    names = read(PANEL / "plan.json")["sha256"]
    for name, expected in names.items():
        require(sha(PANEL / name) == expected, name)
    prompts = list(rows(PANEL / "test-prompts.jsonl"))
    keys = list(rows(PANEL / "test-key.jsonl"))
    # Rebuild prompts and keys from pinned sources, without calling seal_panel.
    require(prepare.science_panel() == list(zip(prompts, keys, strict=True)), "panel regeneration")
    question = {r["id"]: r for r in prompts if r["dataset"] == "GPQA-Diamond"}
    gold = {r["id"]: r for r in keys if r["panel"] == "GPQA-Diamond"}
    require(len(question) == 198 and question.keys() == gold.keys(), "roster")
    options, lengths = {}, {}
    source = BASE / "sources/gpqa-diamond_test.jsonl"
    for i, row in enumerate(rows(source), 1):
        k = f"gpqa-diamond:{i}"
        original = prepare.OPTIONS.split(row["question"])
        expected = dict(zip(original[1::2], map(str.strip, original[2::2]), strict=True))
        text = question[k]["messages"][0]["content"].removesuffix("\nSolution:")
        parts = re.split(r"^([A-D])\) ", text, flags=re.M)
        shown = dict(zip(parts[1::2], map(str.strip, parts[2::2]), strict=True))
        require(len(shown) == 4 and Counter(shown.values()) == Counter(expected.values()), k)
        require(shown[gold[k]["answer"]] == expected[row["answer"]], f"shuffled key {k}")
        options[k] = shown
        lengths[k] = len(prompt_ids(tokenizer, question[k]))
    require(len(options) == len(question), "source coverage")
    return [r["id"] for r in prompts], question, gold, options, lengths


def arm_results(root, mode, ids, prompts, keys, options, tokenizer, scorer):
    arm = "four-gear-" + mode
    run = root / "arms" / arm
    folder = run / "decode/science" / arm
    plan_file = run / "evaluation-plan.json"
    plan, digest = read(plan_file), sha(plan_file)
    spec = plan["groups"]["science"]
    cfg = plan["arms"][arm]
    executor = Path(plan["four_gear_executor"]["path"])
    require(sha(executor) == plan["four_gear_executor"]["sha256"], "executor changed")
    require(sha(REPO / "qwen_9b_multiskip_eval.py") == plan["four_gear_evaluator_sha256"], "decoder changed")
    for f, key in (("tokenizer.json","tokenizer"), ("chat_template.jinja","chat_template"), ("config.json","model_config")):
        require(sha(MODEL / f) == plan[key + "_sha256"], f)
    require(plan["dtype"] == "bfloat16" and plan["sampling"] == "greedy" and not plan["enable_thinking"], "decode")
    require(spec == dict(cap=512, questions=778, shards=8, registry_sha256=sha(PANEL/"plan.json")), "science spec")
    require(read(folder.parent / "summary.json")["plan_sha256"] == digest, "summary")
    require((cfg["thresholds"] is None) == (mode == "full"), "threshold mode")
    for f, value in read(PANEL / "plan.json")["sha256"].items():
        require(sha(run / "panels/science" / f) == value, f)
    paired = read(V2 / "arms" / arm / "decode/science/paired-vs-v1.json")
    audit_path = folder / "audit.jsonl"
    require(sha(audit_path) == paired[("v1" if root == V1 else "v2") + "_audit_sha256"], "audit hash")
    old = list(rows(audit_path))
    labels = {r["id"]: r for r in old}
    require(len(labels) == len(old) == len(ids) and set(labels) == set(ids), "audit roster")
    records = {}
    receipt = dict(plan_sha256=digest, audit_sha256=sha(audit_path), checkpoint_sha256=cfg["checkpoint_sha256"],
                   thresholds=cfg["thresholds"], raw_sha256=[], diamondhill_shards=[])
    for i in range(spec["shards"]):
        directory = folder / f"shard-{i}-of-8"
        raw = directory / "raw.jsonl"
        recipe = read(directory / "decode-recipe.json")
        require(recipe == dict(arm=arm, group="science", shard=i, plan_sha256=digest,
                               **cfg["checkpoint_revision"]), "shard recipe")
        receipt["raw_sha256"].append(sha(raw))
        remote = directory / "diamondhill.json"
        if remote.is_file():
            rec = read(remote)
            expected = dict(gpu="MI250", group="science", shard=i, shards=8, arm=arm, cap=512,
                            raw_sha256=sha(raw), checkpoint_sha256=cfg["checkpoint_sha256"], thresholds=cfg["thresholds"],
                            evaluator_sha256=plan["four_gear_evaluator_sha256"], executor_sha256=sha(executor))
            require(all(rec[k] == v for k,v in expected.items()), "remote receipt")
            require(sha(V1 / "diamondhill-bundle/arms" / arm / "panels/science/test-prompts.jsonl")
                    == sha(PANEL / "test-prompts.jsonl"), "remote prompts")
            receipt["diamondhill_shards"].append(i)
        data = list(rows(raw))
        require([x["id"] for x in data] == ids[i::8], "shard order")
        for r in data:
            k = r["id"]
            if k not in keys:
                continue
            tokens, depths = r["token_ids"], r["decode_depths"]
            stopped = tokens[-1] in STOP_SET
            require(len(tokens) == len(depths)+1 == r["completion_tokens"] == labels[k]["completion_tokens"], k)
            require(len(tokens) <= 512 and (stopped or len(tokens) == 512) and not STOP_SET.intersection(tokens[:-1]), k)
            require(r["finish_reason"] == ("stop" if stopped else "length") and labels[k]["truncated"] == (not stopped), k)
            require(set(depths) <= ({32} if mode == "full" else {20,24,28,32}), k)
            text = sanitize_inline_breaks(tokenizer.decode(tokens[:-1] if stopped else tokens, skip_special_tokens=False))
            require(text == r["text"], f"text reconstruction {k}")
            outcome = scorer.answer_outcome(r, keys[k], prompts[k], plan)
            require(all(labels[k].get(field) == value for field,value in outcome.items()), f"score {k}")
            last = scorer.FINAL.fullmatch(text.strip().splitlines()[-1].strip())
            final = last[1].strip() if last and stopped else None
            require(not stopped or final, f"unrecognized answer {k}")
            letter = final in list("ABCD")
            correct = outcome["status"] == "correct"
            require(correct == (final == keys[k]["answer"]), f"letter check {k}")
            hits = [s for s,v in options[k].items() if final == v] if not letter and stopped else []
            literal = len(hits) == 1 and keys[k]["answer"] == hits[0]
            status = ("truncated" if not stopped else "correct" if correct else "wrong_letter" if letter
                      else "literal_correct_option" if literal else "literal_other_option" if len(hits)==1 else "other")
            grams = [tuple(tokens[j:j+16]) for j in range(len(tokens)-15)]
            records[k] = dict(status=status, correct=correct, literal=literal, letter=letter,
                              truncated=not stopped, tokens=len(tokens), shard=i, marker="####" in text,
                              repeat16=1-len(set(grams))/max(1,len(grams)) if grams else 0,
                              decode_steps=len(depths), executions=sum(depths))
    require(records.keys()==keys.keys(), "GPQA roster")
    return records, receipt


def paired(x, y, ids, literal=False):
    a, b = ({k:r["correct"] or (literal and r["literal"]) for k,r in z.items()} for z in (x,y))
    values = paired_accuracy_comparison(b, a, ids, full_precision=True)
    return dict(v1=sum(a[k] for k in ids), v2=sum(b[k] for k in ids), **values)


def summary(x,y,ids):
    def describe(z):
        vals = [z[k] for k in ids]
        return dict(outcomes=Counter(r["status"] for r in vals),
                    mean_layers=sum(r["executions"] for r in vals)/sum(r["decode_steps"] for r in vals),
                    tokens_median=statistics.median(r["tokens"] for r in vals),
                    tokens_mean=statistics.mean(r["tokens"] for r in vals),
                    cap_with_marker=sum(r["truncated"] and r["marker"] for r in vals),
                    cap_repeat16_above_10pct=sum(r["truncated"] and r["repeat16"]>.1 for r in vals))
    ended = [k for k in ids if not x[k]["truncated"] and not y[k]["truncated"]]
    letters = [k for k in ids if x[k]["letter"] and y[k]["letter"]]
    return dict(official=paired(x,y,ids), literal_sensitivity=paired(x,y,ids,True),
                both_finished=paired(x,y,ended), both_letters=paired(x,y,letters),
                both_finished_literal_sensitivity=paired(x,y,ended,True),
                v1=describe(x),v2=describe(y),
                transitions={s:Counter(y[k]["status"] for k in ids if x[k]["status"]==s)
                             for s in sorted({x[k]["status"] for k in ids})})


def supervision():
    train = RESULTS / "qwen35-9b-sft-ready-code-final-20261208"
    file = train / "split/train-sft-top2.jsonl"
    require(sha(file) == read(file.parent / "sft-split-plan.json")["sha256"][file.name], "split digest")
    plans = [(V1.parent/"four-gear/design.json", train/"diamondhill-sft-data-manifest.json"),
             (V2/"checkpoint/design.json", V2/"checkpoint/sft-data-manifest.json")]
    for design,manifest in plans:
        require(sha(manifest) == read(design)["data_manifest_sha256"], "data digest")
    grouped = [read(path)["sha256"]["math-train-grouped.pt"] for _,path in plans]
    require(grouped[0]==grouped[1], "supervision changed")
    schedule = RUN / "schedule-staged/schedule.json"
    require(sha(schedule)==read(plans[1][0])["frozen_schedule_sha256"], "schedule hash")
    plan = read(schedule)
    require(plan["supervision_sha256"] == grouped[0], "schedule inputs")
    counts = {}
    domains = {}
    for row in rows(file):
        domain = row["sft_domain"]
        require(domains.setdefault(row["id"],domain)==domain, "mixed-domain id")
        c = counts.setdefault(domain, Counter())
        c["traces"] += 1
        prompt = row["messages"][0]["content"]
        c["asks_number_or_expression"] += int("followed by the final number or mathematical expression" in prompt)
        c["asks_choice_letter"] += int("choice letter" in prompt.lower())
        c["four_labeled_lines"] += int(len(re.findall(r"^[ABCD][.)]\s+", prompt, re.M)) == 4)
        c["ends_in_letter"] += int(bool(re.search(r"(?im)^####\s*\(?[A-D]\)?\s*\Z", row["completion"])))
    # The frozen training pack enumerates groups in sorted question ID order.
    order = sorted(domains)
    require(len(order)==plan["coverage"]["unique_questions"], "schedule roster")
    exp = {}
    sft = plan["sft"]["supervision"]
    for key,steps in (("seam",plan["seam"]["supervision"]), ("epoch1",sft[:1958]), ("epoch2",sft[1958:])):
        exp[key] = Counter(domains[order[i]] for step in steps for i,_ in step)
    require(exp["epoch1"]["science"]==exp["epoch2"]["science"]==8950, "science exposures")
    return dict(file_sha256=sha(file), shared_grouped_sha256=grouped[0], trace_counts=counts, v2_exposures=exp)


def controls(keys, arms):
    result={}
    for arm in ("native32","dynamic-full"):
        run=RESULTS/"qwen35-9b-stage2-eval-20261209/arms"/arm
        require(read(run/"evaluation-plan.json")["groups"]["science"]["registry_sha256"]==sha(PANEL/"plan.json"),arm)
        path=run/"decode/science"/arm/"audit.jsonl"
        z={r["id"]:r["status"]=="correct" for r in rows(path) if r["id"] in keys}
        require(z.keys()==keys.keys(), arm)
        result[arm]=dict(correct=sum(z.values()), audit_sha256=sha(path),
                         versus_control={name:paired_accuracy_comparison(
                             {k:v["correct"] for k,v in data.items()},z,list(keys),full_precision=True)
                             for name,data in arms.items()})
    return result


def decode_sources():
    dirs = [V1.parent/"code", RUN/"ops-probes/code-formal"]
    checks = {}
    for filename, cls, names in (
        ("qwen_native_multiskip.py", "NativeMultiSkipLM", ("__init__", "decode_step")),
        ("qwen_native_skip.py", "NativeSkipLM", ("make_cache", "prefill_and_first_token", "logits")),
    ):
        for name in names:
            methods = []
            for folder in dirs:
                tree = ast.parse((folder/filename).read_text())
                block, = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
                method, = [n for n in block.body if isinstance(n, ast.FunctionDef) and n.name == name]
                methods.append(ast.dump(method))
            require(methods[0] == methods[1], f"{cls}.{name} changed")
            checks[f"{cls}.{name}"] = hashlib.sha256(methods[0].encode()).hexdigest()
    return checks


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    scorer = load("gpqa_score",BASE/"score.py")
    ids, prompts, keys, options, lengths = inputs(tokenizer)
    ordered=sorted(keys,key=lengths.get)
    boundary=statistics.median(lengths.values())
    require(lengths[ordered[98]]<boundary<lengths[ordered[99]], "unclear halves")
    require(max(lengths.values())+512 <= 4096,"context overflow")
    report = {"question_count":len(keys), "prompt_token_median":boundary, "max_prompt_tokens":max(lengths.values()),
              "source_sha256":sha(BASE/"sources/gpqa-diamond_test.jsonl"), "panel_hashes":read(PANEL/"plan.json")["sha256"],
              "score_sha256":sha(BASE/"score.py"), "audit_sha256":sha(Path(__file__)),
              "notes":["Strict primary scoring retained. Sensitivity credits a non-letter final line only if it matches "
                       "one unique correct option literally after stripping surrounding whitespace.",
                       "Post-hoc slices and comparisons use unadjusted paired intervals and exact two-sided McNemar tests.",
                       "v1 Full used MI250, v2 Full used the local 4090 pipeline. Generation differences are not isolated training effects."],
              "receipts":{}, "supervision":supervision(), "shared_method_ast_sha256":decode_sources()}
    review = {k:dict(id=k, prompt_tokens=lengths[k]) for k in keys}
    for mode in ("full","online"):
        arms={}
        for root,version in ((V1,"v1"),(V2,"v2")):
            name=version+"_"+mode
            z,report["receipts"][name]=arm_results(root,mode,ids,prompts,keys,options,tokenizer,scorer)
            arms[version]=z
            for k,r in z.items():
                review[k].update({name+"_status":r["status"],name+"_tokens":r["tokens"],
                                  name+"_mean_layers":round(r["executions"]/r["decode_steps"],3),"shard":r["shard"]})
        x,y=arms.values()
        paired_path=V2/"arms"/("four-gear-"+mode)/"decode/science/paired-vs-v1.json"
        order=[r["id"] for r in rows(paired_path.parent/("four-gear-"+mode)/"audit.jsonl") if r["id"] in keys]
        report[mode]={"all":summary(x,y,order),"short_prompt":summary(x,y,ordered[:99]),
                      "long_prompt":summary(x,y,ordered[99:])}
        actual=read(paired_path)["slices"]["GPQA-Diamond"]
        require(all(report[mode]["all"]["official"][k]==v for k,v in actual.items()), "paired result")
        if mode=="full":
            report["controls"]=controls(keys,arms)
            for k in keys:
                review[k]["full_change"]=int(y[k]["correct"])-int(x[k]["correct"])
    with (HERE/"questions.csv").open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(review.values()))))
        writer.writeheader()
        writer.writerows(sorted(review.values(),key=lambda x:(x["full_change"],x["prompt_tokens"])))
    report["review_sha256"]=sha(HERE/"questions.csv")
    (HERE/"summary.json").write_text(json.dumps(report, indent=2,allow_nan=False)+"\n")
    print("Verified 198 GPQA IDs across all four conditions, including raw tokens, decode depths, grader and paired results.")


if __name__ == "__main__":
    main()

"""Check closed answers in STEM rollouts before exporting question-balanced SFT rows."""

import argparse
import ast
import json
import math
import multiprocessing
import re
import signal
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from functools import cache
from pathlib import Path

from sympy.physics import units as si_units
from sympy.physics.units.systems.si import SI

from experiment import write_json
from qwen_math_cot_v2 import CONTROLS, FINAL, install_latex_parser, last_boxed, read_jsonl, verify_unified_eval_answer
from qwen_math_cot_v3 import ALTERNATIVE, NEW_ALTERNATIVE_LINE, SELF_CORRECTION, load_plan, question, sealed_rows
from qwen_webinstruct_rollout import CAP
from teacher_rollouts import digest, numeric_stats, write_jsonl


RELATIVE_TOLERANCE = 0.005
EXACT_CONVERSION_TOLERANCE = 1e-10
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
SCALAR = re.compile(rf"^(?:(?P<variable>[A-Za-z]{{1,6}})\s*=\s*)?(?P<currency>[$€£])?\s*"
                    rf"(?P<number>{NUMBER}(?:\s*/\s*{NUMBER})?)\s*(?P<unit>.*)$")
SCI_NOTATION = re.compile(r"(?<=\d)\s*(?:[x×*]|\\times|\\cdot)\s*10\s*\^\s*"
                          r"(?:\{\s*([+-]?\d+)\s*\}|([+-]?\d+))")
DIRECTION = re.compile(r"\s+((?:up|down|north|south|east|west)(?:ward)?s?|clockwise|counterclockwise)$", re.I)
UNIT_TOKEN = re.compile(r"[A-Za-zµμΩÅ°%$€£]+|[+-]?\d+|[*/^()]")
REQUEST = re.compile(r"\b(?:express|give|write|report|enter|state)\s+(?:(?:your|the) )?(?:final )?"
                     r"(?:answer|result|value)\s+in\s+([^?!.,;\n]{1,32})|"
                     r"\b(?:find|compute|calculate|determine|what is)\s+(?:(?:the|its)\s+)?"
                     r"(?:speed|velocity|acceleration|distance|length|mass|time|force|work|energy|pressure|"
                     r"temperature|concentration|power|volume|charge|current|voltage|answer|result)"
                     r"\s+\(?\s*in\s+([^?!.,;\n]{1,32})(?=[?)])|"
                     r"\bhow many\s+([A-Za-zµμΩ°]+(?:\s+(?:per|of)\s+[A-Za-zµμΩ°]+)?)", re.I)
PERCENT_REQUEST = re.compile(r"\b(?:what|find|calculate|determine)\s+(?:is the\s+|the\s+)?percent(?:age)?\b"
                             r"|\b(?:as|in)\s+(?:a\s+)?percent(?:age)?\b", re.I)
ROUNDING = re.compile(r"\b(?:round(?:ed)?\s+)?to\s+(\d|one|two|three|four|five|six)\s+decimal places?\b", re.I)
MATH_MARKUP = re.compile(r"[=^+\\*/()]|(?:\d|[a-z])\s*-\s*(?:\d|[a-z])|[π∞]")
ELEMENTARY_FN = re.compile(r"(?<![A-Za-z\\])(sin|cos|tan|sec|csc|cot|exp|ln|log)(?=\s|[({|])")
TEMP_CHANGE = re.compile(r"\b(?:temperature (?:rise|drop|change|difference|increase|decrease)|by how many degrees)\b", re.I)
SI_NAMES = {
    "m": "meter", "g": "gram", "s": "second", "min": "minute", "h": "hour", "day": "day", "yr": "year",
    "A": "ampere", "K": "kelvin", "mol": "mole", "L": "liter", "N": "newton", "J": "joule", "W": "watt",
    "Pa": "pascal", "V": "volt", "C": "coulomb", "F": "farad", "T": "tesla", "Hz": "hertz", "H": "henry",
    "Wb": "weber", "Ω": "ohm", "S": "siemens", "eV": "electronvolt", "amu": "atomic_mass_unit",
    "atm": "atmosphere", "bar": "bar", "torr": "torr", "mmHg": "mmHg",
    "in": "inch", "ft": "foot", "mi": "mile", "lb": "pound",
}
UNIT_WORDS = {
    "meter": "m", "metre": "m", "centimeter": "cm", "centimetre": "cm", "kilometer": "km",
    "kilometre": "km", "millimeter": "mm", "millimetre": "mm", "second": "s", "sec": "s", "minute": "min",
    "hour": "h", "hr": "h", "year": "yr", "gram": "g", "kilogram": "kg", "milligram": "mg",
    "newton": "N", "joule": "J", "watt": "W", "pascal": "Pa", "coulomb": "C", "volt": "V",
    "ampere": "A", "amp": "A", "ohm": "Ω", "tesla": "T", "kelvin": "K", "mole": "mol",
    "liter": "L", "litre": "L", "milliliter": "mL", "millilitre": "mL", "molar": "M",
    "calorie": "cal", "kilocalorie": "kcal", "radian": "rad", "degree": "deg", "°": "deg",
    "percent": "%", "dollar": "$", "USD": "$", "GBP": "£", "EUR": "€", "mile": "mi", "feet": "ft",
    "foot": "ft", "inch": "in", "pound": "lb", "lbm": "lb", "celsius": "°C", "fahrenheit": "°F",
}
PREFIX = {"da": 1e1, "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "d": 1e-1, "c": 1e-2, "m": 1e-3,
          "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}


@dataclass(frozen=True)
class Unit:
    scale: float = 1.0
    dimensions: tuple[tuple[str, int], ...] = ()
    offset: float = 0.0


DIMENSIONLESS = Unit()


def combine(left, right, power):
    # A compound unit such as J/°C describes a temperature interval.
    dims = Counter(dict(left.dimensions))
    dims.update({dim: exponent * power for dim, exponent in right.dimensions})
    return Unit(left.scale * right.scale ** power, tuple(sorted((k, v) for k, v in dims.items() if v)))


@cache
def known_units():
    base = {}
    for symbol, name in SI_NAMES.items():
        quantity = getattr(si_units, name)
        dimension = si_units.Dimension(SI.get_dimensional_expr(quantity))
        powers = SI.get_dimension_system().get_dimensional_dependencies(dimension)
        base[symbol] = Unit(float(SI.get_quantity_scale_factor(quantity)),
                            tuple(sorted((str(k.name), int(v)) for k, v in powers.items())))
    base.update({
        "rad": Unit(1.0, (("angle", 1),)), "deg": Unit(math.pi / 180, (("angle", 1),)),
        "cal": Unit(4.184 * base["J"].scale, base["J"].dimensions),
        "lbf": Unit(4.4482216152605 * base["N"].scale, base["N"].dimensions),
        "psi": Unit(6894.757293168 * base["Pa"].scale, base["Pa"].dimensions),
        "erg": Unit(1e-7 * base["J"].scale, base["J"].dimensions),
        "dyn": Unit(1e-5 * base["N"].scale, base["N"].dimensions),
        "Å": Unit(1e-10 * base["m"].scale, base["m"].dimensions),
        "M": combine(base["mol"], base["L"], -1), "%": Unit(0.01), "ppm": Unit(1e-6), "ppb": Unit(1e-9),
        "°C": Unit(1.0, base["K"].dimensions, 273.15),
        "°F": Unit(5.0 / 9.0, base["K"].dimensions, 273.15 - 32.0 * 5.0 / 9.0),
    })
    for label in ("atom", "molecule", "electron", "ion", "particle", "photon", "$", "€", "£"):
        base[label] = Unit(1.0, ((label, 1),))
    return base


def atomic_unit(symbol):
    units = known_units()
    alias = UNIT_WORDS.get(symbol, UNIT_WORDS.get(symbol.casefold(), symbol))
    if alias in units:
        return units[alias]
    if len(symbol) >= 4 and symbol.endswith("s"):
        return atomic_unit(symbol[:-1])
    for prefix, factor in PREFIX.items():
        base = units.get(alias.removeprefix(prefix)) if alias.startswith(prefix) else None
        if base is not None and not base.offset:
            return Unit(factor * base.scale, base.dimensions)
    raise ValueError(f"Unknown unit {symbol!r}")


def eval_unit(node, names):
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 1:
        return DIMENSIONLESS
    if isinstance(node, ast.BinOp):
        left = eval_unit(node.left, names)
        if isinstance(node.op, ast.Pow):
            exponent = ast.literal_eval(node.right)
            if type(exponent) is not int or abs(exponent) > 12:
                raise ValueError("Unsupported unit exponent")
            return combine(DIMENSIONLESS, left, exponent)
        if isinstance(node.op, (ast.Mult, ast.Div)):
            return combine(left, eval_unit(node.right, names), -1 if isinstance(node.op, ast.Div) else 1)
    raise ValueError("Unsupported unit expression")


@cache
def parse_unit(raw):
    if not raw:
        return DIMENSIONLESS
    text = (raw.replace("·", "*").replace(r"\Omega", "Ω").replace(r"\mu", "μ"))
    text = re.sub(r"\b[µμ]\s+(?=[A-Za-z])", "μ", text)
    text = re.sub(r"\bft\s*-\s*lbs?\b", "ft*lbf", text)
    text = re.sub(r"\bper\b", "/", text, flags=re.I)
    text = re.sub(r"([A-Za-zµμΩ])(-?\d)(?!\d)", r"\1^\2", text)
    if text.startswith("/"):
        text = "1" + text
    tokens = UNIT_TOKEN.findall(text)
    if not tokens or len(tokens) > 32 or "".join(tokens) != re.sub(r"\s+", "", text):
        return None
    expression, names, atom_before = [], {}, False
    try:
        for token in tokens:
            is_name = token[0].isalpha() or token[0] in "°%$€£"
            if atom_before and (is_name or token == "("):
                expression.append("*")
            if is_name:
                name = f"u{len(names)}"
                names[name] = atomic_unit(token)
                expression.append(name)
            else:
                expression.append("**" if token == "^" else token)
            atom_before = is_name or token == ")" or token[-1].isdigit()
        return eval_unit(ast.parse(" ".join(expression), mode="eval").body, names)
    except (SyntaxError, ValueError, OverflowError, ZeroDivisionError):
        return None


def clean_answer(text):
    text = text.strip().removesuffix(".").strip()
    if text.startswith("$") and text.endswith("$"):
        text = text.strip("$").strip()
    text = re.sub(r"(?<!\\)\$([^$\n]+)(?<!\\)\$", r"\1", text)
    if text.startswith(r"\boxed{"):
        text = last_boxed(text)[0] or text
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(SUPERSCRIPTS), text)
    text = unicodedata.normalize("NFKC", text).replace("−", "-").replace("÷", "/")
    text = re.sub(r"\\(?:text|textnormal|textrm|mathrm|mbox|operatorname)\s*\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\^\{?\\circ\}?|\\circ\b", "°", text)
    text = text.replace("^°", "°")
    text = re.sub(r"°\s+([CFK])\b", r"°\1", text)
    text = re.sub(r"\\[,!;: ]", " ", text)
    text = text.replace(r"\%", "%").replace(r"\$", "$").replace(r"\dfrac", r"\frac")
    text = SCI_NOTATION.sub(lambda m: "e" + (m[1] or m[2]), text)
    text = re.sub(r"\\(?:cdot|times)\b", "*", text)
    text = re.sub(r"\\frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?\d+)\s*\}", r"\1/\2", text)
    return re.sub(r"\^\{\s*([+-]?\d+)\s*\}", r"^\1", text).strip()


@dataclass(frozen=True)
class Scalar:
    value: Fraction
    unit: str
    direction: str
    variable: str
    resolution: float | None


def scalar(text):
    m = SCALAR.fullmatch(text) if len(text) <= 200 else None
    if m is None:
        return None
    suffix = m["unit"].strip()
    direction = DIRECTION.search(" " + suffix)
    if direction:
        suffix = (" " + suffix)[:direction.start()].strip()
    raw = re.sub(r"[,\s]", "", m["number"])
    if any(abs(int(exponent)) > 120 for exponent in re.findall(r"[eE]([+-]?\d+)", raw)):
        return None
    try:
        if "/" in raw:
            num, den = raw.split("/", 1)
            value = Fraction(num) / Fraction(den)
        else:
            value = Fraction(raw)
        if not math.isfinite(float(value)):
            return None
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    name = direction[1].casefold().removesuffix("s").removesuffix("ward") if direction else ""
    if m["currency"] and suffix:
        suffix = f"{m['currency']} {suffix}"
    resolution = None
    if "/" not in raw and re.search(r"[.eE]", raw) and value:
        decimal = Decimal(raw).as_tuple()
        if len(decimal.digits) >= 2:
            resolution = 10.0 ** decimal.exponent
    return Scalar(value, suffix or m["currency"] or "", name, m["variable"] or "", resolution)


def requested_unit(stem):
    if PERCENT_REQUEST.search(stem):
        return parse_unit("%")
    for match in REQUEST.finditer(stem):
        name = next(group for group in match.groups() if group)
        name = re.split(r"\s+(?:of|rounded|round|using|to)\s+", name, maxsplit=1, flags=re.I)[0]
        unit = parse_unit(clean_answer(name))
        if unit is not None and name.strip():
            return unit
    return None


def grade_scalar(pred, gold, stem, answer_type):
    if pred.variable and gold.variable and pred.variable.casefold() != gold.variable.casefold():
        return "review_variable"
    if pred.direction != gold.direction:
        return "wrong_direction" if gold.direction else "review_direction"
    target = requested_unit(stem)
    pred_unit = parse_unit(pred.unit) if pred.unit else (target or DIMENSIONLESS)
    gold_unit = parse_unit(gold.unit) if gold.unit else (target or DIMENSIONLESS)
    if pred_unit is None or gold_unit is None:
        return "review_unit"
    if target and gold_unit.dimensions != target.dimensions:
        return "review_reference_unit"
    if pred_unit.dimensions != gold_unit.dimensions:
        return "wrong_unit"
    rounding = ROUNDING.search(stem)
    if not rounding and answer_type not in ("Float", "Percentage") and pred_unit == gold_unit:
        return "numeric_verified" if pred.value == gold.value else "wrong_numeric"
    interval = pred_unit.dimensions == known_units()["K"].dimensions and TEMP_CHANGE.search(stem)
    a = float(pred.value) * pred_unit.scale + (0.0 if interval else pred_unit.offset)
    b = float(gold.value) * gold_unit.scale + (0.0 if interval else gold_unit.offset)
    if not (math.isfinite(a) and math.isfinite(b)):
        return "review_answer_format"
    if rounding:
        digits = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}.get(rounding[1].casefold())
        digits = digits if digits is not None else int(rounding[1])
        allowed = 0.5 * 10.0 ** -digits * (target or gold_unit).scale
    else:
        relative = RELATIVE_TOLERANCE if answer_type in ("Float", "Percentage") else EXACT_CONVERSION_TOLERANCE
        allowed = relative * abs(float(gold.value) * gold_unit.scale)
        if gold.resolution and answer_type in ("Float", "Percentage"):
            allowed = max(allowed, 0.5 * gold.resolution * gold_unit.scale)
    if abs(a - b) > allowed:
        return "wrong_numeric"
    return "numeric_converted" if pred_unit != gold_unit else "numeric_verified"


def grade_answer(predicted, reference, prompt):
    a, b = clean_answer(predicted), clean_answer(reference["answer"])
    pred, gold = scalar(a), scalar(b)
    stem, answer_type = question(prompt), reference["answer_type"]
    symbolic_domain = prompt["category"] == "calculus" or (
        prompt["category"] == "physics" and answer_type == "Expression" and requested_unit(stem) is None
    )
    if pred and gold:
        status = grade_scalar(pred, gold, stem, answer_type)
        if status != "review_unit" or not symbolic_domain or not MATH_MARKUP.search(b):
            return status
    if (not symbolic_domain or not MATH_MARKUP.search(b) or max(len(a), len(b)) > 120):
        return "review_reference" if gold is None else "review_answer_format"
    if pred and pred.unit and parse_unit(pred.unit) is not None:
        return "wrong_unit"
    if gold and gold.unit and parse_unit(gold.unit) is not None:
        return "review_answer_format"
    if "=" in a and "=" in b and a.count("=") == b.count("=") == 1:
        lhs_a, rhs_a = a.split("=", 1)
        lhs_b, rhs_b = b.split("=", 1)
        if re.sub(r"\s+", "", lhs_a) == re.sub(r"\s+", "", lhs_b):
            a, b = rhs_a, rhs_b
    if re.search(r"\b(?:integral|antiderivative)\b|\\int\b", stem, re.I):
        constant = re.compile(r"\+\s*[cC]\s*$")
        if constant.search(a) and constant.search(b):
            a, b = constant.sub("", a), constant.sub("", b)
    a, b = (ELEMENTARY_FN.sub(r"\\\1", value).replace("π", r"\pi ") for value in (a, b))
    signal.alarm(2)
    try:
        result = verify_unified_eval_answer(a, b, stem)
    except (TimeoutError, ZeroDivisionError, RecursionError):
        return "review_symbolic"
    finally:
        signal.alarm(0)
    return "symbolic_verified" if result is True else "wrong_symbolic" if result is False else "review_symbolic"


PASSED = {"numeric_verified", "numeric_converted", "symbolic_verified"}


def verify_trace(row, prompt, key, acceptance_cap=CAP):
    text = row["text"].strip()
    body, _, last = text.rpartition("\n")
    final = FINAL.fullmatch(last.strip())
    if row["finish_reason"] == "length":
        return "truncated", None, None
    if row["finish_reason"] not in ("stop", "eos"):
        return "incomplete", None, None
    if not isinstance(row.get("completion_tokens"), int) or row["completion_tokens"] < 1:
        return "missing_length", None, None
    if row["completion_tokens"] > acceptance_cap:
        return "truncated", None, None
    if CONTROLS.search(text) or row.get("reasoning_content"):
        return "chat_control_in_completion", None, None
    if not final or not body.strip() or "####" in body:
        return "invalid_final_line", None, None
    answer = final[1].strip()
    if SELF_CORRECTION.search(body):
        return "self_correction", answer, None
    status = grade_answer(answer, key, prompt)
    if status not in PASSED:
        return status, answer, None
    if ALTERNATIVE.search(body):
        split = NEW_ALTERNATIVE_LINE.search(body)
        if not split or len(ALTERNATIVE.findall(body)) != 1:
            return "review_alternative", answer, None
        body = body[:split.start()].rstrip()
        rhs = body.rsplit("\n", 1)[-1].rsplit("=", 1)
        if len(rhs) != 2 or grade_answer(rhs[1], key, prompt) not in PASSED:
            return "review_alternative", answer, None
    return status, answer, body.rstrip() + "\n#### " + answer


def summarize(rows, samples_per_question):
    counts = Counter(row["status"] for row in rows)
    question_ids = {row["id"] for row in rows}
    verified = [row for row in rows if row["status"] in PASSED]
    solved = len({row["id"] for row in verified})
    lengths = [row["completion_tokens"] for row in verified]
    return {
        "questions": len(question_ids), "samples": len(rows), "solved": solved,
        f"pass_at_{samples_per_question}": solved / len(question_ids), "verified_samples": len(verified),
        "truncated": counts["truncated"], "truncated_rate": counts["truncated"] / len(rows),
        "status_counts": dict(counts), "verified_tokens": numeric_stats(lengths) if lengths else {},
        "verified_at_most_448_tokens": sum(n <= 448 for n in lengths),
    }


def deadline(_signal, _frame):
    raise TimeoutError()


def init_grader():
    install_latex_parser()
    signal.signal(signal.SIGALRM, deadline)


def grade_job(job):
    return verify_trace(*job)


def verify(args):
    plan = load_plan(args.selection / "plan.json")
    acceptance_cap = plan.get("acceptance_cap", CAP)
    if type(acceptance_cap) is not int or acceptance_cap < 1:
        raise ValueError("Acceptance cap must be a positive integer")
    prompts = {r["id"]: r for r in sealed_rows(args.selection, plan, "train-prompts.jsonl")}
    keys = {r["id"]: r for r in sealed_rows(args.selection, plan, "train-key.jsonl")}
    per_question = plan.get("generation_cap_by_id", {})
    if per_question and (per_question.keys() != prompts.keys() or any(
            type(n) is not int or not 1 <= n <= acceptance_cap for n in per_question.values())):
        raise ValueError("Per-question acceptance caps disagree with the selection")
    rows, shards = [], []
    for path in args.shards:
        rows.extend(read_jsonl(path))
        shards.append({**json.loads((path.parent / "shard-meta.json").read_text()), "raw_sha256": digest(path)})
    samples_per_question = plan["samples_per_question"]
    expected = {(qid, draw) for qid in prompts for draw in range(samples_per_question)}
    observed = {(row["id"], row["sample"]) for row in rows}
    if len(rows) != len(expected) or observed != expected or prompts.keys() != keys.keys():
        raise ValueError("Missing, duplicate, or mismatched rollout samples")

    jobs = [(row, prompts[row["id"]], keys[row["id"]], per_question.get(row["id"], acceptance_cap))
            for row in sorted(rows, key=lambda r: (r["id"], r["sample"]))]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_grader,
                             mp_context=multiprocessing.get_context("spawn")) as executor:
        judgments = []
        for index, judgment in enumerate(executor.map(grade_job, jobs, chunksize=12), 1):
            judgments.append(judgment)
            if index % 500 == 0 or index == len(jobs):
                print(f"Graded {index}/{len(jobs)} draws", flush=True)
    audit, kept, groups = [], defaultdict(list), defaultdict(list)
    for (row, prompt, key, _), (status, predicted, completion) in zip(jobs, judgments, strict=True):
        summary = {"id": row["id"], "sample": row["sample"], "category": prompt["category"],
                   "level": prompt["level"], "answer_type": prompt["answer_type"], "status": status,
                   "predicted_answer": predicted, "completion_tokens": row["completion_tokens"]}
        audit.append(summary)
        groups[row["id"]].append(summary)
        if completion:
            trace = {**prompt, **key, "sample": row["sample"], "completion": completion,
                     "completion_tokens": row["completion_tokens"], "verification": status}
            if origin := row.get("origin"):
                trace["origin"] = origin
            kept[row["id"]].append(trace)

    exported, agreement = [], []
    for qid, traces in groups.items():
        unique = {}
        for row in sorted(kept[qid], key=lambda r: (r["completion_tokens"], r["sample"])):
            unique.setdefault(row["completion"], row)
        for row in unique.values():
            exported.append({**row, "kept_for_question": len(unique),
                             "question_weight": round(1 / len(unique), 6)})
        if len(traces) >= 2 and all(row["status"].startswith("wrong_") for row in traces):
            values = [clean_answer(row["predicted_answer"]) for row in traces]
            if len(set(values)) == 1:
                agreement.append({"id": qid, "category": prompts[qid]["category"], "prediction": values[0],
                                  "reference": keys[qid]["answer"]})

    args.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.out / "audit.jsonl", audit)
    write_jsonl(args.out / "answer-verified.jsonl", exported)
    write_jsonl(args.out / "teacher-agreement-reference-review.jsonl", agreement)
    slices = defaultdict(list)
    for row in audit:
        slices[row["category"]].append(row)
        slices[f"{row['category']}/{row['level']}"].append(row)
    report = {
        "selection_sha256": digest(args.selection / "plan.json"), "shards": shards,
        "score_policy": {"float_relative_tolerance": RELATIVE_TOLERANCE,
                         "float_reference_rounding": "half the reference's last place for decimals with at least two significant digits",
                         "exact_conversion_tolerance": EXACT_CONVERSION_TOLERANCE,
                         "explicit_decimal_places": "half a unit in the last requested decimal place",
                         "units": "known dimensions; convert numeric values before comparing",
                         "symbolic": "bounded unified verifier for calculus and unitless physical expressions",
                         **({"completion_token_limit": acceptance_cap} if "acceptance_cap" in plan else {})},
        "overall": summarize(audit, samples_per_question),
        "slices": {name: summarize(sub, samples_per_question) for name, sub in sorted(slices.items())},
        "distinct_verified_traces": len(exported), "consensus_wrong_to_review": len(agreement),
        "sha256": {path.name: digest(path) for path in args.out.glob("*.jsonl")},
    }
    write_json(args.out / "report.json", report)
    print(json.dumps({name: {k: sub[k] for k in ("questions", "solved", "truncated")}
                      for name, sub in {"all": report["overall"], **report["slices"]}.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()

"""Build and verify registered-v2: unified open-ended math CoT (pilot / train / sealed test)."""

import argparse
import ast
import json
import math
import operator
import random
import re
import signal
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pyarrow as pa
import sympy.parsing.latex as sympy_latex
from adaptive29_data import ARCHIVE_SHA, QuestionFilter
from experiment import write_json
from teacher_rollouts import digest, numeric_stats, write_jsonl


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

MATH_SHA = "d9b88da85e6ffa3e1057ae675238d6e192574243bdc45ca7d00a1339fc4d0874"
GSM8K_TRAIN_SHA = "6146bca074f4c6c5e07de7e96cc968adab3833dbdafeda21830f27558eea3d9b"
GSM8K_TEST_SHA = "45965b000311d1550e5619b60b5bf31cf76edebfd8b8eddc62a876fbf8c9be95"
MATH_QA_URL = "https://math-qa.github.io/math-QA/data/MathQA.zip"
MATH_URL = "https://sail-moe.oss-cn-hangzhou.aliyuncs.com/open_data/math/MATH.zip"

INSTRUCTION = (
    "Solve the problem with a short derivation. End with one line that starts with ####, "
    "followed by the final number or mathematical expression. Place the derivation before that line."
)

OPTION = re.compile(r"(?:^|,)\s*([a-e])\s*\)\s*", re.IGNORECASE)
DIAGRAM = re.compile(r"\[asy\]|(?:figure|diagram)\s+(?:shown|below)|shown in the (?:figure|diagram)", re.I)
CHOICE_STEM = re.compile(r"\b(?:following|choices|options|which of the)\b", re.I)
NUMERIC = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[1-9]\d*)?\Z")
FINAL = re.compile(r"####[ \t]+([^\n]+)\Z")
CONTROLS = re.compile(r"</?think>|<\|[^\n>]+\|>", re.I)
BACKTRACK_RE = re.compile(
    r"\b(?:wait|alternatively|recheck|re-check|recalculate|let's check again|let me check again|"
    r"none of the options|doesn't match|let's rethink|let me rethink)\b",
    re.I,
)
PCT_QUESTION_RE = re.compile(r"%|percent|percentage|rate of", re.I)

CONVERSION_CONSTS = {
    "const_1000",
    "const_60",
    "const_3600",
    "const_1_6",
    "const_0_6",
    "const_0_2778",
    "const_0_3937",
    "const_2_54",
    "const_0_4535",
    "const_2_2046",
    "const_3_6",
}

UNIT_SYNONYMS = {
    "%": ("%", "percent", "percentage", "rate"),
    "rs": ("rs", "rupee", "rupees"),
    "$": ("$", "dollar", "dollars"),
    "km/hr": ("km/h", "km / h", "km/hr", "km / hr", "kmph", "kilometers per hour", "km per hour"),
    "m/s": ("m/s", "m / s", "meters per second", "metres per second", "mps"),
    "sec": ("sec", "second", "seconds"),
    "min": ("min", "minute", "minutes"),
    "hr": ("hr", "hrs", "hour", "hours"),
    "day": ("day", "days"),
    "yr": ("yr", "yrs", "year", "years"),
    "m": ("meter", "meters", "metre", "metres", " m ", " m.", " m?"),
    "cm": ("cm", "centimeter", "centimeters", "centimetre"),
    "km": ("km", "kilometer", "kilometers", "kilometre"),
    "kg": ("kg", "kilogram", "kilograms"),
    "g": ("gram", "grams", " gm"),
    "l": ("liter", "liters", "litre", "litres"),
    "deg": ("degree", "degrees", "angle"),
}


_LATEX_BACKEND: str | None = None
_LATEX_FRAC_INT = re.compile(r"([+-]?)\s*\\(?:d|t)?frac\s*\{\s*([+-]?\d+)\s*\}\s*\{\s*([+-]?[1-9]\d*)\s*\}\Z")


def _strip_thousands_and_spacing(text: str) -> str:
    prev = None
    s = text
    while prev != s:
        prev = s
        s = re.sub(r"(?<=\d)(?:,\s*\\!|\{,\}|\\,)(?=\d{3}(?!\d))", "", s)
    s = s.replace("\\!", "").replace("\\;", "").replace("\\:", "")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s.strip()):
        s = s.replace(",", "")
    return s


def install_latex_parser():
    global _LATEX_BACKEND
    if _LATEX_BACKEND is not None:
        return _LATEX_BACKEND
    try:
        sympy_latex.parse_latex(r"\frac{1}{2}", strict=True)
        _LATEX_BACKEND = "antlr"
        return _LATEX_BACKEND
    except ImportError:
        from lark.exceptions import LarkError
        from sympy.parsing.latex import LaTeXParsingError

        orig_parse = sympy_latex.parse_latex

        def _parse_with_lark(s, strict=True, **kwargs):
            spaced = re.sub(r"(\d)(\\[a-zA-Z])", r"\1 \2", s)
            try:
                return orig_parse(spaced, backend="lark")
            except LarkError as exc:
                raise LaTeXParsingError(str(exc)) from exc

        sympy_latex.parse_latex = _parse_with_lark
        _LATEX_BACKEND = "lark"
        return _LATEX_BACKEND


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def numeric_value(text):
    text = _strip_thousands_and_spacing(text.strip()).replace("−", "-")
    m_frac = _LATEX_FRAC_INT.fullmatch(text)
    if m_frac:
        sign = -1 if m_frac.group(1) == "-" else 1
        return sign * Fraction(int(m_frac.group(2)), int(m_frac.group(3)))
    text = text.replace(" ", "")
    if not NUMERIC.fullmatch(text) or len(text) > 64:
        return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None


def clean_num_str(frac_or_raw):
    s = str(frac_or_raw).strip().replace(" ", "").replace(",", "")
    f = Fraction(s)
    if f.denominator == 1:
        return str(f.numerator)
    # Preserve clean finite decimal if raw was decimal, else fraction
    if "." in s:
        return s.rstrip("0").rstrip(".") if "." in s else s
    return f"{f.numerator}/{f.denominator}"


def parse_mathqa_option(raw_opt):
    """Return (clean_number_str, Fraction_val, canonical_unit_or_None) or (None, None, None)."""
    s = unicodedata.normalize("NFKC", raw_opt).strip()
    val = numeric_value(s)
    if val is not None:
        return clean_num_str(s), val, None

    # Prefix currency: rs . 400, rs 400, $ 25
    m_pre = re.fullmatch(r"(rs\.?|rupees?|\$)\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", s, re.I)
    if m_pre:
        u_raw, n_raw = m_pre.group(1).lower(), m_pre.group(2)
        v = numeric_value(n_raw)
        if v is not None:
            unit = "$" if u_raw == "$" else "rs"
            return clean_num_str(n_raw), v, unit

    # Suffix unit: 30 seconds, 45 km / hr, 25 %, 120 m^2, etc.
    m_suf = re.fullmatch(
        r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*/\s*[1-9]\d*)?)\s*([a-zA-Z%/.\s^23°]+)",
        s,
    )
    if m_suf:
        n_raw, u_raw = m_suf.group(1), " ".join(m_suf.group(2).lower().replace(".", " ").split())
        v = numeric_value(n_raw)
        if v is None:
            return None, None, None
        u_map = {
            "%": "%",
            "percent": "%",
            "rs": "rs",
            "km / hr": "km/hr",
            "km/hr": "km/hr",
            "km / h": "km/hr",
            "km/h": "km/hr",
            "kmph": "km/hr",
            "m / s": "m/s",
            "m/s": "m/s",
            "mps": "m/s",
            "sec": "sec",
            "secs": "sec",
            "second": "sec",
            "seconds": "sec",
            "min": "min",
            "mins": "min",
            "minute": "min",
            "minutes": "min",
            "hr": "hr",
            "hrs": "hr",
            "hour": "hr",
            "hours": "hr",
            "day": "day",
            "days": "day",
            "year": "yr",
            "years": "yr",
            "yr": "yr",
            "yrs": "yr",
            "m": "m",
            "meter": "m",
            "meters": "m",
            "metre": "m",
            "metres": "m",
            "m ^ 2": "m",
            "m2": "m",
            "sq m": "m",
            "cm": "cm",
            "cm ^ 2": "cm",
            "cm2": "cm",
            "sq cm": "cm",
            "cm ^ 3": "cm",
            "km": "km",
            "kg": "kg",
            "kgs": "kg",
            "g": "g",
            "gm": "g",
            "gms": "g",
            "grams": "g",
            "l": "l",
            "liter": "l",
            "liters": "l",
            "litre": "l",
            "litres": "l",
            "degree": "deg",
            "degrees": "deg",
            "deg": "deg",
        }
        if u_raw in u_map:
            return clean_num_str(n_raw), v, u_map[u_raw]
    return None, None, None


MATHQA_FUNCS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / b,
    "power": lambda a, b: a**b if abs(b) <= 64 else (_ for _ in ()).throw(ValueError("exp")),
    "sqrt": lambda a: math.sqrt(a) if a >= 0 else (_ for _ in ()).throw(ValueError("neg sqrt")),
    "negate": lambda a: -a,
    "inverse": lambda a: 1.0 / a,
    "reminder": lambda a, b: a % b,
    "floor": lambda a: float(math.floor(a)),
    "round": lambda a, b=0: round(a, int(b)),
    "max": max,
    "min": min,
    "gcd": lambda a, b: float(math.gcd(int(round(a)), int(round(b)))),
    "lcm": lambda a, b: float(math.lcm(int(round(a)), int(round(b)))),
    "factorial": lambda a: float(math.factorial(int(round(a)))) if 0 <= a <= 20 else (_ for _ in ()).throw(ValueError()),
    "combination": lambda n, k: float(math.comb(int(round(n)), int(round(k)))) if 0 <= k <= n <= 100 else (_ for _ in ()).throw(ValueError()),
    "permutation": lambda n, k: float(math.perm(int(round(n)), int(round(k)))) if 0 <= k <= n <= 100 else (_ for _ in ()).throw(ValueError()),
    "percent": lambda a, b: (a / 100.0) * b,
    "to_percent": lambda a: a * 100.0,
    "from_percent": lambda a: a / 100.0,
    "p_after_gain": lambda p, g: p * (1.0 + g / 100.0),
    "p_after_loss": lambda p, l: p * (1.0 - l / 100.0),
    "price_after_gain": lambda p, g: p * (1.0 + g / 100.0),
    "price_after_loss": lambda p, l: p * (1.0 - l / 100.0),
    "gain_percent": lambda g, c: (g / c) * 100.0,
    "loss_percent": lambda l, c: (l / c) * 100.0,
    "negate_percent": lambda p: 100.0 - p,
    "original_price_before_gain": lambda sp, g: sp / (1.0 + g / 100.0),
    "original_price_before_loss": lambda sp, l: sp / (1.0 - l / 100.0),
    "speed": lambda d, t: d / t,
    "combined_work": lambda a, b: 1.0 / (1.0 / a + 1.0 / b),
    "find_work": lambda t: 1.0 / t,
    "speed_in_still_water": lambda d, u: 0.5 * (d + u),
    "stream_speed": lambda d, u: 0.5 * (d - u),
    "rectangle_area": lambda l, w: l * w,
    "rectangle_perimeter": lambda l, w: 2.0 * (l + w),
    "square_area": lambda s: s * s,
    "square_perimeter": lambda s: 4.0 * s,
    "square_edge_by_area": lambda a: math.sqrt(a),
    "square_edge_by_perimeter": lambda p: p / 4.0,
    "triangle_area": lambda b, h: 0.5 * b * h,
    "triangle_perimeter": lambda a, b, c: a + b + c,
    "rhombus_area": lambda d1, d2: 0.5 * d1 * d2,
    "rhombus_perimeter": lambda s: 4.0 * s,
    "trapezium_area": lambda h, a, b: 0.5 * h * (a + b),
    "circle_area": lambda r: math.pi * r * r,
    "circumface": lambda r: 2.0 * math.pi * r,
    "volume_cube": lambda s: s**3,
    "surface_cube": lambda s: 6.0 * s * s,
    "cube_edge_by_volume": lambda v: v ** (1.0 / 3.0),
    "volume_rectangular_prism": lambda l, w, h: l * w * h,
    "surface_rectangular_prism": lambda l, w, h: 2.0 * (l * w + w * h + l * h),
    "volume_cylinder": lambda r, h: math.pi * r * r * h,
    "surface_cylinder": lambda r, h: 2.0 * math.pi * r * (r + h),
    "volume_cone": lambda r, h: (1.0 / 3.0) * math.pi * r * r * h,
    "volume_sphere": lambda r: (4.0 / 3.0) * math.pi * (r**3),
    "surface_sphere": lambda r: 4.0 * math.pi * r * r,
    "diagonal": lambda l, w: math.hypot(l, w),
    "side_by_diagonal": lambda d: d / math.sqrt(2.0),
    "sum_consecutive_number": lambda a, b: 0.5 * (a + b) * (b - a + 1.0),
}


def eval_mathqa_formula(formula):
    used_consts = set()
    norm_f = re.sub(r"\bconst_(\d+)\.(\d+)\b", r"const_\1_\2", formula.strip(), flags=re.I)

    def visit(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            low = node.id.lower()
            used_consts.add(low)
            if low == "const_pi":
                return math.pi
            if low == "const_deg_to_rad":
                return math.pi / 180.0
            m = re.fullmatch(r"const_(\d+)(?:_(\d+))?", low)
            if m:
                s = m.group(1) + ("." + m.group(2) if m.group(2) else "")
                return float(s)
            raise ValueError(f"unknown symbol {node.id}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in MATHQA_FUNCS
            and not node.keywords
        ):
            args = [visit(a) for a in node.args]
            return float(MATHQA_FUNCS[node.func.id](*args))
        raise ValueError("unsupported")

    val = visit(ast.parse(norm_f, mode="eval").body)
    if not math.isfinite(val):
        raise ValueError("non-finite")
    return val, used_consts


def unit_mentioned_in_question(unit, question):
    if unit is None:
        return True
    for tok in UNIT_SYNONYMS.get(unit, (unit,)):
        pat = tok.strip()
        if not pat:
            continue
        if pat[0].isalpha() or pat[-1].isalpha():
            if re.search(rf"(?<![a-zA-Z]){re.escape(pat)}(?![a-zA-Z])", question, flags=re.I):
                return True
        elif pat in question.lower():
            return True
    return False


def has_unstated_conversion(used_consts, question):
    conv = used_consts & CONVERSION_CONSTS
    if not conv:
        return False
    q_low = question.lower()
    # Allow time/speed/metric conversion ONLY if explicit target unit phrase appears in question
    explicit_target = re.search(
        r"\b(?:in\s+(?:km\s*/?\s*hr?|kmph|m\s*/?\s*s|meters?\s+per\s+second|seconds?|minutes?|hours?|cm|meters?|km|grams?|kg)|"
        r"how\s+many\s+(?:seconds?|minutes?|hours?|meters?|cm|km|grams?|kg))\b",
        q_low,
    )
    return explicit_target is None


def mathqa_open_example(row, split, index, *, strict_eval_unit_safety):
    question = str(row["Problem"]).strip()
    if CHOICE_STEM.search(question):
        return None, "references_choices"
    options = str(row["options"]).strip()
    labels = list(OPTION.finditer(options))
    if [m[1].lower() for m in labels] != list("abcde"):
        return None, "malformed_options"
    values = [
        options[label.end() : labels[i + 1].start() if i < 4 else len(options)].strip()
        for i, label in enumerate(labels)
    ]
    correct = str(row["correct"]).strip().upper()
    if correct not in tuple("ABCDE") or not all(values) or len({normalize(x) for x in values}) != 5:
        return None, "invalid_choice_key"

    parsed_opts = [parse_mathqa_option(x) for x in values]
    gold_str, gold_frac, gold_unit = parsed_opts[ord(correct) - ord("A")]
    if gold_str is None or gold_frac is None:
        return None, "non_numeric_gold_option"
    same_val = sum(1 for _, f, _ in parsed_opts if f is not None and f == gold_frac)
    if same_val != 1:
        return None, "ambiguous_numeric_choices"

    formula_ok = False
    used_consts = set()
    try:
        fval, used_consts = eval_mathqa_formula(str(row.get("annotated_formula", "")))
        gfloat = float(gold_frac)
        tol = 1e-2 * max(1.0, abs(gfloat))
        if abs(fval - gfloat) > tol:
            return None, "formula_disagrees_with_key"
        # Tight match required to claim program verification
        if abs(fval - gfloat) <= 1e-3 * max(1.0, abs(gfloat)):
            formula_ok = True
    except Exception:
        formula_ok = False

    if strict_eval_unit_safety:
        if not formula_ok:
            return None, "program_unverified_for_eval"
        if not re.search(r"\d", question):
            return None, "numberless_or_constant_only_stem"
        if not unit_mentioned_in_question(gold_unit, question):
            return None, "unit_missing_in_question"
        if has_unstated_conversion(used_consts, question):
            return None, "unstated_unit_conversion"

    ans = gold_str + ("%" if gold_unit == "%" else "")
    return {
        "id": f"mathqa:{split}:{index}",
        "dataset": "mathqa",
        "source_split": split,
        "category": str(row["category"]).strip().lower(),
        "question": question,
        "answer": ans,
        "reference_check": "program" if formula_ok else "numeric_choice_key",
    }, None


def last_boxed(solution):
    boxes = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", solution))
    if boxes:
        start = boxes[-1].end()
        depth = 1
        for index in range(start, len(solution)):
            bs = 0
            while index - 1 - bs >= start and solution[index - 1 - bs] == "\\":
                bs += 1
            if bs % 2 == 1:
                continue
            depth += (solution[index] == "{") - (solution[index] == "}")
            if depth == 0:
                return solution[start:index].strip(), solution[: boxes[-1].start()].strip()
    return "", ""


def math_open_example(row, split, category, basename):
    if row["level"] not in ("Level 1", "Level 2", "Level 3", "Level 4"):
        return None, "outside_levels_1_to_4"
    question = row["problem"].strip()
    if DIAGRAM.search(question):
        return None, "diagram_reference"
    answer, _ = last_boxed(row["solution"])
    if not answer:
        return None, "missing_boxed_key"
    return {
        "id": f"math:{split}:{category}:{basename}",
        "dataset": "math",
        "source_split": split,
        "category": category,
        "level": row["level"],
        "question": question,
        "answer": answer,
        "reference_check": "boxed_key",
    }, None


def read_arrow_rows(path):
    with pa.memory_map(str(path), "r") as source:
        return pa.ipc.open_stream(source).read_all().to_pylist()


def gsm8k_open_example(row, split, index, reserved_263_set=None):
    question = str(row["question"]).strip()
    if "####" not in str(row["answer"]):
        return None, "missing_final_marker"
    raw_ans = str(row["answer"]).rsplit("####", 1)[1].strip().replace(",", "")
    val = numeric_value(raw_ans)
    if val is None:
        return None, "non_numeric_gold"
    ex = {
        "id": f"gsm8k:{split}:{index}",
        "dataset": "gsm8k",
        "source_split": split,
        "category": "arithmetic_word",
        "source_index": index,
        "question": question,
        "answer": clean_num_str(raw_ans),
        "reference_check": "gsm8k_key",
    }
    if reserved_263_set is not None:
        ex["qwen_reserved_263"] = index in reserved_263_set
    return ex, None


def sanitize_inline_breaks(text):
    return re.sub(r"[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]", " ", text)


def make_prompt(example, partition):
    q = sanitize_inline_breaks(example["question"])
    content = f"{INSTRUCTION}\n\nQuestion: {q}"
    keep = ("id", "dataset", "source_split", "category", "level", "source_index", "qwen_reserved_263")
    return {
        **{k: example[k] for k in keep if k in example},
        "partition": partition,
        "messages": [{"role": "user", "content": content}],
        "student_prompt": content + "\nSolution:",
    }


def keyed(example):
    keep = ("id", "answer", "reference_check", "source_index", "qwen_reserved_263")
    out = {k: example[k] for k in keep if k in example}
    out["answer"] = sanitize_inline_breaks(str(out["answer"]))
    return out


def dedup_exact(rows, excluded, counter):
    seen = set(excluded)
    out = []
    for r in rows:
        k = normalize(r["question"])
        if not k or k in seen:
            counter["exact_stem_overlap"] += 1
            continue
        seen.add(k)
        out.append(r)
    return out


def strip_math_units_and_formatting(text, *, strip_pct):
    s = unicodedata.normalize("NFKC", text).strip()
    s = s.strip("$").strip().removesuffix(".").strip()
    if s.startswith("\\$"):
        s = s[2:].strip()
    if s.startswith(("\\boxed", "\\fbox")):
        inner, prefix = last_boxed(s)
        if inner and not prefix:
            s = inner.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("−", "-")
    s = _strip_thousands_and_spacing(s)
    # Unwrap standalone \text{...} / \mathrm{...} / \mbox{...} / \textbf{...} answers (e.g. \text{odd}, \text{(C)})
    m_standalone_txt = re.fullmatch(r"\\(?:text|mathrm|mbox|textbf)\s*\{([^{}]+)\}", s)
    if m_standalone_txt:
        s = m_standalone_txt.group(1).strip()
    elif not s.startswith(("\\text", "\\mathrm", "\\mbox", "\\textbf")):
        # Strip trailing \text{...} unit annotations when preceded by a value/symbol/delimiter (e.g. 99\pi \text{ square inches})
        s = re.sub(
            r"(?<=[0-9A-Za-z\}\)])\s*(?:\\\s*)?\\(?:text|mathrm|mbox|textbf)\s*\{[^{}\d]*\}\s*(?:\^[0-9]+)?\s*\Z",
            "",
            s,
        )
    # Strip trailing plain unit words after a number/expression (e.g. '20 miles', '80 cents', '99\pi square inches')
    s = re.sub(
        r"(?:(?<=[\d\}\)])|(?<=\\pi))\s+(?:miles?|inches|inch|feet|foot|ft|yards?|meters?|metres?|cm|mm|km|"
        r"seconds?|sec|minutes?|min|hours?|hrs?|days?|years?|cents?|dollars?|usd|pounds?|lbs?|kg|grams?|"
        r"liters?|litres?|units?|(?:square|cubic)\s+(?:inches|inch|feet|foot|ft|yards?|meters?|metres?|cm|mm|km|miles?|units?)|"
        r"degrees?|rupees?|rs\.?)\s*\Z",
        "",
        s,
        flags=re.I,
    )
    # Strip trailing degree symbol
    s = re.sub(r"(?:\^\{\\circ\}|\^\\circ|\\circ|°)\s*\Z", "", s)
    if strip_pct:
        s = re.sub(r"(?:\\%|%)\s*\Z", "", s)
    s = s.strip().strip("$").strip()
    s = _strip_thousands_and_spacing(s)
    # Canonicalize single-token LaTeX \sqrt5 -> \sqrt{5}, \frac12 -> \frac{1}{2}
    s = re.sub(r"\\sqrt\s*([0-9A-Za-z])(?![0-9A-Za-z{])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9A-Za-z])\s*([0-9A-Za-z])(?![0-9A-Za-z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*(\{[^{}]+\})\s*([0-9A-Za-z])(?![0-9A-Za-z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\frac\s*([0-9A-Za-z])\s*(\{[^{}]+\})", r"\\frac{\1}\2", s)
    return re.sub(r"\s+", "", s)


def verify_math(pred, gold, question=""):
    from sympy import cancel, simplify
    from sympy.parsing.latex import LaTeXParsingError

    gold_has_pct = ("%" in gold)
    asks_pct = bool(PCT_QUESTION_RE.search(question))
    a = strip_math_units_and_formatting(pred, strip_pct=(gold_has_pct or asks_pct))
    b = strip_math_units_and_formatting(gold, strip_pct=gold_has_pct)
    if not a or not b:
        return False
    if a == b or (re.fullmatch(r"[A-Za-z]{2,}", a) and a.casefold() == b.casefold()):
        return True
    sa, sb = numeric_value(a), numeric_value(b)
    if sa is not None and sb is not None:
        return sa == sb
    if any(len(s) > 120 or re.search(r"\^\s*\{?\d{5,}|[,=<>]|\\(?:begin|end)", s) for s in (a, b)):
        return None
    try:
        pa_expr, pb_expr = (sympy_latex.parse_latex(s, strict=True) for s in (a, b))
        if pa_expr.is_finite is False or pb_expr.is_finite is False:
            return None
        if pa_expr == pb_expr:
            return True
        if max(pa_expr.count_ops(), pb_expr.count_ops()) > 36:
            return None
        diff = cancel(pa_expr - pb_expr)
        if diff.is_zero:
            return True
        simp = simplify(pa_expr - pb_expr)
        if simp == 0 or getattr(simp, "is_zero", False):
            return True
        return False if not (pa_expr.free_symbols ^ pb_expr.free_symbols) else False
    except (LaTeXParsingError, ValueError, TypeError, AttributeError, OverflowError, NotImplementedError):
        return None


def verify_unified_eval_answer(pred, gold, question=""):
    """Unified train-eval verifier covering v2 SymPy/Fraction + v3 tuples/sets/bases + 4B canonical equivalences."""
    res = verify_math(pred, gold, question=question)
    if res is True:
        return True
    from qwen_math_cot_v3 import verify_answer
    from qwen_4b_onpolicy_rollout import verify_equiv_rescue

    res_v3 = verify_answer(pred, gold, question, strict=False)
    if res_v3 is True:
        return True
    ok_rescue, _ = verify_equiv_rescue(pred, gold, question)
    if ok_rescue:
        return True
    if res is False or res_v3 is False:
        return False
    return None


def prepare(args):
    if (
        digest(args.mathqa) != ARCHIVE_SHA
        or digest(args.math) != MATH_SHA
        or digest(args.gsm8k_train) != GSM8K_TRAIN_SHA
        or digest(args.gsm8k_test) != GSM8K_TEST_SHA
    ):
        raise ValueError("One or more source dataset archives differ from registered SHA256")

    with ZipFile(args.mathqa) as z:
        qa = {s: json.loads(z.read(f"{s}.json")) for s in ("train", "dev", "test")}
    math_splits = defaultdict(list)
    with ZipFile(args.math) as z:
        for name in sorted(z.namelist()):
            p = PurePosixPath(name)
            if len(p.parts) == 4 and p.parts[0] == "MATH" and p.suffix == ".json":
                _, split, cat, _ = p.parts
                math_splits[split].append((cat, p.stem, json.loads(z.read(name))))

    gsm_train_raw = read_arrow_rows(args.gsm8k_train)
    gsm_test_raw = read_arrow_rows(args.gsm8k_test)

    reserved_263 = set()
    if args.qwen_component_design and args.qwen_component_design.is_file():
        comp = json.loads(args.qwen_component_design.read_text())
        reserved_263 = {int(r["id"]) for r in comp.get("component-test", [])}
        if len(reserved_263) != 263:
            raise ValueError(f"Expected 263 reserved GSM8K test IDs, got {len(reserved_263)}")

    rejects = defaultdict(Counter)

    # 1. Build sealed TEST partition first
    test_math = []
    for cat, stem, row in math_splits["test"]:
        ex, reason = math_open_example(row, "test", cat, stem)
        if ex is None:
            rejects["math_test"][reason] += 1
        else:
            test_math.append(ex)

    test_mathqa = []
    for idx, row in enumerate(qa["test"]):
        ex, reason = mathqa_open_example(row, "test", idx, strict_eval_unit_safety=True)
        if ex is None:
            rejects["mathqa_test"][reason] += 1
        else:
            test_mathqa.append(ex)

    test_gsm8k = []
    for idx, row in enumerate(gsm_test_raw):
        ex, reason = gsm8k_open_example(row, "test", idx, reserved_263_set=reserved_263)
        if ex is None:
            rejects["gsm8k_test"][reason] += 1
        else:
            test_gsm8k.append(ex)

    test_rows = dedup_exact(test_math + test_mathqa + test_gsm8k, set(), rejects["test_dedup"])

    # Global sealed stems: ALL raw test + dev stems across datasets so zero leakage can occur
    all_raw_eval_stems = (
        {normalize(r["Problem"]) for r in (*qa["test"], *qa["dev"])}
        | {normalize(r["problem"]) for _, _, r in math_splits["test"]}
        | {normalize(r["question"]) for r in gsm_test_raw}
    )

    # 2. Build PILOT (400 items: exact 200 v1 MATH/train items + 200 unit-safe open-ended MathQA/dev items)
    v1_pilot_math_ids = set()
    if args.v1_pilot and args.v1_pilot.is_file():
        for r in read_jsonl(args.v1_pilot):
            if r["dataset"] == "math":
                v1_pilot_math_ids.add(r["id"])

    math_train_all = []
    for cat, stem, row in math_splits["train"]:
        ex, reason = math_open_example(row, "train", cat, stem)
        if ex is None:
            rejects["math_train"][reason] += 1
        else:
            math_train_all.append(ex)

    rng = random.Random(args.seed)
    if len(v1_pilot_math_ids) == 200:
        pilot_math = [r for r in math_train_all if r["id"] in v1_pilot_math_ids]
        if len(pilot_math) != 200:
            raise ValueError("Could not match all 200 v1 MATH pilot IDs")
    else:
        l13 = [r for r in math_train_all if r["level"] in ("Level 1", "Level 2", "Level 3")]
        pilot_math = (
            rng.sample([r for r in l13 if r["category"] == "geometry"], 60)
            + rng.sample([r for r in l13 if r["category"] == "algebra"], 140)
        )

    qa_dev_clean = []
    for idx, row in enumerate(qa["dev"]):
        ex, reason = mathqa_open_example(row, "dev", idx, strict_eval_unit_safety=True)
        if ex is None:
            rejects["mathqa_dev"][reason] += 1
        else:
            qa_dev_clean.append(ex)
    qa_dev_clean = dedup_exact(
        qa_dev_clean,
        {normalize(r["Problem"]) for r in qa["test"]} | {normalize(r["question"]) for r in test_rows},
        rejects["mathqa_dev"],
    )
    dev_geo = [r for r in qa_dev_clean if r["category"] == "geometry"]
    dev_non_geo = [r for r in qa_dev_clean if r["category"] != "geometry"]
    n_geo = min(100, len(dev_geo))
    pilot_mathqa = rng.sample(dev_geo, n_geo) + rng.sample(dev_non_geo, 200 - n_geo)

    pilot_rows = pilot_math + pilot_mathqa
    rng.shuffle(pilot_rows)
    if len(pilot_rows) != 400:
        raise ValueError(f"Expected 400 pilot items, got {len(pilot_rows)}")

    # 3. Build TRAIN pool (~20,000 items, strictly disjoint from all eval stems + pilot stems + MathQA dev/test 4-gram templates)
    forbidden_stems = all_raw_eval_stems | {normalize(r["question"]) for r in pilot_rows}
    pilot_id_set = {r["id"] for r in pilot_rows}

    qf_eval = QuestionFilter()
    for r in (*qa["test"], *qa["dev"]):
        qf_eval.add(r["Problem"], check=False)

    def passes_eval_template_guard(question):
        words = re.findall(r"[a-z]+|#", re.sub(r"\d+(?:[.,]\d+)*", "#", question.lower()))
        grams = set(zip(words, words[1:], words[2:], words[3:]))
        if not grams:
            return False
        counts = Counter(i for g in grams for i in qf_eval.index[g])
        return not any(ov >= 0.60 * (len(grams) + len(qf_eval.grams[i]) - ov) for i, ov in counts.items())

    train_math = [r for r in math_train_all if r["id"] not in pilot_id_set]
    train_math = dedup_exact(train_math, forbidden_stems, rejects["train_math_dedup"])

    train_mathqa = []
    for idx, row in enumerate(qa["train"]):
        ex, reason = mathqa_open_example(row, "train", idx, strict_eval_unit_safety=False)
        if ex is None:
            rejects["mathqa_train"][reason] += 1
        elif not passes_eval_template_guard(ex["question"]):
            rejects["mathqa_train"]["eval_template_overlap"] += 1
        else:
            train_mathqa.append(ex)
    train_mathqa = dedup_exact(
        train_mathqa,
        forbidden_stems | {normalize(r["question"]) for r in train_math},
        rejects["train_mathqa_dedup"],
    )

    train_gsm8k = []
    for idx, row in enumerate(gsm_train_raw):
        ex, reason = gsm8k_open_example(row, "train", idx)
        if ex is None:
            rejects["gsm8k_train"][reason] += 1
        else:
            train_gsm8k.append(ex)
    train_gsm8k = dedup_exact(
        train_gsm8k,
        forbidden_stems | {normalize(r["question"]) for r in train_math + train_mathqa},
        rejects["train_gsm8k_dedup"],
    )

    train_rows = train_math + train_mathqa + train_gsm8k
    rng.shuffle(train_rows)

    all_ids = [r["id"] for r in pilot_rows + train_rows + test_rows]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Duplicate question IDs across partitions")

    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for partition, group in (("pilot", pilot_rows), ("train", train_rows), ("test", test_rows)):
        for suffix, records in (
            ("prompts", [make_prompt(r, partition) for r in group]),
            ("key", [keyed(r) for r in group]),
        ):
            path = args.out / f"{partition}-{suffix}.jsonl"
            write_jsonl(path, records)
            files[path.name] = digest(path)

    def summarize_part(rows):
        return {
            "count": len(rows),
            "by_dataset": dict(Counter(r["dataset"] for r in rows)),
            "by_category": dict(Counter(f"{r['dataset']}/{r['category']}" for r in rows)),
            "by_level": dict(Counter(f"{r['dataset']}/{r['level']}" for r in rows if "level" in r)),
            "reference_checks": dict(Counter(r["reference_check"] for r in rows)),
        }

    plan = {
        "version": "registered-v2",
        "format": "unified_open_ended_no_options",
        "seed": args.seed,
        "teacher_response_limit_tokens": 384,
        "sft_context_tokens": 1024,
        "samples_per_question": 4,
        "sources": {
            "mathqa": {"url": MATH_QA_URL, "sha256": ARCHIVE_SHA, "path": str(args.mathqa.resolve())},
            "math": {"url": MATH_URL, "sha256": MATH_SHA, "path": str(args.math.resolve())},
            "gsm8k_train": {"sha256": GSM8K_TRAIN_SHA, "path": str(args.gsm8k_train.resolve())},
            "gsm8k_test": {"sha256": GSM8K_TEST_SHA, "path": str(args.gsm8k_test.resolve())},
        },
        "gsm8k_qwen_reserved_263_count": sum(bool(r.get("qwen_reserved_263")) for r in test_rows),
        "pilot": summarize_part(pilot_rows),
        "train": summarize_part(train_rows),
        "test_sealed": summarize_part(test_rows),
        "exclusions": {k: dict(v) for k, v in rejects.items()},
        "sha256": files,
    }
    write_json(args.out / "plan.json", plan)
    print(json.dumps({k: plan[k] for k in ("pilot", "train", "test_sealed", "gsm8k_qwen_reserved_263_count")}, indent=2))


def verify_completions(args):
    backend = install_latex_parser()
    plan = json.loads((args.data / "plan.json").read_text())
    prompt_file = args.data / f"{args.partition}-prompts.jsonl"
    key_file = args.data / f"{args.partition}-key.jsonl"
    if any(digest(p) != plan["sha256"][p.name] for p in (prompt_file, key_file)):
        raise ValueError("Prompt or answer key SHA256 differs from sealed plan.json")

    prompts = {r["id"]: r for r in read_jsonl(prompt_file)}
    keys = {r["id"]: r for r in read_jsonl(key_file)}
    rows = sorted(read_jsonl(args.raw), key=lambda r: (r["id"], r.get("sample", 0)))

    groups, lengths = defaultdict(Counter), defaultdict(list)
    accepted, audit, seen, solutions = [], [], set(), set()

    def deadline(_signum, _frame):
        raise TimeoutError

    old_handler = signal.signal(signal.SIGALRM, deadline)
    try:
        for row in rows:
            identifier, sample = row["id"], row.get("sample", 0)
            if identifier not in prompts or (identifier, sample) in seen:
                raise ValueError(f"Unknown or repeated completion {identifier} / {sample}")
            seen.add((identifier, sample))
            prompt, gold = prompts[identifier], keys[identifier]["answer"]
            q_text = prompt["messages"][0]["content"]
            finish = row.get("finish_reason")
            body, _, last = row["text"].strip().rpartition("\n")
            match = FINAL.fullmatch(last.strip())
            result = None

            if finish == "length":
                status = "truncated"
            elif finish not in ("eos", "stop"):
                status = "incomplete"
            elif CONTROLS.search(row["text"]):
                status = "chat_control_in_completion"
            elif not match or not body.strip() or "####" in body:
                status = "invalid_final_line"
            elif args.filter_backtracking and BACKTRACK_RE.search(body):
                status = "backtracking_filtered"
            else:
                result = match[1].strip()
                signal.alarm(2)
                try:
                    correct = verify_unified_eval_answer(result, gold, question=q_text)
                except TimeoutError:
                    correct = None
                finally:
                    signal.alarm(0)
                signature = (identifier, normalize(row["text"]))
                if correct is None:
                    status = "review_final_answer"
                elif not correct:
                    status = "wrong_answer"
                elif signature in solutions:
                    status = "duplicate_correct_trace"
                else:
                    solutions.add(signature)
                    status = "answer_verified"
                    accepted.append(
                        {
                            **prompt,
                            "sample": sample,
                            "completion": body.rstrip() + "\n#### " + result,
                            "completion_tokens": row.get("completion_tokens"),
                            "reference_check": keys[identifier]["reference_check"],
                        }
                    )
            slice_keys = ["all", prompt["dataset"], f"{prompt['dataset']}/{prompt['category']}"]
            if "level" in prompt:
                slice_keys.append(f"{prompt['dataset']}/{prompt['level']}")
            for group in slice_keys:
                groups[group][status] += 1
                if isinstance(row.get("completion_tokens"), int):
                    lengths[group].append(row["completion_tokens"])
            audit.append({"id": identifier, "sample": sample, "status": status, "final_answer": result})
    finally:
        signal.signal(signal.SIGALRM, old_handler)

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "audit.jsonl", audit)
    write_jsonl(args.out / "answer-verified.jsonl", accepted)
    summary = {
        group: {"counts": dict(values), "completion_tokens": numeric_stats(lengths[group])}
        for group, values in groups.items()
    }
    write_json(
        args.out / "summary.json",
        {
            "partition": args.partition,
            "latex_backend": backend,
            "filter_backtracking": bool(args.filter_backtracking),
            "input_sha256": digest(args.raw),
            "summary": summary,
        },
    )
    print(json.dumps(summary.get("all", {}), indent=2), flush=True)


def build_sft_splits(args):
    """Select shortest 1-2 verified traces per question, split 300 stratified sub-val questions, assign equal per-question weights."""
    verified = read_jsonl(args.verified)
    by_qid = defaultdict(list)
    for r in verified:
        by_qid[r["id"]].append(r)

    rng = random.Random(args.seed)
    by_stratum = defaultdict(list)
    for qid, traces in sorted(by_qid.items()):
        r0 = traces[0]
        stratum = f"{r0['dataset']}/{r0.get('level', r0['category'])}"
        by_stratum[stratum].append(qid)

    total_solved = len(by_qid)
    if total_solved <= args.subval_questions:
        raise ValueError("Too few solved questions to carve out sub-val")

    # Proportional stratified allocation of 300 sub-val questions
    subval_qids = set()
    quotas = {}
    remainders = []
    for stratum, qids in sorted(by_stratum.items()):
        exact = len(qids) * args.subval_questions / total_solved
        base = int(math.floor(exact))
        quotas[stratum] = base
        remainders.append((exact - base, stratum))
    rem_needed = args.subval_questions - sum(quotas.values())
    for _, stratum in sorted(remainders, reverse=True)[:rem_needed]:
        quotas[stratum] += 1
    for stratum, qids in sorted(by_stratum.items()):
        pool = list(qids)
        rng.shuffle(pool)
        subval_qids.update(pool[: quotas[stratum]])

    train_records = []
    subval_records = []
    for qid, traces in sorted(by_qid.items()):
        traces_sorted = sorted(traces, key=lambda x: (x.get("completion_tokens") or len(x["completion"]), x["sample"]))
        kept = traces_sorted[: args.max_traces_per_question]
        weight = round(1.0 / len(kept), 6)
        enriched = [{**t, "question_weight": weight, "kept_for_question": len(kept)} for t in kept]
        if qid in subval_qids:
            # Keep shortest single canonical trace on sub-val for deterministic loss/router fitting
            subval_records.append({**kept[0], "question_weight": 1.0, "kept_for_question": 1})
        else:
            train_records.extend(enriched)

    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train-sft-top2.jsonl", train_records)
    write_jsonl(args.out / "subval-300.jsonl", subval_records)
    meta = {
        "seed": args.seed,
        "total_solved_questions": total_solved,
        "subval_questions": len(subval_records),
        "train_sft_questions": total_solved - len(subval_records),
        "train_sft_traces": len(train_records),
        "max_traces_per_question": args.max_traces_per_question,
        "subval_strata": dict(Counter(f"{r['dataset']}/{r.get('level', r['category'])}" for r in subval_records)),
        "train_question_strata": dict(
            Counter(
                f"{by_qid[qid][0]['dataset']}/{by_qid[qid][0].get('level', by_qid[qid][0]['category'])}"
                for qid in by_qid
                if qid not in subval_qids
            )
        ),
        "sha256": {
            "train-sft-top2.jsonl": digest(args.out / "train-sft-top2.jsonl"),
            "subval-300.jsonl": digest(args.out / "subval-300.jsonl"),
        },
    }
    write_json(args.out / "sft-split-plan.json", meta)
    print(json.dumps(meta, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--mathqa", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/adaptive-29/sources/MathQA.zip"))
    prep.add_argument("--math", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/sources/MATH.zip"))
    prep.add_argument("--gsm8k-train", type=Path, default=Path("/srv/zhuoxu/.cache/huggingface/datasets/gsm8k/main/0.0.0/77cfb27328134481/gsm8k-train.arrow"))
    prep.add_argument("--gsm8k-test", type=Path, default=Path("/srv/zhuoxu/.cache/huggingface/datasets/gsm8k/main/0.0.0/77cfb27328134481/gsm8k-test.arrow"))
    prep.add_argument("--qwen-component-design", type=Path, default=Path("/data/zhuoxu/hipfire/skipllm/results/writer-kv23/component-design.json"))
    prep.add_argument("--v1-pilot", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v1/pilot-prompts.jsonl"))
    prep.add_argument("--out", type=Path, default=Path("/data/zhuoxu/datasets/skipllm-math-cot/registered-v2"))
    prep.add_argument("--seed", type=int, default=379)
    prep.set_defaults(run=prepare)

    ver = sub.add_parser("verify")
    ver.add_argument("--data", type=Path, required=True)
    ver.add_argument("--partition", choices=("pilot", "train", "test"), required=True)
    ver.add_argument("--raw", type=Path, required=True)
    ver.add_argument("--out", type=Path, required=True)
    ver.add_argument("--filter-backtracking", action="store_true")
    ver.set_defaults(run=verify_completions)

    sp = sub.add_parser("split-sft")
    sp.add_argument("--verified", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)
    sp.add_argument("--subval-questions", type=int, default=300)
    sp.add_argument("--max-traces-per-question", type=int, default=2)
    sp.add_argument("--seed", type=int, default=379)
    sp.set_defaults(run=build_sft_splits)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

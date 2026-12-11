"""Build the native editable 16:9 HKUST(GZ)-branded PowerPoint deck
(SkipLLM_Slides_Siming_HUANG.pptx) directly from docs/HKUSTGZ.pptx (20.0" x 11.25"),
audit all slide geometries/text bounds, and render 1920x1080 preview PNGs + matching PDF.
"""

import argparse
import copy
import json
import re
from io import BytesIO
from math import ceil, hypot
from pathlib import Path

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt
from xlsxwriter import Workbook

HERE = Path(__file__).resolve().parent
TEMPLATE_PPTX = HERE.parent.parent / "HKUSTGZ.pptx"
ASSETS = HERE / "assets"
FIGURES = HERE.parent / "figures"
EVIDENCE = HERE.parent / "evidence"
SCRIPT_MD = HERE / "speaker-script.md"
OUT_PPTX = HERE / "SkipLLM_Slides_Siming_HUANG.pptx"
OUT_PDF = HERE / "SkipLLM_Slides_Siming_HUANG.pdf"

# HKUSTGZ.pptx native dimensions (16:9 widescreen @ 1.5x inches)
SLIDE_W = 20.00
SLIDE_H = 11.25

# Official HKUST(GZ) & Harmonized Academic Palette
C_HKUST = RGBColor(0x02, 0x38, 0x78)   # Official HKUST(GZ) Navy Blue
C_INK = RGBColor(0x15, 0x25, 0x36)     # Deep slate ink
C_TEAL = RGBColor(0x00, 0x7F, 0x80)    # Dynamic routing teal
C_AMBER = RGBColor(0xB8, 0x6B, 0x14)   # Warm gold / static baseline accent
C_RED = RGBColor(0xC0, 0x39, 0x2B)     # Negative control / failure coral
C_SLATE = RGBColor(0x61, 0x73, 0x86)   # Official HKUSTGZ.pptx footer slate
C_CHARCOAL = RGBColor(0x40, 0x40, 0x40)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_LIGHT = RGBColor(0xF5, 0xF8, 0xFB)
C_TEAL_BG = RGBColor(0xE6, 0xF4, 0xF4)
C_BLUE_BG = RGBColor(0xE8, 0xF0, 0xF8)
C_AMBER_BG = RGBColor(0xFD, 0xF3, 0xE6)
C_GRAY_BG = RGBColor(0xEE, 0xF1, 0xF5)
C_BORDER = RGBColor(0xDF, 0xE6, 0xED)  # Official HKUSTGZ.pptx divider gray
SYSTEMS_CHART_BOUNDS = (0.74, 2.60, 9.38, 2.34)
SYSTEMS_BASELINE_X = 8.55

FONT_MAIN = "Arial"
FONT_MONO = "Consolas"

NOTE_LITERAL = re.compile(r"`([^`\n]+)`|\$([^$\n]+)\$")
NOTE_INLINE = re.compile(r"(`[^`\n]+`|\$[^$\n]+\$|\*\*[^*\n]+\*\*|\*[^*\n]+\*)")
MATH_TOKEN = re.compile(r"(?P<base>[xpsShΔ])_(?:\{(?P<group>[0-9it−-]+)\}|(?P<index>deep|[it0-9]))(?!\w)|(?P<star>τ)\^?\*")


def parse_speaker_notes():
    """Read each slide's notes in source order, omitting Markdown section dividers."""
    if not SCRIPT_MD.exists():
        return {}
    raw = SCRIPT_MD.read_text(encoding="utf-8")
    sections = re.split(r"^##[ \t]+", raw, flags=re.M)
    notes = {}
    for sec in sections[1:]:
        head = sec.partition("\n")[0]
        m = re.match(r"Slide\s+(\d+)\b", head)
        if m or head.startswith("Appendix Slide"):
            slide_number = int(m.group(1)) if m else 16
            notes[slide_number] = re.sub(r"^---[ \t]*$", "", sec, flags=re.M).strip()
    return notes


def set_notes(slide, text):
    if not text:
        return
    tf = slide.notes_slide.notes_text_frame
    tf.clear()
    for index, line in enumerate(text.splitlines()):
        paragraph = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        line = re.sub(r"^(?:#{1,6}[ \t]+|>[ \t]?|-[ \t]+)", "", line)
        for span_index, span in enumerate(NOTE_INLINE.split(line)):
            if not span:
                continue
            run = paragraph.add_run()
            if span_index % 2:
                bold = span.startswith("**")
                italic = span.startswith("*") and not bold
                delimiter_length = 2 if bold else 1
                span = span[delimiter_length:-delimiter_length]
                span = NOTE_LITERAL.sub(lambda match: match[1] or match[2], span)
                if bold:
                    run.font.bold = True
                if italic:
                    run.font.italic = True
            run.text = span.replace(r"\tau", "τ").replace(r"\times", "×")


def remove_slide(prs, index):
    sldIdLst = prs.slides._sldIdLst
    sldId = list(sldIdLst)[index]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    sldIdLst.remove(sldId)


def add_rule(slide, x, y, w, h, color=C_BORDER):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    return shp


def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    set_shape_text(tb, lines, align, anchor)
    return tb


def format_math_runs(text_frame):
    """Convert inline math tokens to editable subscript and superscript runs."""
    changed = False
    for paragraph in text_frame.paragraphs:
        for run in paragraph.runs:
            text = run.text
            matches = list(MATH_TOKEN.finditer(text))
            if not matches:
                continue
            changed = True
            element = run._r
            parts = []
            end = 0
            for match in matches:
                parts.append((text[end:match.start()], None, None))
                if match["star"]:
                    parts.extend((("τ", None, True), ("*", "30000", False)))
                else:
                    subscript = (match["group"] or match["index"]).replace("-", "−")
                    parts.extend(((match["base"], None, True), (subscript, "-25000", subscript != "deep")))
                end = match.end()
            parts.append((text[end:], None, None))
            for value, baseline, italic in parts:
                if not value:
                    continue
                styled = copy.deepcopy(element)
                styled.text = value
                if italic is not None:
                    props = styled.get_or_add_rPr()
                    props.set("i", "1" if italic else "0")
                    if baseline is not None:
                        props.set("baseline", baseline)
                element.addprevious(styled)
            element.getparent().remove(element)
    return changed


def set_shape_text(shape, lines, align, anchor):
    """Each line specifies text, point size, color, weight, style and trailing spacing."""
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.09)
    tf.margin_right = Inches(0.09)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)

    for idx, (text, size, color, bold, italic, space_after) in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        run = p.add_run()
        run.text = text
        run.font.name = FONT_MAIN
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.italic = italic
    format_math_runs(tf)


def clear_diagram_effects(shape):
    shape.shadow.inherit = False
    effect = shape._element.find(f"{qn('p:style')}/{qn('a:effectRef')}")
    if effect is not None:
        effect.set("idx", "0")


def add_diagram_box(slide, name, x, y, w, h, lines, fill, outline):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = name
    box.adjustments[0] = 0.09
    box.fill.solid()
    box.fill.fore_color.rgb = fill
    box.line.color.rgb = outline
    box.line.width = Pt(1.65)
    clear_diagram_effects(box)
    set_shape_text(box, lines, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    return box


def add_diagram_line(slide, name, start, end, color, *, arrow=True, dashed=False):
    connector = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                           Inches(start[0]), Inches(start[1]), Inches(end[0]), Inches(end[1]))
    connector.name = name
    connector.line.color.rgb = color
    connector.line.width = Pt(2)
    clear_diagram_effects(connector)
    if dashed:
        connector.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow:
        arrowhead = OxmlElement("a:tailEnd")
        arrowhead.set("type", "triangle")
        connector._element.spPr.get_or_add_ln().append(arrowhead)
    return connector


def add_architecture_diagram(slide):
    """Draw the decode flow with editable modules, labels and connected arrows."""
    add_text(slide, 0.79, 1.70, 1.56, 0.56, [
        ("Prefill", 23.0, C_HKUST, True, False, 0),
    ]).name = "Prefill heading"
    add_text(slide, 2.27, 1.75, 16.68, 0.65, [
        ("All 32 layers initialize GDN state S_0, the Conv4 window and the full-attention KV cache.",
         20.0, C_INK, False, False, 0),
    ]).name = "Prefill state initialization"
    clear_diagram_effects(add_rule(slide, 0.88, 2.44, 18.31, 0.015))

    token = add_diagram_box(slide, "Token input", 0.70, 4.31, 1.71, 1.49, [
        ("Token x_i", 19.5, C_HKUST, True, False, 8),
        ("Position p_i", 16.0, C_SLATE, False, False, 0),
    ], C_GRAY_BG, C_SLATE)
    writer = add_diagram_box(slide, "Permanent Writer", 2.84, 4.05, 2.63, 2.01, [
        ("Permanent Writer", 19.5, C_HKUST, True, False, 8),
        ("Layers 1–16 (4 cycles)", 16.0, C_INK, False, False, 4),
        ("Updates S_i and Conv4", 16.0, C_INK, False, False, 2),
        ("Writes KV", 16.0, C_INK, False, False, 0),
    ], C_BLUE_BG, C_HKUST)
    router = add_diagram_box(slide, "Prior Router", 5.92, 4.17, 2.63, 1.77, [
        ("Prior Router", 21.0, C_AMBER, True, False, 8),
        ("Linear layer or MLP", 16.0, C_INK, False, False, 4),
        ("s_i vs. τ*", 18.0, C_INK, False, False, 0),
    ], C_AMBER_BG, C_AMBER)
    shallow = add_diagram_box(slide, "Shallow bypass", 9.69, 2.92, 5.92, 1.55, [
        ("Shallow bypass (≈70%, 20L)", 22.0, C_TEAL, True, False, 5),
        ("Freeze Middle S_i = S_{i-1} and Conv4.", 18.0, C_INK, False, False, 3),
        ("Skip the Middle KV write.", 18.0, C_INK, False, False, 0),
    ], C_TEAL_BG, C_TEAL)
    middle = add_diagram_box(slide, "Nested Middle", 9.69, 5.36, 5.92, 2.91, [], C_LIGHT, C_HKUST)
    add_text(slide, 9.86, 5.52, 5.58, 0.91, [
        ("Nested Middle (≈30% of tokens)", 21.0, C_HKUST, True, False, 4),
        ("RoPE uses global position p_i", 17.5, C_INK, False, False, 0),
    ], align=PP_ALIGN.CENTER).name = "Nested Middle heading"
    for index, (layers, depth, fill) in enumerate([
        ("L17–20", "24L", C_BLUE_BG),
        ("L21–24", "28L", RGBColor(0xD1, 0xE5, 0xF3)),
        ("L25–28", "32L", RGBColor(0xB3, 0xD5, 0xEC)),
    ], start=1):
        add_diagram_box(slide, f"Middle block {index}", 9.94 + (index - 1) * 1.82, 6.72, 1.67, 1.27, [
            (f"Block {index}", 16.5, C_HKUST, True, False, 3),
            (layers, 16.0, C_INK, False, False, 0),
            (depth, 18.0, C_HKUST, True, False, 0),
        ], fill, C_HKUST)
    tail = add_diagram_box(slide, "Permanent Tail", 16.62, 4.04, 2.73, 2.02, [
        ("Permanent Tail", 21.0, C_HKUST, True, False, 7),
        ("L29–32 + Head", 17.5, C_INK, False, False, 4),
        ("RoPE at p_i", 17.5, C_INK, False, False, 2),
        ("One-pass logits", 16.5, C_INK, False, False, 0),
    ], C_BLUE_BG, C_HKUST)

    for name, origin, target, color in (
        ("Input to Writer", token, writer, C_HKUST),
        ("Writer to Router", writer, router, C_HKUST),
        ("Router to shallow bypass", router, shallow, C_TEAL),
        ("Router to nested Middle", router, middle, C_HKUST),
        ("Shallow bypass to Tail", shallow, tail, C_TEAL),
        ("Nested Middle to Tail", middle, tail, C_HKUST),
    ):
        # Connection points are numbered top, left, bottom, right.
        branch = add_diagram_line(slide, name, (origin.left.inches + origin.width.inches, origin.top.inches),
                                  (target.left.inches, target.top.inches), color)
        branch.begin_connect(origin, 3)
        branch.end_connect(target, 1)


def add_motivation_diagram(slide):
    """Draw the token example, hybrid cycle and pilot as native PowerPoint objects."""
    add_diagram_box(slide, "Token difficulty panel", 0.77, 1.64, 13.19, 3.43, [], C_LIGHT, C_BORDER)
    add_text(slide, 1.12, 1.81, 12.46, 0.52, [
        ("1. Uneven Token Difficulty in Chain-of-Thought Decoding", 22.0, C_HKUST, True, False, 0),
    ]).name = "Token difficulty heading"
    add_text(slide, 2.56, 2.34, 7.75, 0.46, [
        ("~30% Hard Evaluations (New RHS / Branch)", 17.0, C_TEAL, True, False, 0),
    ]).name = "Hard evaluations label"
    add_text(slide, 9.76, 3.37, 3.91, 0.44, [
        ("~70% Boilerplate & Copy", 17.0, C_SLATE, True, False, 0),
    ]).name = "Routine tokens label"

    tokens = [
        ("0.30", 0.35, False), ("× 60", 0.42, False), ("=", 0.48, False),
        ("18", 0.92, True), ("min", 0.25, False), ("× 60 =", 0.40, False),
        ("1080", 0.95, True), ("sec", 0.22, False), ("####", 0.16, False),
        ("1080", 0.14, False),
    ]
    routine_fill = RGBColor(0xCB, 0xD5, 0xE1)
    routine_outline = RGBColor(0x94, 0xA3, 0xB8)
    hard_outline = RGBColor(0x00, 0x5A, 0x5B)
    for index, (token, difficulty, hard) in enumerate(tokens, start=1):
        x = 1.19 + (index - 1) * 1.244
        height = difficulty * 1.54
        add_diagram_box(slide, f"Difficulty bar {index}: {token}", x, 4.35 - height, 1.14, height, [],
                        C_TEAL if hard else routine_fill, hard_outline if hard else routine_outline)
        add_text(slide, x, 4.45, 1.14, 0.48, [
            (token, 15.0, C_TEAL if hard else C_SLATE, hard, False, 0),
        ], align=PP_ALIGN.CENTER).name = f"Token label {index}: {token}"

    add_diagram_box(slide, "Hybrid layer cycle panel", 0.77, 5.39, 7.41, 4.04, [], C_BLUE_BG, C_HKUST)
    add_text(slide, 1.02, 5.52, 6.93, 0.52, [
        ("2. Qwen3.5 Hybrid 4-Layer Cycle (×8 = 32L)", 19.5, C_HKUST, True, False, 0),
    ]).name = "Hybrid layer cycle heading"
    for index, (name, state, fill, border) in enumerate([
        ("GDN 1", "Conv4 + S_t", RGBColor(0xD6, 0xEA, 0xF8), C_HKUST),
        ("GDN 2", "Conv4 + S_t", RGBColor(0xD6, 0xEA, 0xF8), C_HKUST),
        ("GDN 3", "Conv4 + S_t", RGBColor(0xD6, 0xEA, 0xF8), C_HKUST),
        ("Full-Attn", "Exact KV", RGBColor(0xD1, 0xF2, 0xEB), C_TEAL),
    ]):
        y = 6.14 + index * 0.59
        add_diagram_box(slide, f"{name} layer", 1.16, y, 6.63, 0.49, [], fill, border)
        add_text(slide, 1.36, y, 2.34, 0.49, [
            (name, 20.0, C_HKUST, True, False, 0),
        ], anchor=MSO_ANCHOR.MIDDLE).name = f"{name} layer name"
        add_text(slide, 4.50, y, 3.02, 0.49, [
            (state, 19.0, C_HKUST, False, False, 0),
        ], align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE).name = f"{name} state label"
    add_text(slide, 1.05, 8.56, 6.86, 0.71, [
        ("Recurrent matrix S_t and 4-tap convolution", 17.5, C_HKUST, False, True, 0),
        ("update each step", 17.5, C_HKUST, False, True, 0),
    ], align=PP_ALIGN.CENTER).name = "Hybrid state explanation"

    pilot = json.loads((EVIDENCE / "v2-retrofit-pilot.json").read_text(encoding="utf-8"))["modes"]
    native = pilot["native24"]["accuracy"] * 100
    retrofit = pilot["dynamic-full"]["accuracy"] * 100
    add_diagram_box(slide, "Shared-KV pilot panel", 8.43, 5.39, 5.53, 4.04, [],
                    RGBColor(0xFD, 0xED, 0xEC), C_RED)
    add_text(slide, 8.57, 5.54, 5.23, 0.56, [
        ("Stateless Shared-KV Pilot", 20.0, C_RED, True, False, 0),
    ], align=PP_ALIGN.CENTER).name = "Shared-KV pilot heading"
    for accuracy, category, detail, x, color in (
        (native, "Native", "0.8B", 9.27, C_HKUST),
        (retrofit, "Shared-KV", "Retrofit", 12.00, C_RED),
    ):
        height = accuracy * 0.050
        top = 8.46 - height
        add_diagram_box(slide, f"{category} accuracy bar", x, top, 1.27, height, [], color, color)
        add_text(slide, x - 0.32, top - 0.49, 1.91, 0.45, [
            (f"{accuracy:.1f}%", 21.0, color, True, False, 0),
        ], align=PP_ALIGN.CENTER).name = f"{category} accuracy value"
        add_text(slide, x - 0.38, 8.53, 2.03, 0.69, [
            (category, 15.0, color, False, False, 0),
            (detail, 15.0, color, False, False, 0),
        ], align=PP_ALIGN.CENTER).name = f"{category} accuracy category"
    add_diagram_line(slide, "Shared-KV accuracy drop arrow", (10.68, 7.38), (11.86, 7.97), C_RED)
    add_text(slide, 10.50, 6.87, 1.67, 0.52, [
        (f"−{native - retrofit:.0f} pp", 19.5, C_RED, True, False, 0),
    ], align=PP_ALIGN.CENTER).name = "Shared-KV accuracy difference"


def add_training_diagram(slide):
    """Draw the two training panels with native editable text, shapes and connectors."""
    clear_diagram_effects(add_rule(slide, 10.72, 1.90, 0.015, 6.42))
    add_text(slide, 0.77, 1.86, 9.72, 0.57, [
        ("A. Parallel Sample-Isolated Gather–Scatter (No Token Loops)", 18.0, C_HKUST, True, False, 0),
    ]).name = "Gather–Scatter heading"
    add_text(slide, 11.03, 1.86, 8.25, 0.57, [
        ("B. Label-Free Self-Distillation & Seam Warmup", 18.0, C_HKUST, True, False, 0),
    ]).name = "Self-distillation heading"
    add_text(slide, 0.79, 3.02, 2.23, 0.62, [
        ("Writer Output", 18.0, C_HKUST, True, False, 0),
    ], anchor=MSO_ANCHOR.MIDDLE).name = "Writer output heading"

    prompt_fill = RGBColor(0xD6, 0xEA, 0xF8)
    for label, x, fill, outline in (
        ("P1", 3.05, prompt_fill, C_HKUST), ("P2", 3.90, prompt_fill, C_HKUST),
        ("R1", 4.75, C_GRAY_BG, C_SLATE), ("R2", 5.60, C_TEAL_BG, C_TEAL),
        ("R3", 6.45, C_GRAY_BG, C_SLATE), ("P1′", 7.91, prompt_fill, C_HKUST),
        ("R1′", 8.76, C_TEAL_BG, C_TEAL), ("R2′", 9.61, C_GRAY_BG, C_SLATE),
    ):
        add_diagram_box(slide, f"Token {label}", x, 2.92, 0.75, 0.76,
                        [(label, 17.5, C_HKUST, True, False, 0)], fill, outline)

    add_text(slide, 6.97, 2.43, 1.37, 0.39, [
        ("Sample wall", 13.0, C_RED, False, False, 0),
    ], align=PP_ALIGN.CENTER).name = "Sample wall label"
    add_diagram_line(slide, "Sample wall", (7.66, 2.80), (7.66, 3.72), C_RED, arrow=False, dashed=True)
    add_text(slide, 6.60, 4.07, 3.70, 0.55, [
        ("Gather active + RoPE p_i", 18.0, C_TEAL, True, False, 0),
    ]).name = "Gather label"

    middle = add_diagram_box(slide, "Compact Middle Span", 2.65, 4.91, 7.70, 1.03, [
        ("Compact Middle Span [P1, P2, R2 || P1′, R1′]", 20.0, C_HKUST, True, False, 5),
        ("Isolated per-sample GDN S_t, Conv4 & Varlen FlashAttn", 16.5, C_TEAL, False, False, 0),
    ], C_TEAL_BG, C_TEAL)
    scatter = add_diagram_box(slide, "Scatter into Tail", 2.65, 7.24, 7.70, 1.06, [
        ("Scatter active and skipped tokens into the Tail", 20.0, C_HKUST, True, False, 0),
    ], C_BLUE_BG, C_HKUST)
    add_diagram_line(slide, "Gather to Middle", (6.50, 3.87), (6.50, 4.91), C_TEAL).end_connect(middle, 0)
    scatter_arrow = add_diagram_line(slide, "Middle to Scatter", (6.50, 5.94), (6.50, 7.24), C_HKUST)
    scatter_arrow.begin_connect(middle, 2)
    scatter_arrow.end_connect(scatter, 0)
    add_text(slide, 0.67, 4.99, 1.40, 1.48, [
        ("Skipped", 15.0, C_SLATE, False, False, 1),
        ("R1, R3, R2′", 15.0, C_SLATE, False, False, 1),
        ("(identity)", 15.0, C_SLATE, False, False, 0),
    ], align=PP_ALIGN.CENTER).name = "Skipped token label"
    add_diagram_line(slide, "Identity bypass", (2.19, 3.72), (2.19, 7.77), C_SLATE, arrow=False, dashed=True)
    add_diagram_line(slide, "Bypass to Scatter", (2.19, 7.77), (2.65, 7.77), C_SLATE, dashed=True).end_connect(scatter, 1)

    paths = [
        ("Full Path (32L)", "Teacher sg[p_deep]", 2.79, C_BLUE_BG, C_HKUST),
        ("Interleaved Path", "0.50 CE + 0.20 KL", 4.15, C_TEAL_BG, C_TEAL),
        ("Short Path (20L)", "Top-64 + Tail KL Δ_i", 5.51, C_AMBER_BG, C_AMBER),
    ]
    path_boxes = []
    for name, detail, y, fill, outline in paths:
        path_boxes.append(add_diagram_box(slide, name, 11.04, y, 4.21, 1.02, [
            (name, 19.0, C_HKUST, True, False, 3),
            (detail, 16.5, C_HKUST, True, False, 0),
        ], fill, outline))

    add_diagram_box(slide, "Router supervision target", 16.30, 3.62, 3.02, 2.16, [
        ("Top-30% KL Quantile", 18.0, C_AMBER, True, False, 5),
        ("→ Router BCE Target", 17.5, C_AMBER, True, False, 0),
    ], C_AMBER_BG, C_AMBER)
    add_diagram_line(slide, "Full Path to Router", (15.25, 3.30), (16.30, 4.18), C_HKUST).begin_connect(path_boxes[0], 3)
    add_diagram_line(slide, "Short Path to Router", (15.25, 6.02), (16.30, 5.28), C_AMBER).begin_connect(path_boxes[2], 3)

    warmup = add_diagram_box(slide, "Stage 1 Seam Warmup", 11.04, 7.24, 3.63, 1.06, [
        ("Stage 1 Warmup", 17.5, C_HKUST, True, False, 3),
        ("Freeze Writer + Head", 15.0, C_HKUST, True, False, 0),
        ("Warm Seam & Router", 15.0, C_HKUST, True, False, 0),
    ], C_GRAY_BG, C_SLATE)
    joint = add_diagram_box(slide, "Stage 2 Joint SFT", 15.32, 7.24, 4.00, 1.06, [
        ("Stage 2 Joint SFT", 17.5, C_TEAL, True, False, 3),
        ("Unfreeze All + Replay", 15.0, C_TEAL, True, False, 0),
        ("Avoids the 6.5 pp drop", 15.0, C_TEAL, False, False, 0),
    ], C_TEAL_BG, C_TEAL)
    warmup_arrow = add_diagram_line(slide, "Stage 1 to Stage 2", (14.67, 7.77), (15.32, 7.77), C_HKUST)
    warmup_arrow.begin_connect(warmup, 3)
    warmup_arrow.end_connect(joint, 1)


def add_serving_diagram(slide):
    """Show both serving modes with editable labels and attached connectors."""
    add_text(slide, 0.65, 2.07, 11.39, 0.75, [
        ("One 9B checkpoint in GPU memory", 32.0, C_HKUST, True, False, 0),
    ], align=PP_ALIGN.CENTER).name = "9B checkpoint heading"
    add_text(slide, 0.65, 3.03, 11.39, 0.56, [
        ("17.3 GiB in BF16", 23.0, C_SLATE, False, False, 0),
    ], align=PP_ALIGN.CENTER).name = "Checkpoint VRAM"
    router = add_text(slide, 4.01, 4.14, 4.67, 0.63, [
        ("Router threshold τ", 25.5, C_HKUST, True, False, 0),
    ], align=PP_ALIGN.CENTER)
    router.name = "Router threshold"

    for x, width, title, detail, limit, color in (
        (0.69, 5.58, "Online mode (τ = τ*)", "1.304× end-to-end vs Native32",
         ("85–93% retention", "on selected benchmarks"), C_TEAL),
        (6.50, 5.47, "Full depth (τ → −∞)", "Runs all 32 layers",
         ("Matches Native32 on math and code",), C_HKUST),
    ):
        mode = add_text(slide, x, 6.27, width, 0.68, [
            (title, 26.0, color, True, False, 0),
        ], align=PP_ALIGN.CENTER)
        mode.name = title
        add_text(slide, x, 7.10, width, 1.55, [
            (detail, 22.0, C_INK, False, False, 5),
            *((line, 21.5, C_INK, False, False, 0) for line in limit),
        ], align=PP_ALIGN.CENTER).name = f"{title} detail"
        branch = add_diagram_line(slide, f"Route to {title}", (6.345, 4.77), (x + width / 2, 6.27), color)
        branch.begin_connect(router, 2)
        branch.end_connect(mode, 0)


def add_throughput_chart(slide, name, bounds, rows, measure, number_format, max_value, source,
                         *, font_size=16.5, center_labels=False):
    """Create a native bar chart and include the source below the embedded data range."""
    categories, values, colors = zip(*rows)
    chart_data = CategoryChartData()
    chart_data.categories = categories
    chart_data.add_series(measure, values, number_format=number_format)
    graphic = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, *map(Inches, bounds), chart_data)
    graphic.name = name
    chart = graphic.chart
    chart.has_title = False
    chart.has_legend = False
    category_axis = chart.category_axis
    category_axis.reverse_order = True
    category_axis.major_tick_mark = XL_TICK_MARK.NONE
    category_axis.format.line.fill.background()
    category_axis.tick_labels.font.name = FONT_MAIN
    category_axis.tick_labels.font.size = Pt(font_size)
    category_axis.tick_labels.font.color.rgb = C_INK
    value_axis = chart.value_axis
    value_axis.minimum_scale = 0
    value_axis.maximum_scale = max_value
    value_axis.has_major_gridlines = False
    value_axis.visible = False
    plot = chart.plots[0]
    plot.gap_width = 70
    plot.has_data_labels = True
    labels = plot.data_labels
    labels.position = XL_LABEL_POSITION.CENTER if center_labels else XL_LABEL_POSITION.OUTSIDE_END
    labels.number_format = number_format
    labels.number_format_is_linked = False
    labels.show_value = True
    labels.show_series_name = False
    labels.show_category_name = False
    labels.show_legend_key = False
    labels.show_percentage = False
    labels.font.name = FONT_MAIN
    labels.font.size = Pt(font_size)
    labels.font.bold = True
    labels.font.color.rgb = C_WHITE if center_labels else C_HKUST
    label_body = labels._element.find(f"{qn('c:txPr')}/{qn('a:bodyPr')}")
    label_body.set("wrap", "none")
    for point, color in zip(chart.series[0].points, colors):
        point.format.fill.solid()
        point.format.fill.fore_color.rgb = color

    workbook_bytes = BytesIO()
    with Workbook(workbook_bytes, {"in_memory": True}) as workbook:
        sheet = workbook.add_worksheet("Sheet1")
        header = workbook.add_format({"font_name": FONT_MAIN, "bold": True})
        numeric = workbook.add_format({"font_name": FONT_MAIN, "num_format": number_format})
        body = workbook.add_format({"font_name": FONT_MAIN})
        sheet.set_column(0, 0, 25, body)
        sheet.set_column(1, 1, max(24, len(measure) + 3), body)
        sheet.write_row(0, 0, ("Training setting", measure), header)
        for row, (category, value) in enumerate(zip(categories, values), start=1):
            sheet.write(row, 0, category)
            sheet.write_number(row, 1, value, numeric)
        sheet.write(len(categories) + 2, 0, source)
    chart.part.chart_workbook.update_from_xlsx_blob(workbook_bytes.getvalue())


def add_systems_diagram(slide):
    clear_diagram_effects(add_rule(slide, 10.36, 1.65, 0.015, 7.17))
    add_text(slide, 0.79, 1.59, 9.34, 0.62, [
        ("Single MI250 GCD vs. RTX 4090", 22.0, C_HKUST, True, False, 0),
    ]).name = "Single-GCD throughput heading"
    add_text(slide, 0.79, 2.13, 9.34, 0.44, [
        ("Tuned end-to-end training throughput", 16.5, C_SLATE, False, False, 0),
    ]).name = "Throughput normalization"
    add_throughput_chart(slide, "Tuned MI250 throughput relative to RTX 4090", SYSTEMS_CHART_BOUNDS, (
        ("TorchTitan 26L", 0.783, C_HKUST),
        ("Native 21↔36L", 0.945, C_TEAL),
        ("0.8B Distill", 1.031, C_TEAL),
    ), "Tuned MI250 / RTX 4090", "0.0%", 1.23,
        "Source: SkipLLM report, Systems Throughput table (paper/main.tex, tab:sys_e2e). Ratios use matched workloads.",
        center_labels=True)
    baseline_x = SYSTEMS_BASELINE_X
    add_diagram_line(slide, "RTX 4090 100% baseline", (baseline_x, 2.60), (baseline_x, 4.92), C_RED,
                     arrow=False, dashed=True)
    add_text(slide, baseline_x - 0.99, 2.15, 1.98, 0.42, [
        ("RTX 4090 = 100%", 14.5, C_RED, True, False, 0),
    ], align=PP_ALIGN.CENTER).name = "RTX 4090 baseline label"
    add_text(slide, 0.79, 5.02, 9.15, 0.79, [
        ("TorchTitan started at 70.4% and reached 55.5k tok/s after tuning.",
         15.5, C_SLATE, False, False, 2),
        ("Native reached 46.8k tok/s. Tuning sped up 0.8B distillation 1.64×.", 15.5, C_SLATE, False, False, 0),
    ]).name = "Single-GCD throughput context"
    add_text(slide, 0.79, 6.03, 9.34, 0.85, [
        ("9B three-path DP4 (context = 4,096)", 20.5, C_HKUST, True, False, 3),
        ("End-to-end input positions per second", 16.5, C_SLATE, False, False, 0),
    ]).name = "9B system throughput heading"
    add_throughput_chart(slide, "9B DP4 input positions per second", (0.74, 6.85, 9.38, 1.62), (
        ("Untuned", 1197, C_SLATE), ("Tuned (2.06×)", 2460, C_HKUST),
    ), "Input positions/s", "#,##0", 2950,
        "Source: SkipLLM report, Systems Throughput table (paper/main.tex, tab:sys_e2e). 9B 3-path SFT, DP4, context 4096.")

    add_text(slide, 10.64, 1.59, 8.73, 0.62, [
        ("Rollout and evaluation offload", 22.0, C_HKUST, True, False, 0),
    ]).name = "Rollout flow heading"
    cascade = add_diagram_box(slide, "Teacher model cascade", 10.74, 2.41, 8.56, 1.42, [
        ("Model cascade: 4B → 9B → 27B", 22.0, C_AMBER, True, False, 5),
        ("Compact prompts reduced truncation from 76% to 18%.", 17.0, C_INK, False, False, 3),
        ("4B covered 42.8% of expansion prompts, cutting 27B load by half.", 17.0, C_INK, False, False, 0),
    ], C_AMBER_BG, C_AMBER)
    nodes = []
    for index, (label, detail, fill, color) in enumerate([
        ("8× RTX 4090", "CUDA primary", C_BLUE_BG, C_HKUST),
        ("8× MI250 GCD", "~2× co-sampling", C_TEAL_BG, C_TEAL),
        ("Dual W7900", "R9700 + AI Max", C_GRAY_BG, C_SLATE),
    ]):
        x = 10.74 + index * 2.95
        node = add_diagram_box(slide, label, x, 5.06, 2.66, 1.15, [
            (label, 17.5, C_HKUST, True, False, 4),
            (detail, 16.0, C_HKUST, False, False, 0),
        ], fill, color)
        branch = add_diagram_line(slide, f"Cascade to {label}", (15.02, 3.83), (x + 1.33, 5.06), color)
        branch.begin_connect(cascade, 2)
        branch.end_connect(node, 0)
        nodes.append(node)
    output = add_text(slide, 10.67, 7.22, 8.69, 1.21, [
        ("125,369 verified problems / 197,500 traces", 21.0, C_TEAL, True, False, 5),
        ("Math, science and code, with ~99% of traces generated locally", 17.0, C_INK, False, False, 0),
    ], align=PP_ALIGN.CENTER)
    output.name = "Rollout yield"
    collect = add_diagram_line(slide, "Collect verified rollouts", (15.02, 6.21), (15.02, 7.22), C_TEAL)
    collect.begin_connect(nodes[1], 2)
    collect.end_connect(output, 0)


def add_setup_diagram(slide):
    """Keep the data-size chart and the four evaluation arms editable."""
    clear_diagram_effects(add_rule(slide, 10.34, 1.64, 0.015, 7.25))
    add_text(slide, 0.77, 1.58, 9.28, 0.64, [
        ("Decontaminated CoT training data", 25.0, C_HKUST, True, False, 0),
    ]).name = "Training data heading"
    add_text(slide, 0.77, 2.22, 9.28, 0.48, [
        ("Training problems (thousands), no detected benchmark overlap", 18.5, C_SLATE, False, False, 0),
    ]).name = "Training data chart units"
    add_throughput_chart(slide, "Training data by snapshot", (0.74, 2.79, 9.39, 3.93), (
        ("v2 Core", 15.8, RGBColor(0x9A, 0xB4, 0xD1)),
        ("v3 Sealed", 63.0, RGBColor(0x65, 0x9D, 0xC4)),
        ("v4 Audited", 86.6, C_HKUST),
        ("9B Multidomain", 125.4, C_TEAL),
    ), "Training problems (thousands)", '0.0"k"', 143.0,
        "Source: SkipLLM report, Training Data table (paper/main.tex); methods-and-data.md. "
        "v2 SFT, registered-v3, 4B-v4 and 9B multidomain counts are rounded to 0.1k.", font_size=19.0)
    add_text(slide, 0.77, 6.95, 9.25, 0.89, [
        ("v2 and v4 used caps of 384 and 448 tokens.", 18.0, C_INK, False, False, 4),
        ("v3 and 9B had 114k and 197.5k verified traces.", 18.0, C_INK, False, False, 0),
    ]).name = "Training snapshots context"
    add_text(slide, 0.77, 8.11, 9.25, 0.67, [
        ("Compact prompts reduced truncation from 76% to 18%.", 19.0, C_TEAL, True, False, 0),
    ]).name = "Prompt truncation result"

    add_text(slide, 10.64, 1.58, 8.73, 0.64, [
        ("Four paired evaluation arms", 25.0, C_HKUST, True, False, 0),
    ]).name = "Evaluation arms heading"
    for index, (name, detail, color) in enumerate([
        ("Native (24L / 32L)", "Single-path SFT at full depth", C_HKUST),
        ("Dynamic-full (24L / 32L)", "Dynamic checkpoint with every token routed deep", C_HKUST),
        ("Static (18L / 24L)", "Fixed-depth model with the middle layers pruned", C_AMBER),
        ("Dynamic-online (~17.6 / 23.7L)", "One-pass routing with the threshold locked on validation", C_TEAL),
    ]):
        add_text(slide, 10.67, 2.60 + index * 1.54, 8.62, 1.31, [
            (name, 23.0, color, True, False, 7),
            (detail, 20.0, C_INK, False, False, 0),
        ]).name = name


def add_picture_fit(slide, img_path, x, y, max_w, max_h):
    """Insert image centered inside (x, y, max_w, max_h) preserving exact aspect ratio."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    px = x + (max_w - w) / 2.0
    py = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def clone_hkust_content_slide(prs, tpl_slide, title, timestamp, slide_num, total_num=15):
    """Clone HKUSTGZ.pptx Slide 3 (navy top bar + white HKUST(GZ) logo + footer line + page #)."""
    sl = prs.slides.add_slide(tpl_slide.slide_layout)
    spTree = sl.shapes._spTree

    for shp in tpl_slide.shapes:
        el = copy.deepcopy(shp._element)
        # Re-link any embedded image (e.g., white HKUST(GZ) logo /ppt/media/image2.png)
        for blip in el.xpath(".//a:blip[@r:embed]"):
            old_rId = blip.get(qn("r:embed"))
            src_rel = tpl_slide.part.rels[old_rId]
            new_rId = sl.part.relate_to(src_rel.target_part, src_rel.reltype)
            blip.set(qn("r:embed"), new_rId)
        spTree.insert_element_before(el, "p:extLst")

    # Configure cloned footer page number ('Text 43') cleanly above the 10.86" rule
    page_str = f"{slide_num:02d} / {total_num}" if isinstance(slide_num, int) else str(slide_num)
    for shp in sl.shapes:
        if shp.name == "Text 43" and shp.has_text_frame:
            shp.left = Inches(17.70)
            shp.top = Inches(10.50)
            shp.width = Inches(1.80)
            shp.height = Inches(0.30)
            p = shp.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT
            if p.runs:
                p.runs[0].text = page_str
                p.runs[0].font.size = Pt(13.0)
                p.runs[0].font.bold = True

    # Subtle vertical divider after top-left HKUST(GZ) logo (0.57..3.36")
    add_rule(sl, 3.60, 0.25, 0.025, 0.61, color=RGBColor(0x6C, 0x8E, 0xB8))

    # Slide title on the official #023878 HKUST(GZ) banner
    add_text(sl, 3.82, 0.14, 13.55, 0.82,
             [(title, 26.0, C_WHITE, True, False, 0)],
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)
    if timestamp:
        add_text(sl, 17.42, 0.20, 2.02, 0.70,
                 [(timestamp, 16.5, RGBColor(0xCB, 0xDC, 0xF0), False, False, 0)],
                 align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)

    # Left footer caption matching HKUSTGZ footer style
    add_text(sl, 0.57, 10.48, 15.0, 0.32,
             [("SkipLLM  ·  State-Preserving Selective Layer Skipping for Hybrid Reasoning Models  ·  Siming HUANG (DSAA 2012)",
               12.5, C_SLATE, False, False, 0)],
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)
    return sl


def add_caption(slide, text):
    add_text(slide, 0.70, 9.28, 18.60, 0.78, [
        (text, 17.0, C_SLATE, False, False, 0),
    ])


def add_annotation(slide, x, y, w, h, heading, detail, color=C_HKUST, heading_size=22.0, body_size=18.0):
    add_text(slide, x, y, w, h, [
        (heading, heading_size, color, True, False, 7),
        (detail, body_size, C_INK, False, False, 0),
    ])


def build_deck():
    prs = Presentation(str(TEMPLATE_PPTX))
    tpl_cover = prs.slides[0]
    tpl_content = prs.slides[2]
    notes = parse_speaker_notes()

    # Load exact audited v3 numbers directly from evidence JSON
    v3 = json.loads((EVIDENCE / "v3-test-unified.json").read_text(encoding="utf-8"))
    v3_08 = v3["scales"]["08b"]["arms"]
    v3_4b = v3["scales"]["4b"]["arms"]

    # =========================================================================
    # SLIDE 1: OFFICIAL HKUST(GZ) COVER SLIDE (reusing tpl_cover in-place)
    # =========================================================================
    for shp in tpl_cover.shapes:
        if shp.name == "Google Shape;88;p13":
            shp.left = Inches(1.00)
            shp.top = Inches(2.78)
            shp.width = Inches(18.00)
            shp.height = Inches(2.10)
            tf = shp.text_frame
            tf.clear()
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            for li, line_txt in enumerate([
                "SkipLLM: State-Preserving Selective Layer Skipping",
                "for Hybrid Reasoning Models",
            ]):
                p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.CENTER
                p.space_after = Pt(6 if li == 0 else 0)
                r = p.add_run()
                r.text = line_txt
                r.font.name = FONT_MAIN
                r.font.size = Pt(38.0)
                r.font.bold = True
                r.font.color.rgb = C_HKUST
        elif shp.name == "Google Shape;89;p13":
            shp.left = Inches(2.20)
            shp.top = Inches(4.96)
            shp.width = Inches(15.60)
            shp.height = Inches(0.92)
            tf = shp.text_frame
            tf.clear()
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            r = p.add_run()
            r.text = "Siming HUANG   ·   DSAA 2012 Deep Learning (Fall 2026)   ·   Qwen3.5 0.8B / 4B / 9B"
            r.font.name = FONT_MAIN
            r.font.size = Pt(21.5)
            r.font.color.rgb = C_CHARCOAL

    add_annotation(tpl_cover, 1.75, 6.14, 5.20, 1.75, "1.30–1.32×",
                   "End-to-end speedup on RTX 4090 at batch 1", heading_size=30.0)
    add_annotation(tpl_cover, 7.68, 6.14, 5.05, 1.75, "+6.3 to +18.2 pp",
                   "Accuracy gain over fixed-depth baselines", heading_size=30.0)
    add_annotation(tpl_cover, 13.58, 6.14, 5.05, 1.75, "Full-depth parity",
                   "Math and coding compared with native SFT", heading_size=30.0)
    set_notes(tpl_cover, notes.get(1, ""))

    # =========================================================================
    # SLIDE 2: MOTIVATION
    # =========================================================================
    s2 = clone_hkust_content_slide(prs, tpl_content,
                                   "Token difficulty and hybrid model state", "0:38–1:22", 2)
    add_motivation_diagram(s2)
    add_annotation(s2, 14.51, 2.27, 4.78, 1.85, "Uneven work",
                   "Batch-1 decoding reads the model weights even when the next token just copies a value.")
    add_annotation(s2, 14.51, 4.77, 4.78, 1.90, "Fixed depth",
                   "Static24 spends the same number of layers on a new calculation and an answer copy.")
    add_annotation(s2, 14.51, 7.27, 4.78, 1.98, "Hybrid state",
                   "SkipLLM freezes the middle layers’ recurrent state, convolution buffer and KV cache.")
    set_notes(s2, notes.get(2, ""))

    # =========================================================================
    # SLIDE 3: POSITIONING MATRIX & 3 HYPOTHESES
    # =========================================================================
    s3 = clone_hkust_content_slide(prs, tpl_content,
                                   "Related work and hypotheses", "1:22–2:02", 3)

    rows_data = [
        ["Paradigm", "1-Pass batch=1", "Non-Monotonic", "Hybrid GDN+KV", "No Verify Pass", "Speedup"],
        ["Early Exit (CALM / SkipDecode)", "✓", "✗  (monotonic)", "✗  (missing KV)", "✓", "~"],
        ["Batch MoD (Raposo'24)", "✗  (batch top-k)", "✓", "✗  Pretrain", "✓", "~"],
        ["Shared-KV (YOCO / SwiftKV)", "✓", "✗  (fixed depth)", "✗  (-29 pp pilot)", "✓", "✓"],
        ["Speculative (LayerSkip / EAGLE)", "~", "✓", "✓", "✗  (32L verify)", "✓"],
        ["SkipLLM (Ours)", "✓  Single pass", "✓  Any step", "✓  State-frozen", "✓  Zero verify", "✓  1.30–1.32×"],
    ]
    tbl_shp = s3.shapes.add_table(6, 6, Inches(0.60), Inches(1.40), Inches(18.80), Inches(5.15))
    tbl = tbl_shp.table
    col_widths = [4.80, 2.80, 2.80, 2.80, 2.80, 2.80]
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ri, row in enumerate(rows_data):
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_HKUST
            elif ri == 5:
                cell.fill.fore_color.rgb = C_TEAL_BG
            else:
                cell.fill.fore_color.rgb = C_WHITE if ri % 2 == 1 else C_LIGHT

            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = val
            run.font.name = FONT_MAIN
            run.font.size = Pt(17.5 if ri in (0, 5) else 16.5)
            run.font.bold = (ri in (0, 5) or ci == 0 or val.startswith(("✓", "✗")))
            if ri == 0:
                run.font.color.rgb = C_WHITE
            elif ri == 5:
                run.font.color.rgb = C_TEAL if ci > 0 else C_HKUST
            elif val.startswith("✓"):
                run.font.color.rgb = C_TEAL
            elif val.startswith("✗"):
                run.font.color.rgb = C_RED
            elif val.startswith("~"):
                run.font.color.rgb = C_AMBER
            else:
                run.font.color.rgb = C_INK

    add_annotation(s3, 0.70, 7.21, 5.87, 2.20, "H1  Cache parity and accuracy",
                   "Match sequential decoding and improve accuracy at similar depth.", heading_size=20.0)
    add_annotation(s3, 7.00, 7.21, 5.88, 2.20, "H2  Token-level routing",
                   "Allocate more layers to new arithmetic than to answer copies.", heading_size=20.0)
    add_annotation(s3, 13.34, 7.21, 5.85, 2.20, "H3  Four execution depths",
                   "Test whether intermediate depths improve on binary routing.", heading_size=20.0)
    set_notes(s3, notes.get(3, ""))

    # =========================================================================
    # SLIDE 4: ARCHITECTURE SCHEMATIC
    # =========================================================================
    s4 = clone_hkust_content_slide(prs, tpl_content,
                                   "How SkipLLM routes each token", "2:02–2:50", 4)
    add_architecture_diagram(s4)
    add_caption(s4, "RoPE uses original token positions. Each higher gear adds a four-layer cycle.")
    set_notes(s4, notes.get(4, ""))

    # =========================================================================
    # SLIDE 5: TRAINING - GATHER-SCATTER & KL SELF-DISTILLATION
    # =========================================================================
    s5 = clone_hkust_content_slide(prs, tpl_content,
                                   "Training with Gather–Scatter and top-64 KL", "2:50–3:32", 5)
    add_training_diagram(s5)
    add_caption(s5, "Across 1,383 FP32 decode steps, Gather–Scatter matched sequential cached decoding on every top-1 token.")
    set_notes(s5, notes.get(5, ""))

    # =========================================================================
    # SLIDE 6: EXPERIMENTAL SETUP
    # =========================================================================
    s6 = clone_hkust_content_slide(prs, tpl_content,
                                   "Training data and the four evaluation arms", "3:32–4:06", 6)
    add_setup_diagram(s6)
    add_caption(s6, "The 4B-v4 audit quarantined 265 mislabeled questions. "
                    "Evaluation uses paired 95% confidence intervals and exact McNemar tests.")
    set_notes(s6, notes.get(6, ""))

    # =========================================================================
    # SLIDE 7: MAIN RESULTS I - SEALED 6,101 TEST & MULTI-SCALE FOREST PLOT
    # =========================================================================
    s7 = clone_hkust_content_slide(prs, tpl_content,
                                   "Accuracy on the sealed 6,101-problem test", "4:06–4:50", 7)
    add_picture_fit(s7, FIGURES / "paired-accuracy.png", 0.55, 1.43, 10.10, 7.53)
    add_picture_fit(s7, ASSETS / "fig_v3_bars.png", 10.87, 1.43, 8.55, 7.53)
    acc_08_online = v3_08["dynamic-online"]["new_acc"] * 100
    acc_4b_online = v3_4b["dynamic-online"]["new_acc"] * 100
    add_caption(s7, f"On the 6,101-item sealed test, online accuracy was {acc_08_online:.2f}% at 17.55 layers "
                    f"for 0.8B and {acc_4b_online:.2f}% at 23.65 layers for 4B.")
    set_notes(s7, notes.get(7, ""))

    # =========================================================================
    # SLIDE 8: MAIN RESULTS II - UNSEEN COMPETITIONS & RTX 4090 SPEEDUP
    # =========================================================================
    s8 = clone_hkust_content_slide(prs, tpl_content,
                                   "Accuracy and latency on unseen math problems", "4:50–5:30", 8)
    add_picture_fit(s8, FIGURES / "competition-latency.png", 0.61, 1.40, 9.69, 6.91)
    add_picture_fit(s8, ASSETS / "fig_9b_timing.png", 10.55, 1.40, 8.83, 6.91)
    add_annotation(s8, 0.72, 8.12, 9.48, 1.75, "4B: 1.320× end-to-end vs Native32",
                   "8.95 s/problem vs 11.82 s for Native32 and 9.06 s for Static24.", heading_size=19.5, body_size=16.5)
    add_annotation(s8, 10.52, 8.12, 8.74, 1.75, "9B: 1.304× end-to-end vs Native32",
                   "Online was 1.9% slower end-to-end than Static24. On the 4,337-item accuracy panel, "
                   "it gained 7.91 pp over Static24.", heading_size=19.5, body_size=16.5)
    set_notes(s8, notes.get(8, ""))

    # =========================================================================
    # SLIDE 9: MECHANISM - 5-ARM FALSIFICATION & COLOR-CODED TRACE
    # =========================================================================
    s9 = clone_hkust_content_slide(prs, tpl_content,
                                   "Which tokens get more layers?", "5:30–6:12", 9)
    add_picture_fit(s9, ASSETS / "fig_5arm_routing.png", 0.55, 1.69, 9.34, 6.27)
    add_annotation(s9, 0.70, 8.12, 8.96, 1.65, "31.3–35.4× more deep routing for new results",
                   "39.5–54.7% deep on the first right-hand-side result vs 1.26–1.55% on answer copies.",
                   color=C_TEAL, heading_size=19.5, body_size=16.5)

    add_text(s9, 10.22, 1.80, 9.00, 1.28, [
        ("A 9B decode trace", 25.0, C_HKUST, True, False, 7),
        ("How many seconds does a 0.30-hour walk take? (prealgebra:1678)", 17.5, C_SLATE, False, False, 0),
    ])
    add_text(s9, 10.22, 3.22, 9.00, 0.60, [
        ("Dynamic-online: 43 tokens, mean 24.00L", 19.5, C_TEAL, True, False, 0),
    ])
    for row, (prefix, highlight, suffix, decision, color) in enumerate([
        ("0.30 × 60 = ", "18", " minutes", "‘18’ at 32L", C_HKUST),
        ("18 × 60 = ", "108", "0 seconds", "‘108’ at 32L", C_HKUST),
        ("#### 1080 <eos>", "", "", "All 7 copy tokens at 20L", C_TEAL),
    ]):
        y = 4.02 + row * 0.69
        excerpt = add_text(s9, 10.22, y, 5.14, 0.59, [(prefix, 21.0, C_INK, False, False, 0)])
        if highlight:
            paragraph = excerpt.text_frame.paragraphs[0]
            for text, run_color, bold in [(highlight, C_HKUST, True), (suffix, C_INK, False)]:
                run = paragraph.add_run()
                run.text = text
                run.font.name = FONT_MAIN
                run.font.size = Pt(21)
                run.font.color.rgb = run_color
                run.font.bold = bold
        add_text(s9, 15.42, y, 3.80, 0.59, [(decision, 17.5, color, True, False, 0)])
    add_rule(s9, 10.31, 6.54, 8.72, 0.014)
    add_annotation(s9, 10.22, 6.93, 9.00, 2.40, "Static24: wrong answer in 23 tokens",
                   "The model stops after the first multiplication and outputs 18 seconds. "
                   "That premature stop shortens the measured request.", color=C_RED, heading_size=19.5)
    set_notes(s9, notes.get(9, ""))

    # =========================================================================
    # SLIDE 10: FOUR-GEAR MULTI-SKIP
    # =========================================================================
    s10 = clone_hkust_content_slide(prs, tpl_content,
                                    "Binary routing vs four execution depths", "6:12–6:50", 10)
    add_picture_fit(s10, FIGURES / "multigear-depth.png", 0.58, 1.40, 9.75, 7.20)
    add_picture_fit(s10, ASSETS / "fig_multigear_mix.png", 10.50, 1.46, 8.90, 6.93)
    add_caption(s10, "Four gears gained 4.87 pp over same-checkpoint binary and 1.12 pp over independent binary "
                     "(95% CI −2.55 to +4.68). In a separate 160-problem test, four gears ran 268 ms/problem faster than forced 24L.")
    set_notes(s10, notes.get(10, ""))

    # =========================================================================
    # SLIDE 11: 9B MULTI-DOMAIN SCALING
    # =========================================================================
    s11 = clone_hkust_content_slide(prs, tpl_content,
                                    "9B results across math, coding and science", "6:50–7:25", 11)
    add_picture_fit(s11, ASSETS / "fig_9b_multidomain.png", 0.58, 1.38, 18.84, 7.36)
    add_caption(s11, "On 4,337 competition problems, Dynamic-full scored 41.87% vs 40.72% for Native32. "
                     "Across the STEM benchmarks, it trailed Native32 by 3.6–4.5 pp.")
    set_notes(s11, notes.get(11, ""))

    # =========================================================================
    # SLIDE 12: SYSTEMS CO-DESIGN (E2E GFX90A VS 4090 & ROLLOUT OFFLOAD)
    # =========================================================================
    s12 = clone_hkust_content_slide(prs, tpl_content,
                                    "Training throughput and local rollout generation", "7:25–7:55", 12)
    add_systems_diagram(s12)
    add_caption(s12, "The rollout pipeline produced 197,500 traces, with ~99% generated on local GPUs "
                     "and ~1,400 API fallback traces.")
    set_notes(s12, notes.get(12, ""))

    # =========================================================================
    # SLIDE 13: REGIME BOUNDARY I - CAP=1024 CONTINUATION
    # =========================================================================
    s13 = clone_hkust_content_slide(prs, tpl_content,
                                    "What changes when we raise the token cap?", "7:55–8:32", 13)
    add_picture_fit(s13, ASSETS / "fig_cap1024_decay.png", 0.58, 1.42, 18.84, 7.55)
    add_caption(s13, "At a 1,024-token cap, Dynamic-online still led Static24 by 8.05 pp. "
                     "Only 5.4% of its newly finished answers were correct, vs 23.9% for Dynamic-full.")
    set_notes(s13, notes.get(13, ""))

    # =========================================================================
    # SLIDE 14: REGIME BOUNDARY II - THREE NEGATIVE CONTROLS
    # =========================================================================
    s14 = clone_hkust_content_slide(prs, tpl_content,
                                    "Where layer skipping breaks down", "8:32–9:02", 14)

    add_picture_fit(s14, ASSETS / "fig_negative_controls.png", 0.54, 1.47, 18.91, 6.85)
    add_annotation(s14, 0.71, 8.31, 5.83, 1.46, "0.8B math (400 problems)",
                   "The retrofit changed both the upper-layer weights and their state.", heading_size=18.0, body_size=16.0)
    add_annotation(s14, 7.01, 8.31, 5.83, 1.46, "Held-out prose (250M)",
                   "At matched depth, dynamic routing used more bits per byte.", heading_size=18.0, body_size=16.0)
    add_annotation(s14, 13.31, 8.31, 5.88, 1.46, "Gemma 4 E4B",
                   "Each decode step was faster, but the model generated over 3× as many tokens.",
                   heading_size=18.0, body_size=16.0)
    set_notes(s14, notes.get(14, ""))

    # =========================================================================
    # SLIDE 15: CONCLUSIONS, ELASTIC SERVING & NEXT STEPS
    # =========================================================================
    s15 = clone_hkust_content_slide(prs, tpl_content,
                                    "Conclusions and next experiments", "9:02–9:35", 15)
    add_serving_diagram(s15)
    add_annotation(s15, 12.25, 2.16, 7.24, 3.02, "Where binary routing falls short",
                   "On 9B competition problems, online routing retained 59.7% of full-depth accuracy. "
                   "Higher serving batches need kernels for mixed execution depths.", heading_size=26.0, body_size=22.0)
    add_annotation(s15, 12.25, 5.73, 7.24, 3.02, "Next experiments",
                   "Test four depths on 9B and extend distillation to long competition chains. "
                   "Measure latency and answer quality under batched serving.", heading_size=26.0, body_size=22.0)
    set_notes(s15, notes.get(15, ""))

    # =========================================================================
    # SLIDE 16: UNNUMBERED REFERENCES SLIDE
    # =========================================================================
    s16 = clone_hkust_content_slide(prs, tpl_content,
                                    "References", "", "References")

    refs_left = [
        ("• [Graves, 2016] Adaptive Computation Time for RNNs. arXiv:1603.08983.", 16.5, C_INK, False, False, 8),
        ("• [Fan et al., ICLR'20] LayerDrop: Structured Dropout on Demand.", 16.5, C_INK, False, False, 8),
        ("• [Schuster et al., NeurIPS'22] CALM: Confident Adaptive LM.", 16.5, C_INK, False, False, 8),
        ("• [Del Corro et al., 2023] SkipDecode: Autoregressive Skip Decoding.", 16.5, C_INK, False, False, 8),
        ("• [Gu & Dao, 2023] Mamba: Linear-Time Selective State Spaces.", 16.5, C_INK, False, False, 8),
        ("• [Lieber et al., 2024] Jamba: Hybrid Transformer-Mamba LM.", 16.5, C_INK, False, False, 8),
        ("• [Raposo et al., 2024] Mixture-of-Depths: Dynamic Compute in LMs.", 16.5, C_INK, False, False, 0),
    ]
    refs_right = [
        ("• [Elhoushi et al., ACL'24] LayerSkip: Early Exit & Self-Speculative.", 16.5, C_INK, False, False, 8),
        ("• [Sun et al., NeurIPS'24] YOCO: You Only Cache Once.", 16.5, C_INK, False, False, 8),
        ("• [Qiao et al., 2024] SwiftKV: Knowledge-Preserving Generation.", 16.5, C_INK, False, False, 8),
        ("• [Li et al., ICML'24] EAGLE: Feature-Level Speculative Sampling.", 16.5, C_INK, False, False, 8),
        ("• [Yang et al., ICLR'25] Gated Delta Networks: Delta Rule Mamba2.", 16.5, C_INK, False, False, 8),
        ("• [Qwen Team, 2026] Qwen3.5: Towards Native Multimodal Agents.", 16.5, C_INK, False, False, 8),
        ("• [Benchmarks] GSM8K, MATH, OlympiadBench, EvalPlus, SciBench, GPQA.", 16.5, C_INK, False, False, 0),
    ]
    add_text(s16, 0.72, 2.08, 8.94, 6.66, refs_left)
    add_text(s16, 10.26, 2.08, 8.98, 6.66, refs_right)
    evidence_count = len(json.loads((EVIDENCE / "manifest.json").read_text(encoding="utf-8"))["entries"])
    add_caption(s16, f"Reproducibility: docs/report/evidence/manifest.json ({evidence_count} SHA256-verified records).")
    set_notes(s16, notes.get(16, ""))

    # Remove unused original Template Slides 2 and 3 (indices 2 then 1)
    remove_slide(prs, 2)
    remove_slide(prs, 1)

    prs.save(str(OUT_PPTX))
    print(f"Saved HKUST(GZ)-branded {OUT_PPTX} ({len(prs.slides)} slides)")
    return OUT_PPTX


# ---------------------------------------------------------------------------
# Pure-Python PPTX Geometry Auditor & 1920x1080 Visual Renderer -> PNG + PDF
# ---------------------------------------------------------------------------
FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _rgb_tuple(color_format, default=(21, 37, 54)):
    try:
        rgb = color_format.rgb
        return (rgb[0], rgb[1], rgb[2])
    except Exception:
        return default


def _load_font(size_px, bold=False, mono=False):
    path = FONT_MONO_PATH if mono else (FONT_BOLD_PATH if bold else FONT_REG_PATH)
    return ImageFont.truetype(path, max(10, int(round(size_px))))


def _draw_connector(draw, connector, sx, sy, pt_to_px):
    start = (connector.begin_x.inches * sx, connector.begin_y.inches * sy)
    end = (connector.end_x.inches * sx, connector.end_y.inches * sy)
    dx, dy = end[0] - start[0], end[1] - start[1]
    distance = hypot(dx, dy)
    if not distance:
        return
    ux, uy = dx / distance, dy / distance
    width = max(1, round((connector.line.width or Pt(1)).pt * pt_to_px))
    color = _rgb_tuple(connector.line.color) + (255,)
    if connector.line.dash_style == MSO_LINE_DASH_STYLE.DASH:
        dash = 4 * width
        for begin in range(0, ceil(distance), dash * 2):
            finish = min(begin + dash, distance)
            draw.line([(start[0] + ux * begin, start[1] + uy * begin),
                       (start[0] + ux * finish, start[1] + uy * finish)], fill=color, width=width)
    else:
        draw.line([start, end], fill=color, width=width)

    if connector._element.xpath("./p:spPr/a:ln/a:tailEnd[@type='triangle']"):
        length = min(5 * width, distance)
        base = (end[0] - ux * length, end[1] - uy * length)
        half_width = 2 * width
        draw.polygon([end, (base[0] - uy * half_width, base[1] + ux * half_width),
                      (base[0] + uy * half_width, base[1] - ux * half_width)], fill=color)


def _draw_throughput_preview(draw, chart, bounds, pt_to_px):
    """Render the native bar charts in the project’s static Pillow preview."""
    x1, y1, x2, y2 = bounds
    plot = chart.plots[0]
    series = chart.series[0]
    categories = [category.label for category in plot.categories]
    values = series.values
    formats = {"0.0%": (".1%", ""), '0.0"k"': (".1f", "k"), "#,##0": (",.0f", "")}
    numeric_format, suffix = formats[plot.data_labels.number_format]
    labels = [format(value, numeric_format) + suffix for value in values]
    category_font = _load_font(chart.category_axis.tick_labels.font.size.pt * pt_to_px)
    value_font = _load_font(plot.data_labels.font.size.pt * pt_to_px, bold=True)
    bar_left = x1 + max(draw.textlength(label, font=category_font) for label in categories) + 32
    bar_span = x2 - bar_left - max(draw.textlength(label, font=value_font) for label in labels) - 20
    if plot.data_labels.position == XL_LABEL_POSITION.CENTER:
        position = (SYSTEMS_BASELINE_X - SYSTEMS_CHART_BOUNDS[0]) / SYSTEMS_CHART_BOUNDS[2]
        guide_x = x1 + position * (x2 - x1)
        bar_span = (guide_x - bar_left) * chart.value_axis.maximum_scale
    row_height = (y2 - y1 - 20) / len(values)
    for row, (category, value, label, point) in enumerate(zip(categories, values, labels, series.points)):
        y = y1 + 10 + (row + 0.5) * row_height
        bar_end = bar_left + bar_span * value / chart.value_axis.maximum_scale
        color = _rgb_tuple(point.format.fill.fore_color) + (255,)
        draw.text((bar_left - 12, y), category, font=category_font, fill=(21, 37, 54), anchor="rm")
        draw.rectangle((bar_left, y - 0.27 * row_height, bar_end, y + 0.27 * row_height), fill=color)
        if plot.data_labels.position == XL_LABEL_POSITION.CENTER:
            draw.text(((bar_left + bar_end) / 2, y), label, font=value_font, fill=(255, 255, 255), anchor="mm")
        else:
            draw.text((bar_end + 8, y), label, font=value_font, fill=(2, 56, 120), anchor="lm")


def render_and_audit_pptx(pptx_path, preview_dir, pdf_out=None):
    prs = Presentation(str(pptx_path))
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)

    W_PX, H_PX = 1920, 1080
    sx = W_PX / prs.slide_width.inches
    sy = H_PX / prs.slide_height.inches
    pt_to_px = sy / 72.0

    issues = []
    rendered_pages = []
    word_counts = []

    for s_idx, slide in enumerate(prs.slides, start=1):
        canvas = Image.new("RGBA", (W_PX, H_PX), (255, 255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        slide_words = 0

        for shp in slide.shapes:
            x = shp.left.inches
            y = shp.top.inches
            w = shp.width.inches
            h = shp.height.inches
            if x < -0.05 or y < -0.05 or x + w > SLIDE_W + 0.08 or y + h > SLIDE_H + 0.08:
                issues.append(f"Slide {s_idx}: shape '{shp.name}' out of bounds ({x:.2f},{y:.2f},{w:.2f},{h:.2f})")

            x1, y1 = int(round(x * sx)), int(round(y * sy))
            x2, y2 = int(round((x + w) * sx)), int(round((y + h) * sy))
            xml_str = etree.tostring(shp._element, encoding="unicode")

            if shp.shape_type == MSO_SHAPE_TYPE.LINE:
                _draw_connector(draw, shp, sx, sy, pt_to_px)
                continue
            if shp.has_chart and shp.name in {"Training data by snapshot", "9B DP4 input positions per second",
                                               "Tuned MI250 throughput relative to RTX 4090"}:
                _draw_throughput_preview(draw, shp.chart, (x1, y1, x2, y2), pt_to_px)
                continue

            # 1. Picture or blipFill vector logo shape (e.g. HKUST(GZ) official logos)
            blips = shp._element.xpath(".//a:blip[@r:embed]")
            if shp.shape_type == 13 or blips:
                if shp.shape_type == 13:
                    blob = shp.image.blob
                else:
                    rId = blips[0].get(qn("r:embed"))
                    blob = slide.part.rels[rId].target_part.blob
                im = Image.open(BytesIO(blob)).convert("RGBA")
                im = im.resize((max(1, x2 - x1), max(1, y2 - y1)), Image.Resampling.LANCZOS)
                canvas.alpha_composite(im, (max(0, x1), max(0, y1)))
                continue

            # 2. HKUSTGZ Freeform / Custom Geometry (top header bar 133;p16 or cover wave 92;p13)
            if shp.name == "Google Shape;133;p16":
                draw.rectangle([x1, y1, x2, y2], fill=(2, 56, 120, 255))
                continue
            if shp.name == "Google Shape;92;p13":
                # Subtle translucent wave accent on cover bottom
                pts = []
                for px_i in range(0, W_PX + 1, 20):
                    t = px_i / W_PX
                    wy = y1 + int((y2 - y1) * (0.85 * np.sin(np.pi * t) ** 1.4)) if "np" in globals() else y1 + 80
                    pts.append((px_i, wy))
                import math
                pts_top = [(px_i, y1 + int((y2 - y1) * 0.85 * (math.sin(math.pi * px_i / W_PX) ** 1.5)))
                           for px_i in range(0, W_PX + 20, 20)]
                pts_bot = [(px_i, y + 26) for (px_i, y) in reversed(pts_top)]
                draw.polygon(pts_top + pts_bot, fill=(2, 56, 120, 40))
                continue

            # 3. Table
            if shp.has_table:
                tbl = shp.table
                total_h = y2 - y1
                row_h = total_h / len(tbl.rows)
                for ri, row in enumerate(tbl.rows):
                    cx = x1
                    ry1 = int(round(y1 + ri * row_h))
                    ry2 = int(round(y1 + (ri + 1) * row_h))
                    for ci, col in enumerate(tbl.columns):
                        cw = int(round(col.width.inches * sx))
                        cell = tbl.cell(ri, ci)
                        fc = _rgb_tuple(cell.fill.fore_color, (255, 255, 255))
                        draw.rectangle([cx, ry1, cx + cw, ry2], fill=fc + (255,), outline=(203, 213, 225, 255), width=1)
                        p = cell.text_frame.paragraphs[0]
                        txt = cell.text.strip()
                        slide_words += len(txt.split())
                        if p.runs:
                            r0 = p.runs[0]
                            sz = (r0.font.size.pt if r0.font.size else 16.5) * pt_to_px
                            bold = bool(r0.font.bold)
                            tc = _rgb_tuple(r0.font.color, (21, 37, 54))
                        else:
                            sz, bold, tc = 16.5 * pt_to_px, False, (21, 37, 54)
                        fnt = _load_font(sz, bold=bold)
                        bb = draw.textbbox((0, 0), txt, font=fnt)
                        tw, th = bb[2] - bb[0], bb[3] - bb[1]
                        tx = cx + 16 if ci == 0 else cx + max(4, (cw - tw) // 2)
                        ty = ry1 + max(2, (ry2 - ry1 - th) // 2)
                        draw.text((tx, ty), txt, font=fnt, fill=tc + (255,))
                        cx += cw
                continue

            # 4. Thin line / AutoShape fill & border
            if shp.name == "Shape 17":
                draw.line([(x1, y1), (x2, y1)], fill=(223, 230, 237, 255), width=2)
                continue

            if hasattr(shp, "fill") and shp.fill.type == 1:
                fc = _rgb_tuple(shp.fill.fore_color, (245, 248, 251)) + (255,)
                ec = None
                lw = 1
                try:
                    if shp.line and shp.line.fill.type == 1:
                        ec = _rgb_tuple(shp.line.color, (223, 230, 237)) + (255,)
                        lw = max(1, int(round((shp.line.width.pt if shp.line.width else 1.2) * pt_to_px)))
                except Exception:
                    pass
                is_round = getattr(shp, "auto_shape_type", None) == MSO_SHAPE.ROUNDED_RECTANGLE
                if is_round and (y2 - y1) > 20:
                    draw.rounded_rectangle([x1, y1, x2, y2], radius=14, fill=fc, outline=ec, width=lw)
                else:
                    draw.rectangle([x1, y1, x2, y2], fill=fc, outline=ec, width=lw)

            # 5. Text frame
            if shp.has_text_frame and shp.text.strip():
                tf = shp.text_frame
                pad_x = int(round((tf.margin_left.inches if tf.margin_left else 0.08) * sx))
                pad_y = int(round((tf.margin_top.inches if tf.margin_top else 0.05) * sy))
                avail_w = max(20, (x2 - x1) - 2 * pad_x)
                avail_h = max(10, (y2 - y1) - 2 * pad_y)

                rendered_lines = []
                for p in tf.paragraphs:
                    full_txt = "".join(r.text for r in p.runs) if p.runs else p.text
                    if not full_txt.strip():
                        continue
                    slide_words += len(full_txt.split())
                    r0 = p.runs[0] if p.runs else None
                    sz_pt = (r0.font.size.pt if (r0 and r0.font.size) else 16.0)
                    sz_px = sz_pt * pt_to_px
                    bold = bool(r0.font.bold) if r0 else False
                    mono = (r0.font.name == FONT_MONO) if (r0 and r0.font.name) else False
                    col = _rgb_tuple(r0.font.color, (21, 37, 54)) if r0 else (21, 37, 54)
                    fnt = _load_font(sz_px, bold=bold, mono=mono)
                    sp_after = int(round((p.space_after.pt if p.space_after else 3.0) * pt_to_px))
                    align = p.alignment

                    for raw_line in full_txt.split("\n"):
                        words = raw_line.split(" ")
                        cur = ""
                        for word in words:
                            cand = word if not cur else cur + " " + word
                            bb = draw.textbbox((0, 0), cand, font=fnt)
                            if (bb[2] - bb[0]) <= avail_w or not cur:
                                cur = cand
                            else:
                                rendered_lines.append((cur, fnt, col, align, 3))
                                cur = word
                        if cur:
                            rendered_lines.append((cur, fnt, col, align, sp_after))

                total_text_h = 0
                line_metrics = []
                for ltxt, lfnt, lcol, lalign, lsp in rendered_lines:
                    bb = draw.textbbox((0, 0), ltxt, font=lfnt)
                    lh = max(int(lfnt.size * 1.18), bb[3] - bb[1])
                    lw_px = bb[2] - bb[0]
                    line_metrics.append((ltxt, lfnt, lcol, lalign, lw_px, lh, lsp))
                    total_text_h += lh + lsp

                if total_text_h > avail_h + 16:
                    issues.append(
                        f"Slide {s_idx}: text overflow in '{shp.text.splitlines()[0][:36]}' "
                        f"({total_text_h}px > {avail_h}px)"
                    )

                if tf.vertical_anchor == MSO_ANCHOR.MIDDLE:
                    cy = y1 + pad_y + max(0, (avail_h - total_text_h) // 2)
                else:
                    cy = y1 + pad_y

                for ltxt, lfnt, lcol, lalign, lw_px, lh, lsp in line_metrics:
                    if lalign == PP_ALIGN.CENTER:
                        cx = x1 + pad_x + max(0, (avail_w - lw_px) // 2)
                    elif lalign == PP_ALIGN.RIGHT:
                        cx = x2 - pad_x - lw_px
                    else:
                        cx = x1 + pad_x
                    draw.text((cx, cy), ltxt, font=lfnt, fill=lcol + (255,))
                    cy += lh + lsp

        rgb_page = canvas.convert("RGB")
        word_counts.append((s_idx, slide_words))
        out_png = preview_dir / f"pptx_slide_{s_idx:02d}.png"
        rgb_page.save(out_png)
        rendered_pages.append(rgb_page)

    if pdf_out:
        rendered_pages[0].save(
            str(pdf_out), "PDF", resolution=144.0,
            save_all=True, append_images=rendered_pages[1:],
        )
        print(f"Saved matching visual PDF to {pdf_out}")

    print("Visible text words per slide (incl. header/footer ~22w):", word_counts)
    print(f"Geometry/overflow audit issues: {len(issues)}")
    for iss in issues:
        print("  ISSUE:", iss)
    return issues


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview-dir", type=Path, default=None)
    ap.add_argument("--export-pdf", action="store_true")
    args = ap.parse_args()

    pptx_file = build_deck()
    if args.preview_dir:
        issues = render_and_audit_pptx(
            pptx_file,
            args.preview_dir,
            pdf_out=OUT_PDF if args.export_pdf else None,
        )
        if issues:
            raise SystemExit(1)

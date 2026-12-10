"""Build the native editable 16:9 HKUST(GZ)-branded PowerPoint deck
(SkipLLM_Slides_Siming_HUANG.pptx) directly from docs/HKUSTGZ.pptx (20.0" x 11.25"),
audit all slide geometries/text bounds, and render 1920x1080 preview PNGs + matching PDF.
"""

import argparse
import copy
import json
import re
from io import BytesIO
from pathlib import Path

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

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
C_BLUE_BG = RGBColor(0xE8, 0xF0, 0xF9)
C_AMBER_BG = RGBColor(0xFD, 0xF3, 0xE6)
C_RED_BG = RGBColor(0xFD, 0xED, 0xEC)
C_BORDER = RGBColor(0xDF, 0xE6, 0xED)  # Official HKUSTGZ.pptx divider gray

FONT_MAIN = "Arial"
FONT_MONO = "Consolas"


def parse_speaker_notes():
    """Extract per-slide bilingual synopsis + spoken script from speaker-script.md."""
    if not SCRIPT_MD.exists():
        return {}
    raw = SCRIPT_MD.read_text(encoding="utf-8")
    sections = re.split(r"^##\s+", raw, flags=re.M)
    notes = {}
    for sec in sections[1:]:
        head = sec.splitlines()[0]
        m = re.match(r"Slide\s+(\d+)\b", head)
        if m:
            notes[int(m.group(1))] = "## " + sec.strip()
        elif head.startswith("Appendix Slide"):
            notes[16] = "## " + sec.strip()
    return notes


def set_notes(slide, text):
    if not text:
        return
    tf = slide.notes_slide.notes_text_frame
    tf.text = text


def remove_slide(prs, index):
    sldIdLst = prs.slides._sldIdLst
    sldId = list(sldIdLst)[index]
    rId = sldId.rId
    prs.part.drop_rel(rId)
    sldIdLst.remove(sldId)


def add_rect(slide, x, y, w, h, fill=C_LIGHT, line=C_BORDER, lw=1.3, rounded=True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        try:
            shp.adjustments[0] = 0.04
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(lw)
    return shp


def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """lines: list of tuples (text, size_pt, color_rgb, bold, italic, space_after_pt) or dicts."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(0.09)
    tf.margin_right = Inches(0.09)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.06)

    for idx, item in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        if isinstance(item, dict):
            runs = item.get("runs", [])
            p.space_after = Pt(item.get("space_after", 4))
            for r_txt, r_sz, r_col, r_bold, r_mono in runs:
                run = p.add_run()
                run.text = r_txt
                run.font.name = FONT_MONO if r_mono else FONT_MAIN
                run.font.size = Pt(r_sz)
                run.font.color.rgb = r_col
                run.font.bold = r_bold
        else:
            txt, sz, col, bold, italic, sp = item
            p.space_after = Pt(sp)
            run = p.add_run()
            run.text = txt
            run.font.name = FONT_MAIN
            run.font.size = Pt(sz)
            run.font.color.rgb = col
            run.font.bold = bold
            run.font.italic = italic
    return tb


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
    add_rect(sl, 3.60, 0.25, 0.025, 0.61, fill=RGBColor(0x6C, 0x8E, 0xB8), line=None, rounded=False)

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


def add_takeaway(slide, text):
    add_rect(slide, 0.60, 9.52, SLIDE_W - 1.20, 0.82, fill=C_TEAL_BG, line=C_TEAL, lw=1.8, rounded=True)
    add_text(slide, 0.80, 9.56, SLIDE_W - 1.60, 0.74,
             [{"runs": [("Key Insight:  ", 17.5, C_TEAL, True, False),
                        (text, 17.5, C_INK, False, False)], "space_after": 0}],
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)


def add_kpi_card(slide, x, y, w, h, big_val, title, sub, accent=C_TEAL, bg=C_LIGHT):
    add_rect(slide, x, y, w, h, fill=bg, line=accent, lw=2.0, rounded=True)
    add_text(slide, x + 0.14, y + 0.10, w - 0.28, h - 0.20, [
        (big_val, 33.0, accent, True, False, 4),
        (title, 17.5, C_INK, True, False, 3),
        (sub, 14.8, C_SLATE, False, False, 0),
    ], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def add_pill(slide, x, y, w, h, head, body, accent=C_HKUST, bg=C_LIGHT):
    add_rect(slide, x, y, w, h, fill=bg, line=accent, lw=1.7, rounded=True)
    add_text(slide, x + 0.15, y + 0.08, w - 0.30, h - 0.16, [
        (head, 17.0, accent, True, False, 3),
        (body, 15.0, C_INK, False, False, 0),
    ], align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)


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

    # 3 crisp hero KPI cards above the official HKUST(GZ) wave curve (y=8.24")
    add_kpi_card(tpl_cover, 1.35, 6.08, 5.50, 1.92, "1.30–1.32× E2E",
                 "RTX 4090 batch=1 Speedup", "4B 1.320× · 9B 1.304× (1.332×/tok)", C_TEAL, C_TEAL_BG)
    add_kpi_card(tpl_cover, 7.25, 6.08, 5.50, 1.92, "+6.3 to +18.2 pp",
                 "Over Equal-Depth Static", "Paired 95% CI > 0 across 3 scales", C_HKUST, C_BLUE_BG)
    add_kpi_card(tpl_cover, 13.15, 6.08, 5.50, 1.92, "No Math/Code Tax",
                 "Full Matches Native on Math & Code", "4B +0.75 pp · 9B Math +1.15 pp", C_AMBER, C_AMBER_BG)
    set_notes(tpl_cover, notes.get(1, ""))

    # =========================================================================
    # SLIDE 2: MOTIVATION
    # =========================================================================
    s2 = clone_hkust_content_slide(prs, tpl_content,
                                   "Motivation: Uneven CoT Compute vs. Hybrid State Barrier", "0:38–1:22", 2)
    add_picture_fit(s2, ASSETS / "fig_motivation_hybrid.png", 0.58, 1.32, 12.35, 7.95)

    add_pill(s2, 13.18, 1.42, 6.20, 2.35,
             "1 · Memory-Bound Decode",
             "batch=1 reads 100% weights every token—even trivial syntax.",
             C_HKUST, C_BLUE_BG)
    add_pill(s2, 13.18, 4.10, 6.20, 2.35,
             "2 · Static Pruning Fails",
             "Fixed 24L cuts hard RHS arithmetic & #### copies equally.",
             C_AMBER, C_AMBER_BG)
    add_pill(s2, 13.18, 6.78, 6.20, 2.35,
             "3 · Hybrid State Barrier",
             "Stateless Shared-KV collapses 0.8B math 36% → 7% (-29 pp).",
             C_RED, C_RED_BG)
    add_takeaway(s2, "SkipLLM skips middle layers on ~70% routine tokens while freezing GDN & KV states intact.")
    set_notes(s2, notes.get(2, ""))

    # =========================================================================
    # SLIDE 3: POSITIONING MATRIX & 3 HYPOTHESES
    # =========================================================================
    s3 = clone_hkust_content_slide(prs, tpl_content,
                                   "Positioning & Three Falsifiable Hypotheses", "1:22–2:02", 3)

    rows_data = [
        ["Paradigm", "1-Pass batch=1", "Non-Monotonic", "Hybrid GDN+KV", "No Verify Pass", "Wall Speedup"],
        ["Early Exit (CALM / SkipDecode)", "✓", "✗  (monotonic)", "✗  (missing KV)", "✓", "~"],
        ["Batch MoD (Raposo'24)", "✗  (batch top-k)", "✓", "✗  (from scratch)", "✓", "~"],
        ["Shared-KV (YOCO / SwiftKV)", "✓", "✗  (fixed depth)", "✗  (-29 pp pilot)", "✓", "✓"],
        ["Speculative (LayerSkip / EAGLE)", "~", "✓", "✓", "✗  (32L verify)", "✓"],
        ["SkipLLM (Ours)", "✓  Single pass", "✓  Any step", "✓  State-frozen", "✓  Zero verify", "✓  1.30–1.32× E2E"],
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

    add_pill(s3, 0.60, 6.88, 6.04, 2.30,
             "H1 · Parity & Equal-Cost Gain",
             "100% cache parity; beats static pruning with no Math/Code tax.",
             C_HKUST, C_BLUE_BG)
    add_pill(s3, 6.98, 6.88, 6.04, 2.30,
             "H2 · Semantic Routing",
             "KL router targets new RHS arithmetic vs. #### copies (31–35×).",
             C_TEAL, C_TEAL_BG)
    add_pill(s3, 13.36, 6.88, 6.04, 2.30,
             "H3 · Multi-Gear Buffer",
             "Nested 20/24/28/32L bridges the 12-layer binary cliff.",
             C_AMBER, C_AMBER_BG)
    add_takeaway(s3, "First single-pass token-level router preserving hybrid DeltaNet & KV states at batch=1.")
    set_notes(s3, notes.get(3, ""))

    # =========================================================================
    # SLIDE 4: ARCHITECTURE SCHEMATIC
    # =========================================================================
    s4 = clone_hkust_content_slide(prs, tpl_content,
                                   "Architecture: State-Frozen Bypass & Four-Gear Nesting", "2:02–2:50", 4)
    add_picture_fit(s4, ASSETS / "fig_arch_multigear.png", 0.58, 1.30, 18.84, 6.72)

    add_pill(s4, 0.60, 8.16, 6.04, 1.15,
             "In-Place State Freeze", "Shallow steps hold S_i = S_{i-1} & Conv4 frozen", C_TEAL, C_TEAL_BG)
    add_pill(s4, 6.98, 8.16, 6.04, 1.15,
             "Global RoPE Phase p_i", "Resumed Middle & Tail rotate at true index p_i", C_HKUST, C_BLUE_BG)
    add_pill(s4, 13.36, 8.16, 6.04, 1.15,
             "Cycle-Aligned Budget", "4-layer blocks keep 3:1 GDN:Attn at E[L] ≈ 23.6L", C_AMBER, C_AMBER_BG)
    add_takeaway(s4, "Freezing skipped recurrent states + true global RoPE enables non-monotonic depth switching.")
    set_notes(s4, notes.get(4, ""))

    # =========================================================================
    # SLIDE 5: TRAINING - GATHER-SCATTER & KL SELF-DISTILLATION
    # =========================================================================
    s5 = clone_hkust_content_slide(prs, tpl_content,
                                   "Training: Sample-Isolated Gather–Scatter & Top-64 KL", "2:50–3:32", 5)
    add_picture_fit(s5, ASSETS / "fig_gather_scatter.png", 0.58, 1.30, 18.84, 6.72)

    add_pill(s5, 0.60, 8.16, 6.04, 1.15,
             "100% FP32 Decode Parity", "Matches sequential cache across 1,383 steps", C_HKUST, C_BLUE_BG)
    add_pill(s5, 6.98, 8.16, 6.04, 1.15,
             "Top-64 + Tail-Bucket KL", "Supervises router without step labels or VRAM blowup", C_AMBER, C_AMBER_BG)
    add_pill(s5, 13.36, 8.16, 6.04, 1.15,
             "Stage-1 Seam Warmup", "300 frozen-Writer steps avoid -6.5 pp gradient shock", C_TEAL, C_TEAL_BG)
    add_takeaway(s5, "Gather–Scatter trains stateful dynamic routing in parallel with zero token-by-token loops.")
    set_notes(s5, notes.get(5, ""))

    # =========================================================================
    # SLIDE 6: EXPERIMENTAL SETUP
    # =========================================================================
    s6 = clone_hkust_content_slide(prs, tpl_content,
                                   "Setup: Decontaminated CoT Scaling & Four-Arm Protocol", "3:32–4:06", 6)
    add_picture_fit(s6, ASSETS / "fig_data_four_arm.png", 0.58, 1.30, 18.84, 6.72)

    add_pill(s6, 0.60, 8.16, 6.04, 1.15,
             "Pre-Registered τ* Lock", "Thresholds locked on sub-val before test unsealing", C_TEAL, C_TEAL_BG)
    add_pill(s6, 6.98, 8.16, 6.04, 1.15,
             "Data Hygiene Audit", "265 wrong-key & 805 MCQ items removed; 0 overlap", C_HKUST, C_BLUE_BG)
    add_pill(s6, 13.36, 8.16, 6.04, 1.15,
             "Paired Statistical Rigor", "10k-bootstrap 95% CI + exact two-sided McNemar", C_AMBER, C_AMBER_BG)
    add_takeaway(s6, "All four arms share identical verified data streams, token caps, and isolated hardware.")
    set_notes(s6, notes.get(6, ""))

    # =========================================================================
    # SLIDE 7: MAIN RESULTS I - SEALED 6,101 TEST & MULTI-SCALE FOREST PLOT
    # =========================================================================
    s7 = clone_hkust_content_slide(prs, tpl_content,
                                   "Main Results I: Sealed 6,101-Item Test & Multi-Scale Gain", "4:06–4:50", 7)
    add_picture_fit(s7, FIGURES / "paired-accuracy.png", 0.55, 1.32, 10.45, 6.68)
    add_picture_fit(s7, ASSETS / "fig_v3_bars.png", 11.15, 1.30, 8.28, 6.68)

    acc_08_onl = v3_08["dynamic-online"]["new_acc"] * 100
    acc_08_sta = v3_08["static18"]["new_acc"] * 100
    acc_4b_onl = v3_4b["dynamic-online"]["new_acc"] * 100
    acc_4b_sta = v3_4b["static24"]["new_acc"] * 100
    acc_4b_ful = v3_4b["dynamic-full"]["new_acc"] * 100
    acc_4b_nat = v3_4b["native32"]["new_acc"] * 100

    add_pill(s7, 0.60, 8.14, 6.04, 1.18,
             "0.8B Sealed Test (+6.33 pp)",
             f"{acc_08_onl:.2f}% @ 17.55L vs Static18 {acc_08_sta:.2f}% (p = 4×10⁻²⁵)",
             C_TEAL, C_TEAL_BG)
    add_pill(s7, 6.98, 8.14, 6.04, 1.18,
             "4B Sealed Test (+11.05 pp)",
             f"{acc_4b_onl:.2f}% @ 23.65L vs Static24 {acc_4b_sta:.2f}% (+674 net wins)",
             C_TEAL, C_TEAL_BG)
    add_pill(s7, 13.36, 8.14, 6.04, 1.18,
             "No Math Full-Depth Tax",
             f"4B Full {acc_4b_ful:.2f}% vs Native {acc_4b_nat:.2f}% (+1.42 pp MATH)",
             C_HKUST, C_BLUE_BG)
    add_takeaway(s7, "Hypothesis H1 confirmed: consistent equal-depth dominance across scales with no math capacity tax.")
    set_notes(s7, notes.get(7, ""))

    # =========================================================================
    # SLIDE 8: MAIN RESULTS II - UNSEEN COMPETITIONS & RTX 4090 SPEEDUP
    # =========================================================================
    s8 = clone_hkust_content_slide(prs, tpl_content,
                                   "Main Results II: Unseen Competitions & RTX 4090 Speedup", "4:50–5:30", 8)
    add_picture_fit(s8, FIGURES / "competition-latency.png", 0.58, 1.35, 11.15, 7.95)

    add_kpi_card(s8, 11.98, 1.42, 7.42, 2.42, "1.320× E2E (4B)",
                 "8.95s vs Native32 11.82s (Faster than S24 9.06s)", "+10.0 pp MATH-500 · +4.36 pp on 4,337 items", C_TEAL, C_TEAL_BG)
    add_kpi_card(s8, 11.98, 4.14, 7.42, 2.42, "+7.91 pp @ 9B",
                 "4,337 Unseen Competition Panel", "Online 25.02% vs Static24 17.11% (nearly 2× 4B gain)", C_HKUST, C_BLUE_BG)
    add_kpi_card(s8, 11.98, 6.86, 7.42, 2.42, "1.304× E2E · 1.332×/t",
                 "9B vs Native32 (3.82s vs 4.98s · 28.4 vs 37.8 ms)", "+1.9% E2E vs Static24 (3.75s) due to longer traces", C_AMBER, C_AMBER_BG)
    add_takeaway(s8, "Layer savings yield 1.30–1.32× E2E (1.332×/tok) speedups vs. Native32 at near-Static24 latency.")
    set_notes(s8, notes.get(8, ""))

    # =========================================================================
    # SLIDE 9: MECHANISM - 5-ARM FALSIFICATION & COLOR-CODED TRACE
    # =========================================================================
    s9 = clone_hkust_content_slide(prs, tpl_content,
                                   "Mechanism: 5-Arm Falsification & Real 9B Token Trace", "5:30–6:12", 9)
    add_picture_fit(s9, ASSETS / "fig_5arm_routing.png", 0.58, 1.32, 8.95, 6.68)
    add_pill(s9, 0.60, 8.12, 8.90, 1.20,
             "31.3×–35.4× Semantic Separation (6,101 Test Items)",
             "First RHS result: 39.5–54.7% deep  vs.  #### copy: 1.26–1.55% deep",
             C_TEAL, C_TEAL_BG)

    # Right visual trace card
    add_rect(s9, 9.78, 1.38, 9.62, 7.94, fill=C_LIGHT, line=C_HKUST, lw=2.0, rounded=True)
    add_text(s9, 10.05, 1.52, 9.08, 1.25, [
        ("Real 9B Decode Trace (prealgebra:1678)", 20.5, C_HKUST, True, False, 4),
        ("Prompt: \"0.30 hours to walk to school. How many seconds?\"", 16.5, C_SLATE, False, True, 0),
    ])

    add_rect(s9, 10.05, 2.86, 9.08, 3.62, fill=C_WHITE, line=C_TEAL, lw=2.0, rounded=True)
    add_text(s9, 10.28, 2.96, 8.62, 0.54, [
        ("SkipLLM Online  (Exact 24.00L · 33.3% Deep · 43 tok · ✓)", 17.5, C_TEAL, True, False, 0),
    ], anchor=MSO_ANCHOR.MIDDLE)

    # Visual token chips inside Online box
    def chip(x, y, w, txt, fg, bg, ec):
        add_rect(s9, x, y, w, 0.66, fill=bg, line=ec, lw=1.5, rounded=True)
        add_text(s9, x + 0.04, y + 0.04, w - 0.08, 0.58,
                 [(txt, 15.0, fg, True, False, 0)], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    chip(10.30, 3.64, 2.30, "0.30 × 60 =", C_SLATE, C_LIGHT, C_BORDER)
    chip(12.72, 3.64, 1.35, "18  [32L]", C_WHITE, C_HKUST, C_HKUST)
    chip(14.19, 3.64, 4.66, "minutes  (new RHS → Deep)", C_HKUST, C_BLUE_BG, C_HKUST)

    chip(10.30, 4.50, 2.30, "18 × 60 =", C_SLATE, C_LIGHT, C_BORDER)
    chip(12.72, 4.50, 1.55, "108 [32L]", C_WHITE, C_HKUST, C_HKUST)
    chip(14.39, 4.50, 4.46, "0 sec  (product → Deep)", C_HKUST, C_BLUE_BG, C_HKUST)

    chip(10.30, 5.36, 3.65, "#### 1080 <eos>  [20L]", C_TEAL, C_TEAL_BG, C_TEAL)
    chip(14.08, 5.36, 4.77, "All 7 answer-copy tokens skip!", C_TEAL, C_LIGHT, C_TEAL)

    add_rect(s9, 10.05, 6.72, 9.08, 2.34, fill=C_RED_BG, line=C_RED, lw=1.8, rounded=True)
    add_text(s9, 10.28, 6.84, 8.62, 2.10, [
        ("Static24 Baseline  (Fixed 24.00L · 23 tok · ✗ Wrong)", 17.5, C_RED, True, False, 6),
        {"runs": [("0.30 hours × 60 ", 17.0, C_INK, False, True),
                  ("seconds/hour = 18  #### 18", 17.0, C_RED, True, True)], "space_after": 5},
        ("Collapses 2-step conversion → premature wrong stop biases latency!", 15.0, C_SLATE, False, True, 0),
    ])

    add_takeaway(s9, "Hypothesis H2 confirmed: KL supervision routes 32L to new arithmetic, not digit literals.")
    set_notes(s9, notes.get(9, ""))

    # =========================================================================
    # SLIDE 10: FOUR-GEAR MULTI-SKIP
    # =========================================================================
    s10 = clone_hkust_content_slide(prs, tpl_content,
                                    "Granularity: Four-Tier Nested Skipping (20 / 24 / 28 / 32L)", "6:12–6:50", 10)
    add_picture_fit(s10, FIGURES / "multigear-depth.png", 0.58, 1.34, 9.75, 7.98)
    add_picture_fit(s10, ASSETS / "fig_multigear_mix.png", 10.50, 1.34, 8.92, 5.20)

    add_kpi_card(s10, 10.55, 6.76, 4.30, 2.54, "+4.87 pp",
                 "vs. Same-Weight Binary", "72.10% @ 23.3L (= fixed 28L!)", C_TEAL, C_TEAL_BG)
    add_kpi_card(s10, 15.10, 6.76, 4.30, 2.54, "-268 ms/prob",
                 "Faster than Forced 24L", "+18.16 pp higher accuracy", C_HKUST, C_BLUE_BG)
    add_takeaway(s10, "Hypothesis H3 confirmed: 24L/28L gears cushion ~33% of tokens so <11% ever need 32L.")
    set_notes(s10, notes.get(10, ""))

    # =========================================================================
    # SLIDE 11: 9B MULTI-DOMAIN SCALING
    # =========================================================================
    s11 = clone_hkust_content_slide(prs, tpl_content,
                                    "Scaling to Qwen3.5-9B Across Math, Coding & Science", "6:50–7:25", 11)
    add_picture_fit(s11, ASSETS / "fig_9b_multidomain.png", 0.58, 1.30, 18.84, 6.18)

    add_kpi_card(s11, 0.60, 7.64, 6.04, 1.72, "+12.2 pp Code",
                 "HumanEval+ (63.4% vs 51.2%)", "Full matches Native32 within 1–3 items", C_HKUST, C_BLUE_BG)
    add_kpi_card(s11, 6.98, 7.64, 6.04, 1.72, "89.2% Retained",
                 "GPQA-Diamond (+17.7 pp)", "37.4% Online vs 19.7% Static24", C_TEAL, C_TEAL_BG)
    add_kpi_card(s11, 13.36, 7.64, 6.04, 1.72, "Math/Code Parity",
                 "9B Full +1.15 pp Math [-0.12,+2.35]", "Code 1–3 items · STEM -3.6 to -4.5 pp", C_AMBER, C_AMBER_BG)
    add_takeaway(s11, "On 4,337 competition problems, Native32 scored 40.72% and Dynamic-full scored 41.87%.")
    set_notes(s11, notes.get(11, ""))

    # =========================================================================
    # SLIDE 12: SYSTEMS CO-DESIGN (E2E GFX90A VS 4090 & ROLLOUT OFFLOAD)
    # =========================================================================
    s12 = clone_hkust_content_slide(prs, tpl_content,
                                    "Systems Scale: E2E gfx90a vs. RTX 4090 & Rollout Offload", "7:25–7:55", 12)
    add_picture_fit(s12, ASSETS / "fig_systems_offload.png", 0.58, 1.30, 18.84, 6.78)

    add_pill(s12, 0.60, 8.20, 6.04, 1.12,
             "94.5–103.1% of RTX 4090", "Single MI250 GCD E2E after gfx90a tuning", C_TEAL, C_TEAL_BG)
    add_pill(s12, 6.98, 8.20, 6.04, 1.12,
             "2.06× 9B DP4 Speedup", "1,197 → 2,460 pos/s @ ctx=4096 (60.7 GiB)", C_HKUST, C_BLUE_BG)
    add_pill(s12, 13.36, 8.20, 6.04, 1.12,
             "~2× Faster · ~99% Local", "5-node GPUs + <0.8% (1.4k) API tail rescue", C_AMBER, C_AMBER_BG)
    add_takeaway(s12, "Matching RTX 4090 per-GCD speed (2.06× 9B E2E) and 5-tier offload synthesized ~99% of 197.5k traces locally.")
    set_notes(s12, notes.get(12, ""))

    # =========================================================================
    # SLIDE 13: REGIME BOUNDARY I - CAP=1024 CONTINUATION
    # =========================================================================
    s13 = clone_hkust_content_slide(prs, tpl_content,
                                    "Regime Boundary I: Chain-Length Decay & cap=1024 Verdict", "7:55–8:32", 13)
    add_picture_fit(s13, ASSETS / "fig_cap1024_decay.png", 0.58, 1.30, 18.84, 6.58)

    add_pill(s13, 0.60, 8.06, 6.04, 1.26,
             "+8.05 pp Gain Holds @ 1,024", "Online 26.31% vs Static24 18.26% (N=4,337)", C_TEAL, C_TEAL_BG)
    add_pill(s13, 6.98, 8.06, 6.04, 1.26,
             "4.4× Finish Precision Gap", "513–1,024 completions: Full 23.9% vs Online 5.4%", C_HKUST, C_BLUE_BG)
    add_pill(s13, 13.36, 8.06, 6.04, 1.26,
             "Truncation Falsified", "Loss comes from 12L skip drift → 9B 4-gear!", C_AMBER, C_AMBER_BG)
    add_takeaway(s13, "Extra token budget cannot rescue early 12-layer skip drift—directly motivating 9B 4-gear routing.")
    set_notes(s13, notes.get(13, ""))

    # =========================================================================
    # SLIDE 14: REGIME BOUNDARY II - THREE NEGATIVE CONTROLS
    # =========================================================================
    s14 = clone_hkust_content_slide(prs, tpl_content,
                                    "Regime Boundary II: Three Diagnostic Negative Controls", "8:32–9:02", 14)

    neg_cards = [
        ("1 · Stateless Shared-KV", "36.0% → 7.0%", "-29.0 pp Math Collapse",
         "Replaced Qwen3.5-0.8B upper caches with shared prefix KV (1B FineWeb + SFT).",
         "Rule: Hybrid GDN recurrent states must be preserved.", C_RED, C_RED_BG),
        ("2 · Uniform Web Prose", "+0.0050 BPB", "Worse @ Exact 26.00L",
         "250M pretrained on 5B FineWeb tokens: worse web BPB, yet +1.0 / +2.3 pp on LAMBADA & ARC-E.",
         "Rule: Skipping requires localized token difficulty.", C_AMBER, C_AMBER_BG),
        ("3 · Cross-Cycle Sublayer Skip", "3.06× Length", "107s → 306s Wall-Clock!",
         "Skipping 8 Attention layers across cycles cuts ms/tok 8% but explodes length (11/12 → 0/12).",
         "Rule: Align full 4L hybrid cycles & measure ms/problem.", C_HKUST, C_BLUE_BG),
    ]
    for idx, (head, big, sub, body, rule, col, bg) in enumerate(neg_cards):
        cx = 0.60 + idx * 6.38
        add_rect(s14, cx, 1.48, 6.04, 7.74, fill=bg, line=col, lw=2.2, rounded=True)
        add_text(s14, cx + 0.24, 1.70, 5.56, 7.30, [
            (head, 21.0, C_INK, True, False, 16),
            (big, 42.0, col, True, False, 6),
            (sub, 19.5, col, True, False, 24),
            (body, 17.5, C_INK, False, False, 24),
            (rule, 18.0, col, True, False, 0),
        ], align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP)

    add_takeaway(s14, "Negative results bound our scope: cycle-aligned stateful models decoding uneven reasoning chains.")
    set_notes(s14, notes.get(14, ""))

    # =========================================================================
    # SLIDE 15: CONCLUSIONS, ELASTIC SERVING & NEXT STEPS
    # =========================================================================
    s15 = clone_hkust_content_slide(prs, tpl_content,
                                    "Conclusions, Limitations & Elastic Single-Ckpt Serving", "9:02–9:35", 15)
    add_picture_fit(s15, ASSETS / "fig_elastic_serving.png", 0.58, 1.36, 11.10, 5.90)

    add_rect(s15, 0.60, 7.42, 11.05, 1.90, fill=C_LIGHT, line=C_TEAL, lw=1.8, rounded=True)
    add_text(s15, 0.84, 7.50, 10.55, 1.74, [
        ("✓  H1 Verified:  1.30–1.32× E2E (1.332×/tok), +6.3–18.2 pp over static, no Math/Code tax", 16.5, C_INK, True, False, 6),
        ("✓  H2 Verified:  31–35× RHS-vs.-copy depth routing; +8.6 pp over digit rules", 16.5, C_INK, True, False, 6),
        ("✓  H3 Verified:  4-gear (20/24/28/32L) adds +4.87 pp over binary & matches 28L", 16.5, C_INK, True, False, 0),
    ], align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)

    add_pill(s15, 11.96, 1.40, 7.44, 3.80,
             "Limitations & Scope",
             "• Targets batch=1; high-batch needs ragged middle kernels\n"
             "• 1-ep 9B STEM Full trails Native by 3.6–4.5 pp; Comp retention 59.7%\n"
             "• CUDA/ROCm BF16 flips → single-card pairing · bwrap code sandbox",
             C_AMBER, C_AMBER_BG)
    add_pill(s15, 11.96, 5.52, 7.44, 3.80,
             "Next Steps",
             "• 9B four-gear (20/24/28/32L) nested routing\n"
             "• 2nd-epoch short-KL distillation for >500-tok Olympiad chains\n"
             "• Fused ragged multi-request serving kernel",
             C_HKUST, C_BLUE_BG)
    add_takeaway(s15, "SkipLLM turns one checkpoint in VRAM into an elastic accuracy–latency frontier. Thank you!")
    set_notes(s15, notes.get(15, ""))

    # =========================================================================
    # SLIDE 16: UNNUMBERED REFERENCES SLIDE
    # =========================================================================
    s16 = clone_hkust_content_slide(prs, tpl_content,
                                    "References (Excluded from 15-Slide Content Cap)", "", "References")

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
        ("• [Qwen Team, 2025] Qwen3.5 Hybrid Gated DeltaNet & Attention LMs.", 16.5, C_INK, False, False, 8),
        ("• [Benchmarks] GSM8K, MATH, OlympiadBench, EvalPlus, SciBench, GPQA.", 16.5, C_INK, False, False, 0),
    ]
    add_rect(s16, 0.60, 1.48, 9.10, 7.74, fill=C_LIGHT, line=C_BORDER, lw=1.6, rounded=True)
    add_text(s16, 0.84, 1.68, 8.62, 7.34, refs_left, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)

    add_rect(s16, 10.30, 1.48, 9.10, 7.74, fill=C_LIGHT, line=C_BORDER, lw=1.6, rounded=True)
    add_text(s16, 10.54, 1.68, 8.62, 7.34, refs_right, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)

    add_takeaway(s16, "Reproducibility Manifest: docs/report/evidence/manifest.json (88 SHA256-verified records).")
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

"""Build the 4-speaker final-presentation deck (black tiles with neon purple and blue) from presentation_4speakers.md.

Run:  uv run --no-project --with python-pptx --with "lxml<6.2" python docs/deliverables/build_slides_4p.py
Writes docs/deliverables/SuperAgent_presentation_4speakers.pptx.
Numbers: s81 (code 3e09804, hybrid+ 420 on the 4090) where new; headlines shipped score left blank (s82 running).
"""
from __future__ import annotations

import random
import re
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

OUT = Path(__file__).with_name("SuperAgent_presentation_4speakers.pptx")
# Put the four names here (shown on the closing slide), then rebuild.
SPEAKERS = {"1": "Speaker 1", "2": "Speaker 2", "3": "Speaker 3", "4": "Speaker 4"}

# ---------------------------------------------------------------- palette
# s84 (user, 2026-11-30): the palette of the master deck `Actual Final Presentation.pptx` (navy / cyan / periwinkle),
# mapped role by role from it. The master is patched with patch_deck.py, not rebuilt: this builder's text predates
# the team's 60 hand edits, so use it only to draft a NEW slide, then copy that slide's shapes into the master.
BG = "0D1628"      # navy canvas
TILE = "141F34"    # default tile (the master alternates 141F34 / 172640)
TILE2 = "203451"   # raised tile
LINE = "3D5C87"    # hairlines / grid
DEEP = "345586"    # deep blue (chart bars, fills with light text)
GREEN = "8EA4FF"   # periwinkle (fills with dark text)
NEON = "67E1F2"    # cyan (accent text, highlighted fills; the master uses 2B4B73 for most former neon pills)
TEXT = "F3F7FF"    # near-white text
MUTED = "B0BFD6"   # secondary text (the master also uses 9EAFC9)
INK = "08182B"     # text on cyan fills
LOCK = "404A60"    # locked / unavailable tile
HEAD, BODY, MONO = "Calibri", "Calibri", "Consolas"

# ---------------------------------------------------------------- numbers (BLANK = headlines s82, filled in by Speaker 4)
BLANK = None  # headlines shipped score: s82 run still going -> a visible blank Speaker 4 fills in by hand
DATA = dict(
    coupon_floor=75.51, coupon_floor_se=0.44, coupon_final=76.66, coupon_final_se=0.59,  # s81 hybrid+ 420
    coupon_rounds=105, coupon_cny=8.46,                                   # s81: 105 LLM rounds, CNY official
    gate_gain=0.55, gate_lb=0.39, coupon_before=76.11,                   # s81 h04 coupon x expiration gate
    schema_gain=0.60, schema_lb=0.35,                                     # s81 sh01 schema bundle gate
    # s69 LLM-free ablation (val pooled) + full agent (coupon s81, headlines s82 hybrid+ 420)
    abl_coupon=dict(naive_d=-0.87, naive=74.65, floor=75.51, ladder=76.16, random=75.51, full=76.66),  # full = s81
    abl_head=dict(naive_d=-17.80, naive=50.37, floor=68.17, ladder=73.00, random=72.86, full=BLANK),  # full = s82 (pending)
    # benchmark: floor -> shipped model, five tasks (released: s69/s70/s44b; practice: Gate 2 s71)
    # coupon + headlines: s81/s82 hybrid+ 420 (4090); p03: s81 ladder 240; p05/p07: s71 Gate 2
    bench=[
        ("Coupon", "tabular · accuracy", 75.51, 76.66),
        ("Headlines", "text pairs · accuracy", 68.17, BLANK),
        ("Practice p03", "text · macro-F1", 83.58, 89.16),
        ("Practice p05", "image · accuracy", 95.59, 96.23),
        ("Practice p07", "tabular · macro-F1", 76.37, 81.05),
    ],
    decision=dict(gain=2.39, gain_se=5.8,                                # s83 headlines, planner_heavy/decision.json
                  proposal="DeBERTa-v3-large difference + e5-large difference (132.1 of 286.6 min)",
                  objection="both are difference models, so redundant; the cross-encoder still fits (146.6 min)",
                  verdict="Revised to DeBERTa difference + cross: the pair our 3-seed check found best"),
    # heavy stage, evidence-gated: (task, what the gate did, floor, shipped); s81/s82 headlines, s81 p03, s79d p12
    heavy=[
        ("Headlines", "probe +2.4 over floor → DeBERTa-v3-large", 68.17, BLANK),
        ("Practice p12", "100-class images → DINOv2-B", 64.99, 82.95),
        ("Practice p03", "probe below floor → large models skipped", 83.58, 89.16),
    ],
)


def num(v, nd=2) -> str:
    """A score, or the blank Speaker 4 fills in once the headlines run ships."""
    return "____" if v is None else f"{v:.{nd}f}"

STAGES = ["load", "weights", "structure", "profile", "seal", "folds", "floor", "probe", "big models",
          "schema", "analyst", "planner", "select", "package", "verify"]   # cli.py stages; search = probe..planner
LEGS = {"1": range(0, 6), "2": range(6, 11), "3": range(11, 15), "4": range(0, 15), "ALL": range(0, 15)}


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


# ---------------------------------------------------------------- primitives
def _fill_tf(tf, paras, size, color, bold, font, align, anchor, margin, spacing):
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin * 0.6)
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        runs = [(para, {})] if isinstance(para, str) else para
        for text, o in runs:
            r = p.add_run()
            r.text = text
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.name = o.get("font", font)
            f.color.rgb = rgb(o.get("color", color))


def tx(slide, x, y, w, h, paras, size=16, color=TEXT, bold=False, font=BODY,
       align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.0, spacing=0, name=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    _fill_tf(box.text_frame, paras, size, color, bold, font, align, anchor, margin, spacing)
    return box


def tile(slide, x, y, w, h, fill=TILE, paras=None, size=14, color=TEXT, bold=False, font=BODY,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, margin=0.16, spacing=0, line=None, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    if name:
        s.name = name
    if paras is not None:
        _fill_tf(s.text_frame, paras, size, color, bold, font, align, anchor, margin, spacing)
    return s


def arrow(slide, x, y, w=0.32, h=0.3, kind=MSO_SHAPE.RIGHT_ARROW, fill=GREEN):
    s = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    s.shadow.inherit = False
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    s.line.fill.background()
    return s


def new_slide(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(BG)
    return s


def header(slide, kicker, title, num):
    tx(slide, 0.5, 0.38, 10.5, 0.3, kicker, size=12, color=NEON, bold=True, name="Kicker")
    tx(slide, 0.5, 0.66, 11.4, 0.8, title, size=36, bold=True, font=HEAD, name="Title")
    tile(slide, 12.33, 0.42, 0.5, 0.5, fill=NEON, paras=str(num), size=16, bold=True, color=INK,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0, name="Slide number")


def strip(slide, leg):
    lit = set(LEGS[leg])
    n, x0, gap, y, h = len(STAGES), 0.5, 0.04, 6.9, 0.34
    w = (12.33 - gap * (n - 1)) / n
    for i, st in enumerate(STAGES):
        on = i in lit
        tile(slide, x0 + i * (w + gap), y, w, h, fill=NEON if on else TILE, paras=st, size=10,
             bold=on, color=INK if on else MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
             margin=0, name=f"Journey {st}")


GUIDE = Path(__file__).with_name("presentation_4speakers.md")


def load_notes() -> dict[str, str]:
    """Speaker notes per slide id, taken from the guide's '#### Slide <id>:' sections (minus 'On the slide')."""
    out, cur, buf = {}, None, []
    for line in GUIDE.read_text(encoding="utf-8").splitlines() + ["### end"]:
        m = re.match(r"#### Slide (\w+)", line)
        if m or line.startswith("### ") or line.startswith("---"):
            if cur:
                out[cur] = buf
            cur, buf = (m.group(1), [line[5:]]) if m else (None, [])
        elif cur:
            buf.append(line)
    clean = {}
    for k, lines in out.items():
        text = "\n".join(lines)
        text = re.sub(r"\*\*On the slide\*\*.*?(?=\*\*Say this\*\*)", "", text, flags=re.S)
        text = re.sub(r"(?m)^> ?", "", text).replace("**", "").replace("`", "")
        clean[k] = re.sub(r"\n{3,}", "\n\n", text).strip()
    return clean


NOTES: dict[str, str] = {}


def notes(slide, key):
    slide.notes_slide.notes_text_frame.text = NOTES[key]


def no_chart_fill(chart):
    cs = chart._chartSpace
    if cs.find(qn("c:spPr")) is None:
        spPr = etree.SubElement(cs, qn("c:spPr"))
        etree.SubElement(spPr, qn("a:noFill"))
        ln = etree.SubElement(spPr, qn("a:ln"))
        etree.SubElement(ln, qn("a:noFill"))
        cs.remove(spPr)
        cs.find(qn("c:chart")).addnext(spPr)


def bar_chart(slide, x, y, w, h, cats, vals, colors, title, horizontal=False, fmt="0.00",
              vmax=None):
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("s", vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    no_chart_fill(ch)
    ch.has_legend = False
    ch.font.size = Pt(12)
    ch.font.name = BODY
    ch.font.color.rgb = rgb(MUTED)
    ch.has_title = True
    tf = ch.chart_title.text_frame
    tf.text = title
    tf.paragraphs[0].runs[0].font.size = Pt(14)
    tf.paragraphs[0].runs[0].font.bold = True
    tf.paragraphs[0].runs[0].font.color.rgb = rgb(TEXT)
    plot = ch.plots[0]
    plot.gap_width = 55
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(13)
    dl.font.bold = True
    dl.font.color.rgb = rgb(TEXT)
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = False
    va.visible = False
    va.minimum_scale = 0
    if vmax is not None:
        va.maximum_scale = vmax
    ca.tick_labels.font.size = Pt(12)
    ca.tick_labels.font.color.rgb = rgb(TEXT)
    ca.format.line.color.rgb = rgb(LINE)
    ca.has_major_gridlines = False
    if horizontal:
        ca.reverse_order = True
    ser = plot.series[0]
    for i, c in enumerate(colors):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(c)
        pt.format.line.fill.background()
    gf.name = title
    return ch


# ---------------------------------------------------------------- slides
def s_cover(prs):
    s = new_slide(prs)
    tx(s, 0.5, 0.9, 6.6, 0.3, "AIAA 3102 · SUPERAGENT · FINAL PRESENTATION", size=12, color=NEON, bold=True)
    tx(s, 0.5, 1.3, 6.6, 2.0, "One command, any classification task", size=44, bold=True, font=HEAD)
    tx(s, 0.5, 3.15, 6.4, 1.0, [[("A safe floor model in about a minute, then an agent that may only replace it by "
                                  "beating it on the same folds.", {"italic": True})]], size=18, color=MUTED)
    tile(s, 0.5, 4.3, 6.4, 0.62, fill=TILE2, paras=[[("> ", {"color": NEON}),
         ("superagent run <task_dir> --out <run_dir>", {})]], size=16, font=MONO,
         anchor=MSO_ANCHOR.MIDDLE, name="Command")
    chips = ["Unseen task", "Tabular · text · image · mixed", "No human help", "≤ RMB 20 / task"]
    widths = [1.3, 2.45, 1.45, 1.4]
    xx = 0.5
    for c, w in zip(chips, widths):
        tile(s, xx, 5.15, w, 0.5, fill=None, line=GREEN, paras=c, size=13, color=TEXT,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.04)
        xx += w + 0.08
    tx(s, 0.5, 6.35, 6.4, 0.4, "We follow one real task, coupon, from raw folder to verified predictions.csv",
       size=13, color=MUTED)
    # tile mosaic
    rnd = random.Random(7)
    cols, rows, t, g = 7, 8, 0.6, 0.1
    x0, y0 = 12.83 - cols * t - (cols - 1) * g, 0.6
    words = {(1, 2): "load", (3, 5): "floor", (5, 1): "gate", (2, 4): "folds", (6, 6): "ship"}
    for r in range(rows):
        for c in range(cols):
            k = rnd.random()
            fill = NEON if (r, c) in words else (DEEP if k < 0.18 else GREEN if k < 0.26 else TILE2 if k < 0.6 else TILE)
            if rnd.random() < 0.12 and (r, c) not in words:
                continue
            tile(s, x0 + c * (t + g), y0 + r * (t + g), t, t, fill=fill,
                 paras=words.get((r, c)), size=11, bold=True, color=INK, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE, margin=0, name="Mosaic tile")
    tx(s, 0.5, 0.55, 6.6, 0.3, "SPEAKER 1", size=11, color=MUTED, bold=True)
    notes(s, "1")


def s2(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 1 · THE IDEA AND THE ARRIVAL", "Understanding the folder", 2)
    xs, w, h = [0.5, 3.3, 6.1], 2.35, 1.35
    rows = [
        (1.85, [("Task folder", "CSV · parquet · images · zip: format unknown"),
                ("Rule-based reader", "turns whatever is there into one description"),
                ("TaskSpec built", "every later stage reads it")]),
        (3.45, [("Reader fails?", "nothing standard to parse"),
                ("LLM writes load()", "sees file names + first lines only"),
                ("Behind gates", "sandbox · contract check · label-like files hidden")]),
        (5.05, [("README", "the task's own description"),
                ("One cheap LLM call", "what metric? which target?"),
                ("Disagree? Rules win", "warning logged; no hallucinated metric")]),
    ]
    for ri, (y, items) in enumerate(rows):
        for i, (hd, body) in enumerate(items):
            last = i == 2
            hot = last and ri == 2
            tile(s, xs[i], y, w, h, fill=NEON if hot else TILE, line=GREEN if (last and not hot) else None,
                 paras=[[(hd, {"bold": True, "size": 17, "color": INK if hot else TEXT})],
                        [(body, {"size": 13, "color": INK if hot else MUTED})]],
                 spacing=4, name=f"Flow {hd}")
            if i < 2:
                arrow(s, xs[i] + w + 0.07, y + h / 2 - 0.15)
    # TaskSpec card
    cx, cy, cw, chh = 8.9, 1.85, 3.93, 4.55
    tile(s, cx, cy, cw, chh, fill=TILE2, name="TaskSpec card")
    tx(s, cx + 0.25, cy + 0.2, cw - 0.5, 0.4, "TaskSpec: the task's ID card", size=17, bold=True)
    kv = [("type", "tabular"), ("target", "yes / no"), ("id", "detected"), ("classes", "2"), ("metric", "accuracy")]
    for i, (k, v) in enumerate(kv):
        yy = cy + 0.8 + i * 0.55
        tile(s, cx + 0.25, yy, 1.25, 0.45, fill=DEEP, paras=k, size=14, font=MONO, color=TEXT,
             anchor=MSO_ANCHOR.MIDDLE, margin=0.1)
        tile(s, cx + 1.55, yy, cw - 1.8, 0.45, fill=TILE, paras=v, size=14, font=MONO, color=NEON,
             anchor=MSO_ANCHOR.MIDDLE, margin=0.1)
    tx(s, cx + 0.25, cy + 3.65, cw - 0.5, 0.8,
       "Coupon: the built-in reader handled it cleanly. Unknown metric name? The run stops at minute 0.",
       size=13, color=MUTED)
    strip(s, "1")
    notes(s, "2")


def s3(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 1 · THE IDEA AND THE ARRIVAL", "Looking before leaping", 3)
    cards = [
        ("Structure", "Pairs, groups, ordinal levels, missing-as-signal. Statistics only, never column names."),
        ("Profile", "A short fact sheet. Leak suspects dropped. The LLM never sees individual rows or any test label."),
        ("Seal", "Test labels never enter the run folder. SHA-256 manifest re-checked at the end."),
        ("Folds", "5 folds + a locked 10% holdout. Repeating groups stay inside one fold."),
    ]
    w, h, g = 3.1, 2.175, 0.2
    for i, (hd, body) in enumerate(cards):
        x = 0.5 + (i % 2) * (w + g)
        y = 1.85 + (i // 2) * (h + g)
        tile(s, x, y, w, h, fill=TILE, paras=[[(f"0{i + 1}", {"color": NEON, "bold": True, "size": 14})],
                                              [(hd, {"bold": True, "size": 20})],
                                              [(body, {"size": 14, "color": MUTED})]],
             spacing=4, margin=0.2, name=f"Card {hd}")
    # folds visual
    lx, bx = 7.4, 7.95
    bw = 12.83 - bx
    hw, gg = 0.5, 0.05
    fw = (bw - hw - gg - 4 * gg) / 5
    tx(s, lx, 1.85, 5.4, 0.35, "Five practice exams from our own homework", size=16, bold=True)
    ytop = 2.35
    tile(s, bx, ytop, hw, 0.4, fill=None, line=MUTED, paras="10%", size=11, color=MUTED,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0)
    for f in range(5):
        tile(s, bx + hw + gg + f * (fw + gg), ytop, fw, 0.4, fill=None, line=LINE, paras=f"fold {f + 1}",
             size=11, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0)
    for r in range(5):
        y = 2.95 + r * 0.55
        tx(s, lx, y, 0.5, 0.42, f"R{r + 1}", size=12, color=MUTED, bold=True, anchor=MSO_ANCHOR.MIDDLE)
        tile(s, bx, y, hw, 0.42, fill=LOCK, name="Holdout locked")
        for f in range(5):
            val = f == r
            tile(s, bx + hw + gg + f * (fw + gg), y, fw, 0.42, fill=NEON if val else DEEP,
                 paras="validate" if val else None, size=10, bold=True, color=INK,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0)
    ly = 5.8
    for i, (lab, col) in enumerate([("train", DEEP), ("validate", NEON), ("holdout: opened once", LOCK)]):
        x = bx + i * 1.45
        tile(s, x, ly + 0.07, 0.22, 0.22, fill=col)
        tx(s, x + 0.3, ly, 1.3 if i < 2 else 2.0, 0.36, lab, size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
    tx(s, lx, 6.2, 5.4, 0.4, "Every row predicted once by a model that never saw it = out-of-fold (OOF)",
       size=12, color=MUTED)
    strip(s, "1")
    notes(s, "3")


def s4(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 2 · THE SAFETY NET AND GOING BIG", "The floor: a valid answer, guaranteed", 4)
    mods = [("TABULAR", "LightGBM"), ("TEXT", "TF-IDF + logistic regression"),
            ("IMAGE", "Frozen DINOv2 + logistic regression")]
    for i, (k, v) in enumerate(mods):
        y = 1.85 + i * 1.05
        tile(s, 0.5, y, 4.3, 0.9, fill=TILE, paras=[[(k, {"size": 11, "bold": True, "color": NEON})],
                                                     [(v, {"size": 18, "bold": True})]],
             anchor=MSO_ANCHOR.MIDDLE, margin=0.2, name=f"Floor {k}")
    tile(s, 0.5, 5.05, 2.1, 1.35, fill=TILE2, paras=[[("0", {"size": 36, "bold": True, "color": NEON})],
                                                     [("LLM calls", {"size": 13, "color": MUTED})]],
         anchor=MSO_ANCHOR.MIDDLE, margin=0.2)
    tile(s, 2.7, 5.05, 2.1, 1.35, fill=TILE2, paras=[[("~1 min", {"size": 30, "bold": True, "color": NEON})],
                                                     [("to train it (headlines: 0.9 min)", {"size": 13, "color": MUTED})]],
         anchor=MSO_ANCHOR.MIDDLE, margin=0.2)
    tile(s, 5.15, 1.85, 3.05, 2.45, fill=NEON, paras=[
        [("COUPON FLOOR", {"size": 12, "bold": True, "color": INK})],
        [(f"{DATA['coupon_floor']:.2f}", {"size": 60, "bold": True, "color": INK})],
        [(f"CV accuracy ± {DATA['coupon_floor_se']:.2f}", {"size": 13, "color": INK})]],
        anchor=MSO_ANCHOR.MIDDLE, margin=0.22, name="Coupon floor stat")
    tile(s, 5.15, 4.5, 3.05, 1.9, fill=TILE, paras=[
        [("API down? Key revoked? GPU out of memory?", {"size": 15, "bold": True})],
        [("The floor is always a candidate, and reruns on CPU if it must. Later stages can only replace it.",
          {"size": 14, "color": MUTED})]], spacing=6, margin=0.2)
    cats = [b[0] for b in DATA["bench"]]
    vals = [b[2] for b in DATA["bench"]]
    bar_chart(s, 8.5, 1.75, 4.33, 4.4, cats, vals, [NEON, GREEN, GREEN, GREEN, GREEN],
              "Expected floor on every benchmark task", horizontal=True, vmax=112)
    tx(s, 8.6, 6.2, 4.2, 0.5, "Floor CV score (%). p03 and p07 are macro-F1; others accuracy.",
       size=10, color=MUTED)
    strip(s, "2")
    notes(s, "4")


def s5(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 2 · THE SAFETY NET AND GOING BIG", "Before the first round", 6)
    # schema engineer
    x1, x2, w, y, h = 0.5, 6.83, 6.0, 1.85, 3.35
    tile(s, x1, y, w, h, fill=TILE, name="Schema engineer card")
    tx(s, x1 + 0.25, y + 0.2, w - 0.5, 0.4, [[("01  ", {"color": NEON}), ("Schema engineer", {})]], size=20, bold=True)
    tx(s, x1 + 0.25, y + 0.68, w - 0.5, 0.6, "Reads column names, README and top values, then proposes new "
       "features. Each one must earn its place:", size=14, color=MUTED)
    rows = [("bundle", None, ""), ("drop f3", 2, "score falls: keep f3"), ("drop f5", 4, "no change: drop f5")]
    for r, (lab, off, res) in enumerate(rows):
        yy = y + 1.5 + r * 0.55
        tx(s, x1 + 0.25, yy, 0.95, 0.42, lab, size=13, font=MONO, color=TEXT, anchor=MSO_ANCHOR.MIDDLE)
        for f in range(5):
            gone = off == f
            tile(s, x1 + 1.25 + f * 0.5, yy, 0.42, 0.42, fill=None if gone else GREEN,
                 line=MUTED if gone else None, paras=f"f{f + 1}", size=11, bold=True,
                 color=MUTED if gone else INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0)
        if res:
            tx(s, x1 + 3.85, yy, 2.0, 0.42, res, size=13, color=NEON if "keep" in res else MUTED,
               anchor=MSO_ANCHOR.MIDDLE)
    # analyst
    tile(s, x2, y, w, h, fill=TILE, name="Analyst card")
    tx(s, x2 + 0.25, y + 0.2, w - 0.5, 0.4, [[("02  ", {"color": NEON}), ("Analyst", {})]], size=20, bold=True)
    tx(s, x2 + 0.25, y + 0.68, w - 0.5, 0.6, "Reads the fact sheet and the floor result, then writes up to "
       "three opening hypotheses:", size=14, color=MUTED)
    for i in range(3):
        tile(s, x2 + 0.25 + i * 1.12, y + 1.6, 1.0, 1.0, fill=TILE2, line=GREEN,
             paras=[[(f"H{i + 1}", {"bold": True, "size": 18, "color": NEON})],
                    [("guess + reason", {"size": 10, "color": MUTED})]],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.04)
    arrow(s, x2 + 3.65, y + 1.95)
    tile(s, x2 + 4.1, y + 1.6, 1.65, 1.0, fill=NEON, paras=[[("planner", {"bold": True, "size": 16})],
                                                         [("queue", {"size": 13})]],
         color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0.04)
    tx(s, x2 + 0.25, y + 2.75, w - 0.5, 0.45, "Both run once per run; results cached, so a restart never pays twice.",
       size=13, color=MUTED)
    # callout
    tile(s, 0.5, 5.45, 12.33, 0.95, fill=None, line=NEON, paras=[[
        ("Coupon (s81):  ", {"bold": True, "color": NEON}),
        ("the schema engineer proposed ", {}), ("match_lookup", {"font": MONO, "color": NEON}),
        (f" itself; the kept bundle beat the floor by +{DATA['schema_gain']:.2f} (lower bound "
         f"+{DATA['schema_lb']:.2f}): confirmed.", {})]],
        size=17, anchor=MSO_ANCHOR.MIDDLE, margin=0.25, name="Coupon callout")
    strip(s, "2")
    notes(s, "6")


def s6(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 3 · THE THINKING LOOP, CHOOSING, SHIPPING", "One round of the planner", 7)
    w, h = 2.45, 1.75
    xs = [0.5, 3.35, 6.2]
    yt, yb = 1.85, 4.4
    steps = {
        1: (xs[0], yt, "Sees", "fact sheet · top 5 · last 3 tries · failures · budget · diagnostics"),
        2: (xs[1], yt, "Proposes ×2", "two blind calls, each a hypothesis with evidence + predicted gain"),
        3: (xs[2], yt, "Menu", "admits or refuses, and says why; the reason feeds the next prompt"),
        4: (xs[2], yb, "Sandbox", "runs the winner in its own process: memory cap, no network"),
        5: (xs[1], yb, "Paired gate", "same 5 folds; pessimistic lower bound of the gain must be > 0"),
        6: (xs[0], yb, "Written down", "confirmed / refuted / inconclusive, then fed into round n+1"),
    }
    for n, (x, y, hd, body) in steps.items():
        hot = n == 5
        tile(s, x, y, w, h, fill=NEON if hot else TILE, paras=[
            [(str(n), {"bold": True, "size": 22, "color": INK if hot else NEON})],
            [(hd, {"bold": True, "size": 17, "color": INK if hot else TEXT})],
            [(body, {"size": 12, "color": INK if hot else MUTED})]], spacing=2, margin=0.16,
            name=f"Step {n} {hd}")
    arrow(s, xs[0] + w + 0.06, yt + h / 2 - 0.15, w=0.28)
    arrow(s, xs[1] + w + 0.06, yt + h / 2 - 0.15, w=0.28)
    arrow(s, xs[1] + w + 0.06, yb + h / 2 - 0.15, w=0.28, kind=MSO_SHAPE.LEFT_ARROW)
    arrow(s, xs[0] + w + 0.06, yb + h / 2 - 0.15, w=0.28, kind=MSO_SHAPE.LEFT_ARROW)
    arrow(s, xs[2] + w / 2 - 0.15, yt + h + 0.1, w=0.3, h=0.6, kind=MSO_SHAPE.DOWN_ARROW)
    arrow(s, xs[0] + w / 2 - 0.15, yt + h + 0.1, w=0.3, h=0.6, kind=MSO_SHAPE.UP_ARROW)
    # result card
    rx, rw = 9.0, 3.83
    tile(s, rx, yt, rw, 2.95, fill=TILE2, line=NEON, name="Gate result card")
    tx(s, rx + 0.25, yt + 0.18, rw - 0.5, 0.35, "COUPON (s81) · coupon × expiration", size=12, bold=True, color=NEON)
    tx(s, rx + 0.25, yt + 0.5, rw - 0.5, 0.9, f"+{DATA['gate_gain']:.2f}", size=54, bold=True, color=NEON)
    tx(s, rx + 0.25, yt + 1.45, rw - 0.5, 1.4, [
        [("lower bound ", {"color": MUTED}), (f"+{DATA['gate_lb']:.2f} > 0", {"bold": True})],
        [("→ CONFIRMED", {"bold": True, "color": NEON})],
        [("CV ", {"color": MUTED}), (f"{DATA['coupon_before']:.2f} → {DATA['coupon_final']:.2f}", {"bold": True})]],
       size=16, spacing=4)
    tile(s, rx, 5.0, rw, 1.15, fill=TILE, paras=[
        [("105 of 107 ideas refuted", {"bold": True, "color": TEXT})],
        [("this one came from the diagnostics: weakest slice expiration = 2h (accuracy 0.741)",
          {"size": 12, "color": MUTED})]],
        size=15, anchor=MSO_ANCHOR.MIDDLE, margin=0.2, name="Refuted card")
    tx(s, 0.5, 6.38, 12.33, 0.4, [[("Also on the menu: ", {"bold": True, "color": NEON}),
        ("codegen, the LLM writing one feature function behind six gates (at most 3 per run); proposed 0 times in "
         "the s81 and s83 runs. Backup B2.", {"color": MUTED})]], size=11)
    strip(s, "3")
    notes(s, "7")


def s7(prs):
    s = new_slide(prs)
    header(s, "BACKUP B2 · SHOW ONLY IF ASKED", "Codegen: the LLM may write code, behind six gates", "B2")
    gates = [("Parse", "no open / eval"), ("Imports", "allow-list only"), ("Dry run", "2% of rows, ≤ 60 s"),
             ("Shape + rows", "row-independent, no peeking"), ("Full CV", "same 5 folds"),
             ("Paired gate", "beat the incumbent")]
    gw, ga = (12.33 - 5 * 0.3) / 6, 0.3
    for i, (hd, body) in enumerate(gates):
        x = 0.5 + i * (gw + ga)
        hot = i == 5
        tile(s, x, 1.95, gw, 1.5, fill=NEON if hot else TILE, paras=[
            [(f"GATE {i + 1}", {"size": 11, "bold": True, "color": INK if hot else NEON})],
            [(hd, {"size": 18, "bold": True, "color": INK if hot else TEXT})],
            [(body, {"size": 12, "color": INK if hot else MUTED})]], spacing=3, margin=0.14,
            name=f"Gate {hd}")
        if i < 5:
            arrow(s, x + gw + 0.03, 2.55, w=0.24)
    tx(s, 0.5, 3.6, 12.33, 0.4, [[("Gate fails → ", {"color": NEON, "bold": True}),
                                  ("the LLM gets the last 40 lines of the error and up to 3 repairs. "
                                   "Every attempt is saved as evidence.", {"color": MUTED})]], size=14)
    cards = [
        ("The LLM writes ONE function", [("make_features(df)", MONO), ("augment(X, y)", MONO)]),
        ("Kept on a short leash", [("≤ 3 repairs per function", BODY), ("≤ 3 codegen experiments per run", BODY),
                                   ("sandbox: memory cap, no network", BODY)]),
        ("LLM unavailable?", [("default ladder runs the same loop", BODY), ("same gate, run keeps improving", BODY),
                              ("fault case 7: recovered in ~11 min", BODY)]),
    ]
    cw = (12.33 - 2 * 0.3) / 3
    for i, (hd, lines) in enumerate(cards):
        x = 0.5 + i * (cw + 0.3)
        paras = [[(hd, {"bold": True, "size": 18})]]
        for t, f in lines:
            paras.append([("▪ ", {"color": NEON}), (t, {"font": f, "color": NEON if f == MONO else MUTED})])
        tile(s, x, 4.2, cw, 2.2, fill=TILE2 if i == 0 else TILE, paras=paras, size=15, spacing=6, margin=0.22,
             name=f"Codegen {hd}")
    strip(s, "3")
    notes(s, "B2")


def s8(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 3 · THE THINKING LOOP, CHOOSING, SHIPPING", "Picking the winner", 8)
    steps = [("Candidates", "the floor + every gate-confirmed experiment (stacks too: built during the search, "
                             "gated like any other)"),
             ("Selection", "the simplest candidate within 1 SE of the best score wins"),
             ("Holdout, opened once", "drops > 2 SE below CV and the floor does as well? ship the floor")]
    sw, sg = 3.7, 0.615
    for i, (hd, body) in enumerate(steps):
        x = 0.5 + i * (sw + sg)
        tile(s, x, 1.85, sw, 1.9, fill=TILE, paras=[
            [(f"STEP {i + 1}", {"size": 11, "bold": True, "color": NEON})],
            [(hd, {"size": 20, "bold": True})],
            [(body, {"size": 14, "color": MUTED})]], spacing=4, margin=0.22, name=f"Pick {hd}")
        if i < 2:
            arrow(s, x + sw + 0.15, 2.65, w=0.32)
    tx(s, 0.5, 4.05, 7.0, 0.35, [[("simpler  ", {"color": NEON, "bold": True}),
                                  ("◀  statistically tied? take the left-most  ▶", {"color": MUTED}),
                                  ("  more complex", {"color": MUTED, "bold": True})]], size=13)
    fams = ["linear", "gbdt", "embed", "finetune", "stack"]
    bw, bg = 1.2, 0.2
    for i, f in enumerate(fams):
        hh = 0.55 + i * 0.3
        hot = f == "gbdt"
        tile(s, 0.5 + i * (bw + bg), 6.4 - hh, bw, hh, fill=NEON if hot else (DEEP if i % 2 else TILE2),
             paras=f, size=13, bold=True, font=MONO, color=INK if hot else TEXT, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.TOP, margin=0.08, name=f"Family {f}")
    tile(s, 7.75, 4.2, 5.08, 2.2, fill=TILE2, line=NEON, paras=[
        [("A rule set before the run picks the final model: the LLM proposes, the evidence decides",
          {"bold": True, "size": 16})],
        [("Coupon shipped  ", {"color": MUTED}), ("gbdt + match_lookup + coupon × expiration", {"color": NEON})],
        [(f"CV {DATA['coupon_final']:.2f}", {"bold": True, "size": 30, "color": NEON})]],
        size=15, spacing=6, margin=0.25, anchor=MSO_ANCHOR.MIDDLE, name="Winner card")
    strip(s, "3")
    notes(s, "8")


def s9(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 3 · THE THINKING LOOP, CHOOSING, SHIPPING", "Shipping it, and why you can trust it", 9)
    w, h = 6.0, 2.15
    pos = [(0.5, 1.85), (6.83, 1.85), (0.5, 4.25), (6.83, 4.25)]
    tile(s, *pos[0], w, h, fill=TILE, paras=[
        [("SHIP", {"size": 11, "bold": True, "color": NEON})],
        [("predictions.csv + predict.py", {"size": 19, "bold": True, "font": MONO})],
        [("Standalone predictor, no LLM. Rerun once in a fresh process and diffed against the file: "
          "one mismatch fails the run loudly.", {"size": 14, "color": MUTED})],
        [("Gate 2: identical on 3 of 3 practice runs", {"size": 14, "bold": True, "color": NEON})]], spacing=6, margin=0.22)
    tile(s, *pos[1], w, h, fill=TILE, paras=[
        [("VERIFY", {"size": 11, "bold": True, "color": NEON})],
        [("superagent verify", {"size": 19, "bold": True, "font": MONO})],
        [("Re-hashes every input (SHA-256 manifest), checks the output files and the cost ledger.",
          {"size": 14, "color": MUTED})],
        [("verify ok on every Gate 2 and ablation run", {"size": 14, "bold": True, "color": NEON})]], spacing=6, margin=0.22)
    # cost tile with governor bar
    cx, cy = pos[2]
    tile(s, cx, cy, w, h, fill=TILE, name="Cost tile")
    tx(s, cx + 0.22, cy + 0.15, w - 0.4, 0.3, "COST GOVERNOR", size=11, bold=True, color=NEON)
    bx, bwid, by = cx + 0.22, w - 0.44, cy + 0.55
    segs = [(0.75, DEEP, "pro model", TEXT), (0.15, GREEN, "flash", INK), (0.10, NEON, "stop", INK)]
    xx = bx
    for frac, col, lab, tc in segs:
        tile(s, xx, by, bwid * frac - 0.03, 0.45, fill=col, paras=lab, size=12, bold=True, color=tc,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0)
        xx += bwid * frac
    tx(s, bx, by + 0.48, bwid, 0.3, [[("0", {}), ]], size=10, color=MUTED)
    tx(s, bx + bwid * 0.75 - 0.4, by + 0.48, 0.8, 0.3, "75%", size=10, color=MUTED, align=PP_ALIGN.CENTER)
    tx(s, bx + bwid * 0.90 - 0.4, by + 0.48, 0.8, 0.3, "90%", size=10, color=MUTED, align=PP_ALIGN.CENTER)
    tx(s, bx, cy + 1.35, bwid, 0.75, [
        [("Every call logged before the next. Caps ", {"color": MUTED}), ("16 / attempt · 18 / task", {"bold": True}),
         (" under the course's 20 RMB. A full 420-min coupon run: ", {"color": MUTED}),
         (f"{DATA['coupon_rounds']} LLM rounds, CNY {DATA['coupon_cny']:.2f}", {"bold": True, "color": NEON}),
         (".", {"color": MUTED})]], size=13)
    tile(s, *pos[3], w, h, fill=TILE, paras=[
        [("RESUME + FAULTS", {"size": 11, "bold": True, "color": NEON})],
        [("Killed? It picks up where it stopped", {"size": 19, "bold": True})],
        [("Watchdog restarts up to 3×, skips finished stages, replays LLM answers from cache: no double "
          "billing. 14 injected faults: outages, revoked key, kill mid-run, OOM, corrupt images, 2M rows.",
          {"size": 13, "color": MUTED})]], spacing=4, margin=0.22)
    strip(s, "3")
    notes(s, "9")


def s10(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 4 · THE EVIDENCE", "What each part adds: the ablation", 10)
    for i, (key, name) in enumerate([("abl_coupon", "Coupon"), ("abl_head", "Headlines")]):
        a = DATA[key]
        vals = [None if a[k] is None else round(a[k] - a["floor"], 2) for k in ("ladder", "random", "full")]
        top = max(v for v in vals if v is not None)
        x = 0.5 + i * 6.33
        tile(s, x, 1.85, 6.0, 3.75, fill=TILE, name=f"{name} chart tile")
        cats = ["Fixed ladder", "Random search", "Full agent (LLM)" + (": ____" if vals[2] is None else "")]
        bar_chart(s, x + 0.1, 1.9, 5.8, 3.3, cats, vals,
                  [GREEN, DEEP, NEON], f"{name}: gain over its floor ({a['floor']:.2f})",
                  fmt="+0.00;-0.00;0.00", vmax=top * 1.25 if top > 0 else 1)
        tx(s, x + 0.2, 5.2, 5.6, 0.35, f"naive baseline (no structure routing): {a['naive_d']:+.2f}",
           size=12, color=MUTED)
    tile(s, 0.5, 5.8, 6.0, 0.62, fill=None, line=GREEN, paras=[[("Structure routing matters: ", {"bold": True}),
         ("grouped pair folds lift the headlines floor by 17.8 points", {"color": MUTED})]], size=13,
         anchor=MSO_ANCHOR.MIDDLE, margin=0.18)
    tile(s, 6.83, 5.8, 6.0, 0.62, fill=None, line=GREEN, paras=[[("Breadth matters: ", {"bold": True}),
         ("random search ran 31 experiments vs the ladder's 7 and nearly tied it", {"color": MUTED})]],
         size=13, anchor=MSO_ANCHOR.MIDDLE, margin=0.18)
    tx(s, 0.5, 6.47, 12.33, 0.3, "Ladder, random and naive arms: s69 ablation on older code (no big-model stage). "
       "Full agent: coupon s81, headlines s83.", size=10, color=MUTED)
    strip(s, "4")
    c, hd = DATA["abl_coupon"], DATA["abl_head"]
    notes(s, "10")


def s11(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 4 · THE EVIDENCE", "Benchmark: every task beats its floor", 11)
    b = DATA["bench"]
    gains = [None if f is None else round(f - fl, 2) for _, _, fl, f in b]
    tile(s, 0.5, 1.85, 7.9, 4.55, fill=TILE, name="Benchmark chart tile")
    bar_chart(s, 0.6, 1.95, 7.7, 4.35, [t for t, *_ in b], gains, [NEON, NEON, GREEN, GREEN, GREEN],
              "Points gained over the floor by the shipped model", fmt="+0.00",
              vmax=max(g for g in gains if g is not None) * 1.2)
    rx, rw = 8.75, 4.08
    tx(s, rx, 1.85, rw, 0.35, "Floor  →  shipped (CV %)", size=13, bold=True, color=MUTED)
    for i, (t, sub, fl, f) in enumerate(b):
        y = 2.25 + i * 0.83
        tile(s, rx, y, rw, 0.73, fill=TILE2 if i < 2 else TILE, name=f"Bench {t}")
        tx(s, rx + 0.18, y + 0.06, 2.0, 0.62, [[(t, {"bold": True, "size": 14})], [(sub, {"size": 11, "color": MUTED})]],
           size=14, anchor=MSO_ANCHOR.MIDDLE)
        tx(s, rx + 2.0, y + 0.06, rw - 2.18, 0.62, [[(f"{fl:.2f} → ", {"color": MUTED}), (num(f), {"bold": True, "color": NEON})]],
           size=16, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
    tx(s, rx, 6.4 - 0.05, rw, 0.4, "Every run: exit 0 + verify ok, standalone predictions identical.", size=10, color=MUTED)
    strip(s, "4")
    notes(s, "11")


def s12(prs):
    s = new_slide(prs)
    header(s, "SPEAKER 2 · THE SAFETY NET AND GOING BIG", "Going big: the agent decides, then argues with itself", 5)
    steps = [("1 · MEASURE", "Cheap probe vs the floor", "same folds; must win by > 1 standard error"),
             ("2 · PROPOSE", "LLM call 1", "sees only numbers: scores, gain in SE, minutes left, every big model "
                                            "the menu admits here with time + memory estimates"),
             ("3 · CHALLENGE", "LLM call 2: devil's advocate", "strongest case against; may overturn ONLY by "
                                                               "citing a number from the facts"),
             ("4 · JUDGE", "Paired gate", "every big model must still beat the incumbent")]
    for i, (k, hd, body) in enumerate(steps):
        y = 1.8 + i * 0.93
        hot = i == 2
        tile(s, 0.5, y, 6.0, 0.83, fill=NEON if hot else TILE, paras=[
            [(k + "   ", {"size": 11, "bold": True, "color": INK if hot else NEON}),
             (hd, {"size": 15, "bold": True, "color": INK if hot else TEXT})],
            [(body, {"size": 11, "color": INK if hot else MUTED})]], spacing=1, margin=0.14, name=f"Decide {k}")
    rx, rw = 6.83, 6.0
    d = DATA["decision"]
    tile(s, rx, 1.8, rw, 3.62, fill=TILE2, line=NEON, name="Replay card")
    tx(s, rx + 0.22, 1.9, rw - 0.4, 0.3, "THE REAL DECISION IN THE HEADLINES RUN (s83)", size=11, bold=True, color=NEON)
    rows = [("Probe", f"+{d['gain']:.2f} points = {d['gain_se']:.1f} SE over the floor"),
            ("LLM proposes", d["proposal"]),
            ("Devil's advocate", d["objection"]),
            ("Verdict", d["verdict"])]
    for (k, v), y in zip(rows, (2.22, 2.72, 3.37, 4.02)):
        tx(s, rx + 0.22, y, 1.75, 0.6, k, size=12, bold=True, color=NEON if k == "Verdict" else TEXT)
        tx(s, rx + 1.95, y, rw - 2.15, 0.6, v, size=12, color=TEXT if k == "Verdict" else MUTED,
           bold=k == "Verdict")
    tile(s, rx, 4.55, rw, 0.0 + 0.75, fill=NEON, paras=[[("Headlines  ", {"bold": True, "size": 14, "color": INK}),
                                                    ("floor 68.17  →  shipped ", {"size": 14, "color": INK}),
                                                    (num(DATA["bench"][1][3]), {"bold": True, "size": 18, "color": INK})]],
         anchor=MSO_ANCHOR.MIDDLE, margin=0.2, name="Headlines result")
    tx(s, 0.5, 5.48, 12.33, 0.3, "WHAT WE SAY HONESTLY", size=11, bold=True, color=NEON)
    honest = ["Without an LLM (outage or LLM-free mode) a fixed rule runs instead",
              "The critic is only as good as its facts: 2 early replays were misled, both fixed",
              "The big-model shortlist was informed by a released task",
              "Built Nov 30; the full run on this design is s83"]
    ww = (12.33 - 3 * 0.15) / 4
    for i, t_ in enumerate(honest):
        tile(s, 0.5 + i * (ww + 0.15), 5.8, ww, 0.9, fill=TILE, paras=t_, size=12, color=TEXT,
             anchor=MSO_ANCHOR.MIDDLE, margin=0.12)
    strip(s, "2")
    notes(s, "5")


def s_close(prs):
    s = new_slide(prs)
    tx(s, 0.5, 0.9, 12.33, 0.3, "THE JOURNEY, COMPLETE", size=12, color=NEON, bold=True)
    tx(s, 0.5, 1.3, 12.33, 1.6, ["A folder in. A verified file out.", "Every decision written down."], size=40,
       bold=True, font=HEAD)
    owners = [("1", "The idea + arrival", "the idea · formats · README parsing · leakage · test labels · folds"),
              ("2", "Safety net + going big", "the floor · probe · big-model decision · devil's advocate · schema engineer · analyst"),
              ("3", "Thinking loop, choosing, shipping", "planner · menu · paired gate · codegen · final pick · cost · resume"),
              ("4", "The evidence", "ablation · benchmark · what the LLM adds · generality · hard coding? · limitations")]
    gap = 0.22
    cw = (12.33 - 3 * gap) / 4
    for i, (k, hd, body) in enumerate(owners):
        x = 0.5 + i * (cw + gap)
        tile(s, x, 3.3, 0.8, 0.8, fill=NEON, paras=k, size=28, bold=True, color=INK, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE, margin=0)
        tx(s, x + 0.92, 3.3, cw - 0.92, 0.8, [[(SPEAKERS[k], {"bold": True, "size": 14, "color": TEXT})],
                                              [("takes questions on", {"size": 12})]], size=12, color=MUTED,
           anchor=MSO_ANCHOR.MIDDLE)
        tile(s, x, 4.2, cw, 1.85, fill=TILE, paras=[[(hd, {"bold": True, "size": 16})],
                                                   [(body, {"size": 13, "color": MUTED})]], spacing=6, margin=0.18)
    tx(s, 0.5, 6.35, 12.33, 0.4, "Thank you. Questions?", size=18, bold=True, color=NEON)
    strip(s, "ALL")
    notes(s, "12")


def s_backup(prs):
    s = new_slide(prs)
    header(s, "BACKUP B1 · SHOW ONLY IF ASKED", "Is a fixed menu hard coding?", "B1")
    cols = [("1 · ACTION SPACE", "The menu",
             "Model families, encoders and feature ops the agent may use. The same list for every task, like an "
             "AutoML model zoo."),
            ("2 · POLICY", "Who chooses",
             "The LLM planner, the fixed ladder or random search. Each reads only data structure, the profile and "
             "CV results."),
            ("3 · EVIDENCE", "Does the choice matter?",
             "The ablation arms compare the policies on the same menu and the same folds.")]
    cw = (12.33 - 2 * 0.3) / 3
    for i, (k, hd, body) in enumerate(cols):
        x = 0.5 + i * (cw + 0.3)
        tile(s, x, 1.85, cw, 2.35, fill=NEON if i == 2 else TILE, paras=[
            [(k, {"size": 11, "bold": True, "color": INK if i == 2 else NEON})],
            [(hd, {"size": 20, "bold": True, "color": INK if i == 2 else TEXT})],
            [(body, {"size": 13, "color": INK if i == 2 else MUTED})]], spacing=4, margin=0.2)
        if i < 2:
            arrow(s, x + cw + 0.03, 2.9, w=0.24)
    tile(s, 0.5, 4.4, 12.33, 0.75, fill=TILE2, line=GREEN, paras=[
        [("Hard coding would be ", {"bold": True}),
         ("\"if this is headlines, use DeBERTa\". No task, dataset or file name ever chooses behaviour; a test "
          "enforces it.", {"color": MUTED})]], size=14, anchor=MSO_ANCHOR.MIDDLE, margin=0.2)
    tx(s, 0.5, 5.3, 12.33, 0.3, "THE GREY AREAS, SAID OPENLY", size=11, bold=True, color=NEON)
    grey = ["The ladder's order is a default recipe we wrote",
            "The large-model shortlist was informed by a released task",
            "The agent can't invent a method off the menu"]
    gw = (12.33 - 2 * 0.15) / 3
    for i, t in enumerate(grey):
        tile(s, 0.5 + i * (gw + 0.15), 5.62, gw, 0.95, fill=TILE, paras=t, size=13, color=TEXT,
             anchor=MSO_ANCHOR.MIDDLE, margin=0.14)
    strip(s, "4")
    notes(s, "B1")


def s_roadmap(prs):
    s = new_slide(prs)
    header(s, "BACKUP R1 · FOR ANYONE LEARNING THE SYSTEM", "Learning roadmap: 12 topics, with an AI assistant", "R1")
    topics = [
        ("1", "Problem + rules", "requirements · rubric · CLAUDE.md"),
        ("2", "ML foundations", "metrics.py · evaluate.py · folds.py"),
        ("3", "Run lifecycle", "cli.py · state.py · watchdog.py"),
        ("4", "Task folder", "task.py · loadgen.py · parsecheck.py"),
        ("5", "Structure + seal", "structure.py · profile.py · seal.py"),
        ("6", "Floor + models", "pipelines/ · menu.py · encoders.py"),
        ("7", "LLM + cost", "llm.py · ledger.py · prices.yaml"),
        ("8", "Warm-up calls", "schema.py · analyst.py"),
        ("9", "Planner + gate", "planner.py · heavy_decision.py · ladder.py"),
        ("10", "Codegen + sandbox", "codegen.py · sandbox.py · executor.py"),
        ("11", "Pick + ship", "stack.py · selection.py · package.py"),
        ("12", "Faults + evidence", "faults/ · ablation.py · runs/"),
    ]
    cols, gx, gy = 4, 0.2, 0.18
    cw, ch = (12.33 - (cols - 1) * gx) / cols, 1.0
    for i, (n, hd, files) in enumerate(topics):
        r, c = divmod(i, cols)
        x, y = 0.5 + c * (cw + gx), 1.75 + r * (ch + gy)
        hot = n in ("2", "9")
        tile(s, x, y, 0.55, ch, fill=NEON if hot else GREEN, paras=n, size=18, bold=True, color=INK,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, margin=0)
        tile(s, x + 0.6, y, cw - 0.6, ch, fill=TILE, paras=[[(hd, {"bold": True, "size": 15})],
                                                           [(files, {"size": 11, "color": MUTED, "font": MONO})]],
             anchor=MSO_ANCHOR.MIDDLE, margin=0.14, spacing=3)
    tile(s, 0.5, 5.45, 12.33, 1.2, fill=TILE2, line=GREEN, paras=[
        [("Per topic: ", {"bold": True, "color": NEON}),
         ("give the AI one module at a time  →  \"explain it, trace one row, quote the lines\"  →  "
          "explain it back  →  answer the checkpoint", {})],
        [("Capstone: ", {"bold": True, "color": NEON}),
         ("run a practice set, then trace one confirmed hypothesis from proposal to gate to the shipped model. "
          "Full roadmap: Part 6 of the speaker script.", {"color": MUTED})]], size=14, anchor=MSO_ANCHOR.MIDDLE,
         spacing=6, margin=0.2)
    strip(s, "ALL")
    notes(s, "R1")


def main():
    NOTES.update(load_notes())
    missing = [k for k in [str(i) for i in range(1, 13)] + ["B1", "B2", "R1"] if k not in NOTES]
    assert not missing, f"guide has no section for slides {missing}"
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    prs.core_properties.title = "SuperAgent: the journey of a task (4 speakers)"
    for fn in (s_cover, s2, s3, s4, s12, s5, s6, s8, s9, s10, s11, s_close, s_backup, s7, s_roadmap):
        fn(prs)
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()

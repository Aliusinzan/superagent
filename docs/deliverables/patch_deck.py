"""Patch the master deck in place of rebuilding it (user, 2026-11-30).

`Actual Final Presentation.pptx` is the master: the team recoloured the generated deck (navy / cyan / periwinkle)
and rewrote 60 texts by hand, so `build_slides_4p.py` would undo both. Every later change is an edit list applied
here, keeping each shape's own fonts, sizes and colours.

    uv run --no-project --with python-pptx --with "lxml<6.2" python docs/deliverables/patch_deck.py \
        "docs/deliverables/Actual Final Presentation.pptx" OUT.pptx edits.json

edits.json: a list of
    {"op": "text",  "slide": 5, "shape": "Headlines result", "find": "____", "replace": "77.87"}
    {"op": "clone", "slide": 2, "shape": "Journey analyst", "name": "Journey backends", "dx": 0.0, "dy": 0.0,
     "text": "backends"}                 # copy of an existing shape (same style), moved by dx/dy inches
    {"op": "move",  "slide": 2, "shape": "Journey planner", "dx": 0.5, "dy": 0.0}
A text edit must match exactly once in the shape. A match inside one run keeps that run's format; a match across
runs puts the result in the paragraph's first run (its format) and empties the rest. OUT must differ from the
input while PowerPoint has the input open (its `~$` lock file); nothing is written if any edit fails.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches


class PatchError(RuntimeError):
    pass


def _shape(slide, name: str):
    hits = [sh for sh in slide.shapes if sh.name == name]
    if len(hits) != 1:
        raise PatchError(f"slide shape {name!r}: {len(hits)} matches")
    return hits[0]


def _replace(shape, find: str, repl: str) -> None:
    if not shape.has_text_frame:
        raise PatchError(f"{shape.name!r} has no text")
    total = shape.text_frame.text.count(find)
    if total != 1:
        raise PatchError(f"{shape.name!r}: {find!r} found {total} times (need exactly 1)")
    for para in shape.text_frame.paragraphs:
        runs = list(para.runs)
        for r in runs:
            if find in r.text:
                r.text = r.text.replace(find, repl)
                return
        joined = "".join(r.text for r in runs)
        if find in joined and runs:
            runs[0].text = joined.replace(find, repl)
            for r in runs[1:]:
                r.text = ""
            return
    raise PatchError(f"{shape.name!r}: {find!r} spans paragraphs")


def _clone(slide, src, name: str, dx: float, dy: float, text: str | None):
    el = copy.deepcopy(src._element)
    slide.shapes._spTree.insert_element_before(el, "p:extLst")
    new = slide.shapes[-1]
    new.name = name
    new.left, new.top = src.left + Inches(dx), src.top + Inches(dy)
    if text is not None:
        if not new.has_text_frame or not new.text_frame.paragraphs or not new.text_frame.paragraphs[0].runs:
            raise PatchError(f"clone of {src.name!r}: no text run to reuse")
        p0 = new.text_frame.paragraphs[0]
        p0.runs[0].text = text
        for r in p0.runs[1:]:
            r.text = ""
    return new


def apply(src: Path, out: Path, edits: list[dict]) -> int:
    if out.resolve() == src.resolve() and (src.parent / f"~${src.name}").exists():
        raise PatchError(f"{src.name} is open in PowerPoint: write to another file")
    prs = Presentation(str(src))
    for e in edits:
        slide = prs.slides[int(e["slide"]) - 1]
        op = e.get("op", "text")
        if op == "text":
            _replace(_shape(slide, e["shape"]), e["find"], e["replace"])
        elif op == "clone":
            if any(sh.name == e["name"] for sh in slide.shapes):
                raise PatchError(f"slide {e['slide']}: a shape named {e['name']!r} already exists")
            _clone(slide, _shape(slide, e["shape"]), e["name"], float(e.get("dx", 0)), float(e.get("dy", 0)),
                   e.get("text"))
        elif op == "chart":   # new values (and category labels) for a one-series chart; point colours stay
            from pptx.chart.data import CategoryChartData
            sh = _shape(slide, e["shape"])
            if not sh.has_chart:
                raise PatchError(f"{sh.name!r} is not a chart")
            ch = sh.chart
            s0 = ch.plots[0].series[0]
            cats = e.get("categories") or list(ch.plots[0].categories)
            if len(cats) != len(e["values"]):
                raise PatchError(f"{sh.name!r}: {len(cats)} categories, {len(e['values'])} values")
            cd = CategoryChartData()
            cd.categories = cats
            cd.add_series(s0.name, e["values"])
            ch.replace_data(cd)
            if e.get("axis_max") is not None:
                ch.value_axis.maximum_scale = float(e["axis_max"])
        elif op == "move":
            sh = _shape(slide, e["shape"])
            sh.left, sh.top = sh.left + Inches(float(e.get("dx", 0))), sh.top + Inches(float(e.get("dy", 0)))
        else:
            raise PatchError(f"unknown op {op!r}")
    prs.save(str(out))
    return len(edits)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    n = apply(Path(sys.argv[1]), Path(sys.argv[2]),
              json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
    print(f"applied {n} edit(s) -> {sys.argv[2]}")

"""Fill the report draft's placeholders from numbers.json and render report.pdf.

Placeholders in report_draft.md:
    {{N:key}}   number or short fact  -> numbers.json["key"]["value"]
    {{T:key}}   text block            -> numbers.json["T:key"]["value"]

Usage (from this folder; stdlib only, the HTML step uses the `markdown` package via uv):
    python fill_report.py --check          # list every placeholder and whether it has a value; exit 1 if any empty
    python fill_report.py --draft          # fill what exists, mark the rest as [[MISSING key]] -> report_filled.md/.html
    python fill_report.py                  # strict: refuses if anything is empty; writes ../../report.pdf
Rendering: report_filled.md -> report_filled.html (python-markdown, tables extension) -> PDF via headless Edge/Chrome.
    uv run --no-project --with markdown python fill_report.py
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRAFT = HERE / "report_draft.md"
NUMBERS = HERE / "numbers.json"
OUT_MD = HERE / "report_filled.md"
OUT_HTML = HERE / "report_filled.html"
OUT_PDF = HERE.parent.parent / "report.pdf"   # final_deliverables/report.pdf
PAT = re.compile(r"\{\{([NT]):([A-Za-z0-9_.\-]+)\}\}")

CSS = """body{font-family:Calibri,Arial,sans-serif;font-size:10.5pt;line-height:1.35;max-width:820px;margin:auto}
h1{font-size:18pt}h2{font-size:13.5pt;margin-top:1.2em;border-bottom:1px solid #999}h3{font-size:11.5pt}
table{border-collapse:collapse;margin:.6em 0;font-size:9.5pt}th,td{border:1px solid #888;padding:3px 6px}
th{background:#eee}code{font-size:9pt}img{max-width:100%}.missing{background:#ffd54f}
@page{size:A4;margin:18mm}"""


def lookup(nums: dict, kind: str, key: str):
    entry = nums.get(key if kind == "N" else f"T:{key}")
    if entry is None:
        return None, "unknown key"
    return entry.get("value"), None


def fill(text: str, nums: dict, draft: bool) -> tuple[str, list[str]]:
    problems: list[str] = []

    def rep(m: re.Match) -> str:
        kind, key = m.group(1), m.group(2)
        value, err = lookup(nums, kind, key)
        if err or value in (None, ""):
            problems.append(f"{kind}:{key} ({err or 'empty'})")
            return f'<span class="missing">[[MISSING {kind}:{key}]]</span>' if draft else m.group(0)
        return str(value)

    return PAT.sub(rep, text), problems


def to_html(md_text: str) -> str:
    try:
        import markdown  # type: ignore
    except ImportError:
        sys.exit("python-markdown missing: run `uv run --no-project --with markdown python fill_report.py ...`")
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    return f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'


def find_browser() -> str | None:
    for c in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(c).exists():
            return c
    return shutil.which("msedge") or shutil.which("google-chrome") or shutil.which("chromium")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--draft", action="store_true")
    a = ap.parse_args()
    nums = json.loads(NUMBERS.read_text(encoding="utf-8"))
    text = DRAFT.read_text(encoding="utf-8")
    used = {f"{k}:{v}" for k, v in PAT.findall(text)}
    filled, problems = fill(text, nums, draft=a.draft or a.check)

    if a.check:
        print(f"{len(used)} distinct placeholders; {len(set(problems))} empty or unknown:")
        for p in sorted(set(problems)):
            print("  -", p)
        unused = sorted(k for k in nums if not k.startswith("_")
                        and f"{'T' if k.startswith('T:') else 'N'}:{k.removeprefix('T:')}" not in used)
        if unused:
            print(f"{len(unused)} keys in numbers.json not used in the draft (fine if intended):", ", ".join(unused))
        return 1 if problems else 0

    if problems and not a.draft:
        print("Refusing: placeholders without a value (use --draft for a marked preview):")
        for p in sorted(set(problems)):
            print("  -", p)
        return 1

    OUT_MD.write_text(filled, encoding="utf-8")
    OUT_HTML.write_text(to_html(filled), encoding="utf-8")
    print("wrote", OUT_MD.name, OUT_HTML.name)
    browser = find_browser()
    pdf = HERE / "report_draft_preview.pdf" if a.draft else OUT_PDF
    if browser:
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", OUT_HTML.as_uri()], check=False, timeout=120)
        print("wrote", pdf if pdf.exists() else "(PDF step failed; open the HTML and print to PDF)")
    else:
        print("no Edge/Chrome found: open report_filled.html and print to PDF")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Measure every table's natural width against the acmart column width, to find
which single-column tables overflow (and should become full-width table*).
Writes a throwaway measurement doc, compiles it, and reports each table's verdict.
"""
import re
import subprocess
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

tables = []   # (label, tabular_code, is_full_width)
WIDE = set()
for f in sorted(PAPER.glob("kdd_sections/*.tex")) + sorted(PAPER.glob("kdd_appendix/*.tex")):
    txt = f.read_text()
    for blk in re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", txt, re.S):
        lab = re.search(r"\\label\{(tab:[^}]+)\}", blk)
        tab = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", blk, re.S)
        if lab and tab:
            star = blk.lstrip().startswith(r"\begin{table*}")   # already full-width?
            tables.append((lab.group(1), tab.group(0)))
            if star:
                WIDE.add(lab.group(1))

body = ["\\documentclass[sigconf,nonacm]{acmart}",
        "\\input{kdd_preamble}",
        "\\providecommand{\\shorttitle}{}\\providecommand{\\shortauthors}{}",
        "\\begin{document}", "\\newsavebox\\tb", "\\twocolumn["
        "\\hbox{}]"]   # force into 2-column body so \columnwidth is a column
for lab, tab in tables:
    body.append("\\sbox\\tb{" + tab + "}")
    body.append(r"\ifdim\wd\tb>\columnwidth\typeout{MEAS OVERFLOW " + lab +
                r" w=\the\wd\tb col=\the\columnwidth}\else\typeout{MEAS OK " + lab +
                r" w=\the\wd\tb}\fi")
body.append("\\end{document}")
(PAPER / "_measure.tex").write_text("\n".join(body))

subprocess.run(["pdflatex", "-interaction=nonstopmode", "_measure.tex"],
               cwd=PAPER, capture_output=True)
log = (PAPER / "_measure.log").read_text(errors="ignore")

print(f"{'TABLE':30} VERDICT")
overflow = []
for lab, _ in tables:
    m = re.search(r"MEAS (OVERFLOW|OK) " + re.escape(lab) + r" w=([0-9.]+)pt(?: col=([0-9.]+)pt)?", log)
    if not m:
        print(f"{lab:30} (not measured)"); continue
    verdict, w = m.group(1), float(m.group(2))
    wide = lab in WIDE
    flag = "OVERFLOWS COLUMN" if verdict == "OVERFLOW" else "fits"
    tag = "  <- already table*" if wide else ("  <<< FIX: make table*" if verdict == "OVERFLOW" else "")
    print(f"{lab:30} {w:6.0f}pt  {flag}{tag}")
    if verdict == "OVERFLOW" and not wide:
        overflow.append(lab)
for x in (PAPER / "_measure.tex", PAPER / "_measure.log", PAPER / "_measure.aux", PAPER / "_measure.pdf"):
    x.unlink(missing_ok=True)
print("\nNEED table*:", overflow if overflow else "none beyond the current WIDE set")

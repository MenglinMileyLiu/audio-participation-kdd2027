#!/usr/bin/env python3
"""
Convert the full paper (main.tex + sections/ + appendix/) to the `subfiles`
workflow: each section file gains a tiny wrapper so it compiles on its own
(borrowing main's preamble), while main.tex still builds the whole paper.
Idempotent: skips files already wrapped.
"""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"

# 1. load subfiles in the preamble (last package)
pre = (PAPER / "preamble.tex").read_text()
if "usepackage{subfiles}" not in pre:
    pre = pre.rstrip() + "\n\n\\usepackage{subfiles}   % each section file can also compile on its own\n"
    (PAPER / "preamble.tex").write_text(pre)

# 2. wrap each section/appendix fragment as a subfile
HEAD = "\\documentclass[../main.tex]{subfiles}\n\\begin{document}\n"
TAIL = "\n\\end{document}\n"
for d in ("sections", "appendix"):
    for f in sorted((PAPER / d).glob("*.tex")):
        c = f.read_text()
        if "{subfiles}" in c:
            continue
        f.write_text(HEAD + c.strip() + TAIL)

# 3. main.tex: \input{sections/..}/\input{appendix/..} -> \subfile{..}
m = (PAPER / "main.tex").read_text()
m = re.sub(r"\\input\{(sections/[^}]+)\}", r"\\subfile{\1}", m)
m = re.sub(r"\\input\{(appendix/[^}]+)\}", r"\\subfile{\1}", m)
(PAPER / "main.tex").write_text(m)
print("full paper converted to subfiles (preamble + sections/ + appendix/ + main.tex)")

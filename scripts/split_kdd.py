#!/usr/bin/env python3
"""
Split the generated paper/kdd_main.tex into a modular KDD project (mirrors the
full-paper layout) so coauthors can organize/edit it section by section:

  paper/kdd_main.tex          <- skeleton: \\documentclass + \\input list only
  paper/kdd_preamble.tex      <- acmart packages + macros
  paper/kdd_frontmatter.tex   <- title, authors, abstract, keywords
  paper/kdd_sections/*.tex    <- body sections
  paper/kdd_appendix/*.tex    <- appendix sections (incl. moved algorithms/stats)

Run AFTER build_kdd_tex.py + trim_kdd.py. Sections are split dynamically by
\\section, so trims that add/remove appendix sections are handled automatically.
"""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
text = (PAPER / "kdd_main.tex").read_text()

docclass = re.search(r"\\documentclass[^\n]*\n", text).group(0)
bd = text.index(r"\begin{document}")
preamble = text[len(docclass):bd].strip() + "\n"          # packages + macros
rest = text[bd + len(r"\begin{document}"):]

first_sec = rest.index(r"\section{")
frontmatter = rest[:first_sec].strip() + "\n"             # title..\maketitle + abstract + keywords
tail = rest[first_sec:]

end = tail.index(r"\end{document}")
appx = tail.index(r"\appendix")
bib = tail.index(r"\bibliographystyle") if r"\bibliographystyle" in tail[:appx] else tail.index(r"\bibliography{")
body_region = tail[:bib]
appendix_region = tail[appx + len(r"\appendix"):end]


def slug(title):
    s = re.sub(r"\\[a-zA-Z]+|\{|\}|\\", "", title)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s[:40]


def split_secs(region):
    out = []
    for p in re.split(r"(?=\\section\{)", region):
        if p.lstrip().startswith(r"\section{"):
            title = re.match(r"\\section\{(.+?)\}", p.lstrip()).group(1)
            out.append((title, p.rstrip() + "\n"))
    return out


body = split_secs(body_region)
appx_secs = split_secs(appendix_region)

(PAPER / "kdd_sections").mkdir(exist_ok=True)
(PAPER / "kdd_appendix").mkdir(exist_ok=True)
(PAPER / "kdd_preamble.tex").write_text(preamble)
(PAPER / "kdd_frontmatter.tex").write_text(frontmatter)

# wrap each fragment as a subfile so it can compile on its own
HEAD = "\\documentclass[../kdd_main.tex]{subfiles}\n\\begin{document}\n"
TAIL = "\n\\end{document}\n"
body_files, appx_files = [], []
for i, (title, content) in enumerate(body, 1):
    name = f"{i:02d}_{slug(title)}"
    (PAPER / "kdd_sections" / f"{name}.tex").write_text(HEAD + content.strip() + TAIL)
    body_files.append(name)
for i, (title, content) in enumerate(appx_secs):
    name = f"{chr(65+i)}_{slug(title)}"
    (PAPER / "kdd_appendix" / f"{name}.tex").write_text(HEAD + content.strip() + TAIL)
    appx_files.append(name)

skel = docclass + "\\input{kdd_preamble}\n\n\\begin{document}\n\\input{kdd_frontmatter}\n\n"
skel += "% ============================ BODY ============================\n"
skel += "".join(f"\\subfile{{kdd_sections/{n}}}\n" for n in body_files)
skel += "\n\\bibliographystyle{ACM-Reference-Format}\n\\bibliography{references}\n\n\\appendix\n"
skel += "% ========================== APPENDIX ==========================\n"
skel += "".join(f"\\subfile{{kdd_appendix/{n}}}\n" for n in appx_files)
skel += "\n\\end{document}\n"
(PAPER / "kdd_main.tex").write_text(skel)

print(f"KDD split: {len(body_files)} body + {len(appx_files)} appendix sections")
print("  kdd_main.tex is now a skeleton (preamble/frontmatter/sections extracted)")

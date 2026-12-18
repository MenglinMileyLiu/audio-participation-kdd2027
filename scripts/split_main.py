#!/usr/bin/env python3
"""
Split the monolithic paper/main.tex into one file per section, with main.tex
becoming a thin driver that \\input{}s them. Coauthors then each edit their own
section file instead of fighting over one giant file.

Layout produced:
  paper/main.tex               <- preamble + title/abstract + \\input list (driver)
  paper/main_full_backup.tex   <- untouched copy of the original monolith
  paper/sections/NN_*.tex      <- one body section each
  paper/appendix/X_*.tex       <- one appendix section each
"""
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
text = (PAPER / "main.tex").read_text()
(PAPER / "main_full_backup.tex").write_text(text)          # safety backup

intro = text.index(r"\section{Introduction}")
front = text[:intro]                                        # preamble + front matter
rest = text[intro:]

bib_idx = rest.index(r"\bibliography{references}")
app_idx = rest.index(r"\appendix")
end_idx = rest.index(r"\end{document}")
body_region = rest[:bib_idx]
appendix_region = rest[app_idx + len(r"\appendix"):end_idx]


def split_sections(region):
    out = []
    for p in re.split(r"(?=\\section\{)", region):
        if p.lstrip().startswith(r"\section{"):
            out.append(p.rstrip() + "\n")
    return out


body = split_sections(body_region)
appx = split_sections(appendix_region)

BODY_NAMES = ["01_introduction", "02_related_work", "03_data", "04_method",
              "05_validation", "06_application", "07_discussion"]
APPX_NAMES = ["A_data_collection", "B_prompt_variants", "C_diarization_validation",
              "D_ground_truth", "E_error_propagation", "F_additional_tables",
              "G_asr_comparison", "H_theory"]
assert len(body) == len(BODY_NAMES), f"{len(body)} body sections, expected {len(BODY_NAMES)}"
assert len(appx) == len(APPX_NAMES), f"{len(appx)} appendix sections, expected {len(APPX_NAMES)}"

(PAPER / "sections").mkdir(exist_ok=True)
(PAPER / "appendix").mkdir(exist_ok=True)
for name, content in zip(BODY_NAMES, body):
    (PAPER / "sections" / f"{name}.tex").write_text(content)
for name, content in zip(APPX_NAMES, appx):
    (PAPER / "appendix" / f"{name}.tex").write_text(content)

driver = front.rstrip() + "\n\n"
driver += "% ============================ BODY ============================\n"
driver += "".join(f"\\input{{sections/{n}}}\n" for n in BODY_NAMES)
driver += "\n\\clearpage\n\\bibliography{references}\n\n\\clearpage\n\\appendix\n\n"
driver += "% ========================== APPENDIX ==========================\n"
driver += "".join(f"\\input{{appendix/{n}}}\n" for n in APPX_NAMES)
driver += "\n\\end{document}\n"
(PAPER / "main.tex").write_text(driver)

print(f"split into {len(body)} body + {len(appx)} appendix files")
print("  main.tex is now a driver; original saved as main_full_backup.tex")

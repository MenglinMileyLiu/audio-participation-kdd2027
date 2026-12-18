#!/usr/bin/env python3
"""
Trim paper/kdd_main.tex toward the KDD ~9-page main-body limit by:
  - compressing the ~1,580-word Related Work into a tight section,
  - relocating the two algorithms, the bootstrap/window figures, the McNemar /
    error-complementarity paragraphs, and the Robustness subsection into the
    appendix (which is supplementary and does not count against the page limit).
Labels are preserved so cross-references still resolve. Idempotent-ish: run on a
freshly generated kdd_main.tex.
"""
import re
from pathlib import Path

p = Path(__file__).resolve().parents[1] / "paper" / "kdd_main.tex"
t = p.read_text()
moved_alg, moved_fig, moved_txt = [], [], []


def cut(pattern, store, flags=re.S):
    global t
    for m in re.findall(pattern, t, flags):
        store.append(m)
        t = t.replace(m, "", 1)


# 1. algorithms
cut(r"\\begin\{algorithm\*\}.*?\\end\{algorithm\*\}", moved_alg)

# 2. bootstrap + sliding-window figures (keep pipeline, participation, covid figs).
#    Isolate each figure* block individually, then pick by label -- do NOT use a
#    spanning \begin{figure*}.*?LABEL regex (it swallows earlier figures).
for block in re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", t, re.S):
    if "fig:bootstrap" in block or "fig:window" in block:
        moved_fig.append(block); t = t.replace(block, "", 1)

# 3. detailed-stats paragraphs (cut to the next blank line)
for marker in (r"\\paragraph\{Statistical comparison\.\}",
               r"\\paragraph\{Error complementarity\.\}"):
    m = re.search(marker + r".*?(?=\n\n)", t, re.S)
    if m:
        moved_txt.append(m.group(0)); t = t.replace(m.group(0), "", 1)

# 4. Robustness subsection (cut to the next \subsection or \section -- NOT past
#    the following \subsection{Comparison...} which must stay in the body)
m = re.search(r"\\subsection\{Robustness Across Speaker Characteristics\}.*?(?=\\subsection\{|\\section\{)", t, re.S)
if m:
    moved_txt.append(m.group(0)); t = t.replace(m.group(0), "", 1)

# 4b. detailed supervised-baseline content (keep Table 6 + a short summary in body)
#     move: Table 7, the long feature-description para, embeddings, feature
#     importance, and cross-city LOCO.
for block in re.findall(r"\\begin\{table\*\}.*?\\end\{table\*\}", t, re.S):
    if "tab:prosodic" in block:            # Table 7 only (isolate per-block, not spanning)
        moved_fig.append(block); t = t.replace(block, "", 1); break
for pat in (r"We compare against two families of supervised baselines\..*?(?=\n\n)",
            r"The speaker embedding baselines are informative.*?(?=\n\n)",
            r"Feature importance analysis of the prosodic.*?(?=\n\n)",
            r"\\paragraph\{Cross-city generalization\.\}.*?(?=\\section\{)"):
    m = re.search(pat, t, re.S)
    if m:
        moved_txt.append(m.group(0)); t = t.replace(m.group(0), "", 1)

# 5. compress Related Work (replace the whole section up to \section{Data})
COMPRESSED = r"""\section{Related Work}
\label{sec:background}

\noindent\textbf{Participation and public comment.} Research on political participation has centered on voting, contributions, and contacting officials \citep{verba1995voice, brady1995beyond}; studies of local public comment rely on labor-intensive manual coding of minutes or transcripts \citep{einstein2019still, einstein2020neighborhood, sahn2024public}, which limits them to small samples. The obstacle is scale: a single council meeting runs for hours and features dozens of speakers.

\noindent\textbf{From transcription to audio.} The dominant computational approach, Text-as-Data \citep{grimmer2013text}, requires transcription and inherits the cost and documented bias of automatic speech recognition \citep{koenecke2020racial}. Recent local-politics pipelines use ASR and diarization as infrastructure to produce text for downstream analysis \citep{martin2026participation, xu2025publicspeak, barari2023localview}, discarding the acoustic and turn-taking signal. A parallel ``Audio-as-Data'' line analyzes the speech signal directly---pitch, arousal, prosody \citep{dietrich2019pitch, knox2021dynamic, mestre2025potential}---but studies elite speakers (legislators, judges, candidates); none measures mass participation.

\noindent\textbf{This work} brings audio-native analysis to democratic participation: we classify speaker roles directly from audio with a multimodal LLM---no transcription, no linkage to external voter or property records---and exploit meeting structure through iterative bootstrapping and a sliding-window ensemble.

"""
m = re.search(r"\\section\{Participation, Measurement, and Audio Data\}.*?(?=\\section\{Data\})", t, re.S)
t = t[:m.start()] + COMPRESSED + t[m.end():]

# 6. drop into the appendix (right after \appendix)
add = "\n\\section{Algorithms}\n" + "\n\n".join(moved_alg)
add += "\n\n\\section{Additional Validation Detail}\n" + "\n\n".join(moved_fig + moved_txt) + "\n"
t = t.replace(r"\appendix", r"\appendix" + "\n" + add, 1)

p.write_text(t)
print(f"moved: {len(moved_alg)} algorithms, {len(moved_fig)} figures, {len(moved_txt)} text blocks")
print("compressed Related Work; wrote kdd_main.tex")

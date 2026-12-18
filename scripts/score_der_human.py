#!/usr/bin/env python3
"""
Compute DER / JER from the RA dense speaker-turn annotations (Ge Shi's §5.1 ask).

Reference  = each RA's corrected.txt (Audacity label track: start\\tend\\tspeaker)
Hypothesis = the pyannote diarization for that meeting (DER_benchmark/hypothesis/*.rttm)

Reports per-annotation DER/JER, a speech-weighted aggregate, and inter-annotator
DER for the double-annotated meetings (reliability of the human reference).
Caveat: RAs corrected the pyannote draft, so DER is a (mild) lower bound.
"""
import csv
import glob
import os
import re
from difflib import SequenceMatcher

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HYP_DIR = os.path.join(ROOT, "DER_benchmark", "hypothesis")
HUMAN = "/tmp/human_labels"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load_track(path, uri):
    ann = Annotation(uri=uri)
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        if len(p) < 3:
            continue
        try:
            s, e = float(p[0]), float(p[1])
        except ValueError:
            continue
        if e > s and p[2].strip():
            ann[Segment(s, e)] = p[2].strip()
    return ann


def load_rttm(path, uri):
    ann = Annotation(uri=uri)
    for line in open(path):
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s, d = float(f[3]), float(f[4])
            if d > 0:
                ann[Segment(s, s + d)] = f[7]
    return ann


# canonical pyannote hypotheses
hyps = {os.path.basename(p)[:-5]: load_rttm(p, os.path.basename(p)[:-5])
        for p in glob.glob(os.path.join(HYP_DIR, "*.rttm"))}
slugs = list(hyps)


def match_slug(folder):
    return max(slugs, key=lambda s: SequenceMatcher(None, norm(folder), norm(s)).ratio())


def annotator(path):
    low = path.lower()
    return ("Lym" if "lym" in low else "Jiang" if "jiang" in low else
            "Mao" if "mao" in low else "?")


rows = []
by_meeting = {}   # slug -> list of (annotator, reference Annotation)
for f in glob.glob(f"{HUMAN}/**/corrected.txt", recursive=True):
    if "__MACOSX" in f:
        continue
    folder = os.path.basename(os.path.dirname(f))
    slug = match_slug(folder)
    ref = load_track(f, slug)
    if len(ref) == 0:
        continue
    hyp = hyps[slug]
    der = DiarizationErrorRate(collar=0.25)(ref, hyp, detailed=True)
    der0 = DiarizationErrorRate(collar=0.0)(ref, hyp)
    jer = JaccardErrorRate(collar=0.25)(ref, hyp)
    dur = ref.get_timeline().duration()
    ann = annotator(f)
    rows.append(dict(meeting=slug, annotator=ann, ref_dur=round(dur, 1),
                     ref_spk=len(ref.labels()), hyp_spk=len(hyp.labels()),
                     DER=round(der["diarization error rate"], 4),
                     miss=round(der["missed detection"] / der["total"], 4),
                     fa=round(der["false alarm"] / der["total"], 4),
                     conf=round(der["confusion"] / der["total"], 4),
                     DER_nocollar=round(der0, 4), JER=round(jer, 4)))
    by_meeting.setdefault(slug, []).append((ann, ref))

rows.sort(key=lambda r: (r["meeting"], r["annotator"]))
out = os.path.join(ROOT, "DER_benchmark", "der_jer_results.csv")
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"{'meeting':52} {'RA':6} {'N':4} {'DER':>7} {'JER':>7} {'DER0':>7}  miss/fa/conf")
for r in rows:
    print(f"{r['meeting'][:52]:52} {r['annotator']:6} {r['ref_dur']:4.0f} "
          f"{r['DER']:7.1%} {r['JER']:7.1%} {r['DER_nocollar']:7.1%}  "
          f"{r['miss']:.0%}/{r['fa']:.0%}/{r['conf']:.0%}")

w = [r["ref_dur"] for r in rows]
wder = sum(r["DER"] * r["ref_dur"] for r in rows) / sum(w)
wjer = sum(r["JER"] * r["ref_dur"] for r in rows) / sum(w)
wder0 = sum(r["DER_nocollar"] * r["ref_dur"] for r in rows) / sum(w)
print(f"\nAnnotations: {len(rows)}  |  unique meetings: {len(by_meeting)}")
print(f"Speech-weighted DER: {wder:.1%}  (no-collar {wder0:.1%})   JER: {wjer:.1%}")

# inter-annotator DER (reliability of the human reference)
iaa = []
for slug, lst in by_meeting.items():
    if len(lst) >= 2:
        (a1, r1), (a2, r2) = lst[0], lst[1]
        d = DiarizationErrorRate(collar=0.25)(r1, r2)
        iaa.append(d)
        print(f"  IAA {slug[:44]:44} {a1} vs {a2}: DER {d:.1%}")
if iaa:
    print(f"Mean inter-annotator DER (reference reliability): {sum(iaa)/len(iaa):.1%}  (n={len(iaa)})")
print(f"\nWrote {out}")

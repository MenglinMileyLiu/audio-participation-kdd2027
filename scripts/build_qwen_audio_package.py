#!/usr/bin/env python3
"""
Build a self-contained hand-off package for the open-source-audio Table 6 row.

An RA with a GPU (but no project knowledge, no repo, no Dropbox) should be able
to unzip the package, run ONE command, and send back predictions.csv.

This script extracts the exact clips already used by the ASR+text baseline
(asr_transcripts.csv rows with asr_ok==1 -> audio was locally readable), so the
open-source-audio row is evaluated on the SAME speakers as the other Table 6 rows.

Output package: qwen_audio_baseline/
  audio/<uid>__c<i>.flac      the clips (16 kHz mono FLAC; small, no ffmpeg needed to read)
  manifest.csv                speaker_uid + clip filenames  (NO ground-truth labels)
  run_classification.py       the RA runs this            (written by write_ra_files.py)
  README.md, requirements.txt

Ground-truth labels are NOT in the package -- we score predictions.csv ourselves.
"""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPTS = ROOT / "output/asr_text_baseline/asr_transcripts.csv"
AUDIO_ROOT = Path(os.path.expanduser(
    os.environ.get("AUDIO_ROOT",
                   "~/Library/CloudStorage/Dropbox/Local_Audio/rent_control_cities")))
PKG = ROOT / "qwen_audio_baseline"
CLIPS = PKG / "audio"
SR = 16000
PAD = 0.5
MAX_CLIPS = 3


def slug(city, meeting, spk):
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", f"{city}__{meeting}__{spk}").strip("_")[:110]


def audio_index():
    idx = {}
    for ext in ("*.mp3", "*.wav", "*.m4a"):
        for p in AUDIO_ROOT.rglob(ext):
            idx.setdefault(p.name, p)
    return idx


def extract(src, start, end, out):
    a = max(0.0, start - PAD)
    dur = (end - start) + 2 * PAD
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{a:.3f}",
                    "-t", f"{dur:.3f}", "-i", str(src), "-ac", "1", "-ar", str(SR),
                    "-y", str(out)], check=True, timeout=180)


def main():
    CLIPS.mkdir(parents=True, exist_ok=True)
    tr = pd.read_csv(TRANSCRIPTS)
    tr = tr[tr["asr_ok"] == 1].copy()          # only clips whose audio was locally readable
    idx = audio_index()

    man = {}   # uid -> {"clips":[...], meta}
    n_clip = 0
    for r in tr.itertuples():
        src = idx.get(Path(str(r.audio_file)).name)
        if src is None:
            continue
        uid = slug(r.city, r.meeting, r.speaker_id)
        entry = man.setdefault(uid, [])
        if len(entry) >= MAX_CLIPS:
            continue
        out = CLIPS / f"{uid}__c{len(entry)}.flac"
        if not out.exists():
            try:
                extract(src, float(r.start), float(r.end), out)
            except Exception as e:
                print(f"  [skip] {uid}: {e}", file=sys.stderr)
                continue
        entry.append(out.name)
        n_clip += 1
        if n_clip % 100 == 0:
            print(f"  extracted {n_clip} clips ...", flush=True)

    rows = []
    for uid, clips in man.items():
        row = {"speaker_uid": uid}
        for i, c in enumerate(clips):
            row[f"clip{i+1}"] = c
        rows.append(row)
    mdf = pd.DataFrame(rows).fillna("")
    mdf.to_csv(PKG / "manifest.csv", index=False)
    print(f"\nPackage: {PKG}")
    print(f"  speakers: {len(mdf)}   clips: {n_clip}")
    print(f"  audio size: {sum(f.stat().st_size for f in CLIPS.glob('*.flac'))/1e6:.0f} MB")
    print(f"  wrote {PKG/'manifest.csv'}")


if __name__ == "__main__":
    main()

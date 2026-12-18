"""
Audio-as-Data vs. Audio-to-Text-to-Data: head-to-head baseline.

Answers the reviewer/advisor question: does the conventional pipeline
(audio -> ASR transcript -> text classifier) match the audio-direct MLLM,
and where does it break down?

The two arms differ in EXACTLY ONE thing -- the modality:
  - AUDIO arm  : Gemini classifies the raw clip          (already in production results)
  - TEXT arm   : Whisper transcribes the clip, then Gemini-text / a supervised
                 classifier labels the transcript.
Everything else is held fixed: same ground-truth speakers, same clips
(same diarization segments), same speaker-level majority aggregation, same eval.

Headline analysis is NOT "audio is more accurate." Role is heavily lexically
marked, so on clean speech text ties. The claim we test is robustness:
  overall accuracy comparable, but on low-ASR-quality clips (noisy / short /
  accented public-comment speech) the text arm collapses while audio holds.
We therefore stratify every result by an ASR-quality proxy.

Stages (run independently; each checkpoints to CSV):
  index   -- report which ground-truth meetings' audio is resolvable on disk
  extract -- pull clips for the GT speakers from raw audio via diarization timestamps
  asr     -- transcribe clips with Whisper (faster-whisper, large-v3) + quality metrics
  classify-- Gemini text-only + TF-IDF supervised baseline on transcripts
  report  -- merge with the audio arm, compute metrics, stratify by ASR quality

Usage:
  export GEMINI_API_KEY=...                       # never hardcode
  export AUDIO_ROOT="$HOME/Library/CloudStorage/Dropbox/<...>/audio"
  python experiments/asr_text_baseline.py index           # see what's resolvable
  python experiments/asr_text_baseline.py extract --sample 400
  python experiments/asr_text_baseline.py asr
  python experiments/asr_text_baseline.py classify
  python experiments/asr_text_baseline.py report
"""

from __future__ import annotations

import os
# The HF "Xet" storage backend (hf-xet) hangs on model download in this environment
# (0% CPU deadlock). Disable it before any HF import. Set these before importing torch/transformers.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================================
# CONFIG
# ============================================================================
ROOT = Path(__file__).resolve().parents[1]

# Production cities only (East Palo Alto / dev cities excluded from evaluation).
PRODUCTION_CITIES = ["Asbury_Park", "Brockton", "Inglewood", "Jersey_City", "New_Brunswick"]

# city label (as in ground truth) -> diarization/<dir>
CITY_DIR = {
    "Asbury_Park": "Asbury",
    "Brockton": "Brockton",
    "Inglewood": "Inglewood",
    "Jersey_City": "Jersey",
    "New_Brunswick": "NB",
    "East_Palo_Alto": "East",
}

# Ground-truth consensus files. R8 excluded (low IRR); R1/R3 are dev.
GT_ROUNDS = [2, 4, 5, 6, 7]
GT_FILE = ROOT / "output/ra_annotation/round{r}_results/consensus_ground_truth.csv"

DIAR_DIR = ROOT / "diarization"
OUT_DIR = ROOT / "output/asr_text_baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLIPS_CSV = OUT_DIR / "selected_clips.csv"        # one row per (speaker, clip)
TRANSCRIPTS_CSV = OUT_DIR / "asr_transcripts.csv"  # clips + transcript + quality
TEXT_PRED_CSV = OUT_DIR / "text_predictions.csv"   # speaker-level text-arm labels
GEMINI_CKPT = OUT_DIR / "gemini_text_checkpoint.csv"  # incremental cache of Gemini labels
REPORT_CSV = OUT_DIR / "comparison_metrics.csv"
STRATA_CSV = OUT_DIR / "comparison_by_asr_quality.csv"

# Audio-arm (already computed) majority-vote production labels, for side-by-side.
AUDIO_RESULTS = {
    "5shot": ROOT / "output/production_results_5shot/ALL_CITIES_5shot_results.csv",
    "pass3": ROOT / "output/production_results/ALL_CITIES_pass3_results.csv",
    "window2b": ROOT / "output/production_results_window2b/ALL_CITIES_window2b_results.csv",
}

AUDIO_ROOT = os.environ.get("AUDIO_ROOT", "")  # where the raw mp3s live (Dropbox)
SR = 16000
PAD_SEC = 0.5                  # small pad; transcription needs less context than the MLLM
MAX_CLIPS_PER_SPEAKER = 3      # first / middle / last, mirroring the audio pipeline
WHISPER_MODEL = "openai/whisper-large-v3"  # give the TEXT arm its best shot; pilot via --model openai/whisper-tiny.en
GEMINI_MODEL = "gemini-2.5-flash"

# Mirror of the production minimal audio prompt, adapted to a transcript.
TEXT_PROMPT = """You are reading a transcript of one speaker from a city council meeting.
Classify the speaker as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Transcript:
\"\"\"{transcript}\"\"\"

Respond with ONLY ONE WORD: either "official" or "citizen".
Response (one word only):"""


# ============================================================================
# GROUND TRUTH
# ============================================================================
def load_ground_truth() -> pd.DataFrame:
    frames = []
    for r in GT_ROUNDS:
        f = Path(str(GT_FILE).format(r=r))
        if not f.exists():
            print(f"  [warn] missing GT round file: {f}", file=sys.stderr)
            continue
        df = pd.read_csv(f)
        df["round"] = r
        frames.append(df)
    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt["city"].isin(PRODUCTION_CITIES)].copy()
    gt = gt[gt["consensus_label"].isin(["official", "citizen"])].copy()
    # one label per (city, meeting, speaker); keep the latest round if duplicated
    gt = gt.sort_values("round").drop_duplicates(["city", "meeting", "speaker_id"], keep="last")
    return gt.reset_index(drop=True)


def features_path(city: str, meeting: str) -> Path:
    return DIAR_DIR / CITY_DIR[city] / f"{meeting}_pyannote_features.csv"


def select_segments(city: str, meeting: str, speaker_id: str):
    """Return up to MAX_CLIPS_PER_SPEAKER (start, end, audio_file) tuples
    (first / middle / last by start_time), mirroring the audio pipeline."""
    fp = features_path(city, meeting)
    if not fp.exists():
        return None  # diarization output not found for this meeting
    df = pd.read_csv(fp)
    df = df[df["speaker_id"] == speaker_id].sort_values("start_time")
    if df.empty:
        return []
    if len(df) <= MAX_CLIPS_PER_SPEAKER:
        idx = range(len(df))
    else:
        idx = [0, len(df) // 2, len(df) - 1]
    rows = df.iloc[list(idx)]
    return [(float(r.start_time), float(r.end_time), str(r.audio_file)) for r in rows.itertuples()]


# ============================================================================
# AUDIO LOCATION
# ============================================================================
_audio_index = None


def build_audio_index():
    """Index every audio file reachable under AUDIO_ROOT, by basename and stem."""
    global _audio_index
    if _audio_index is not None:
        return _audio_index
    _audio_index = {}
    if not AUDIO_ROOT:
        return _audio_index
    root = Path(os.path.expanduser(AUDIO_ROOT))
    for ext in ("*.mp3", "*.wav", "*.m4a"):
        for p in root.rglob(ext):
            _audio_index[p.name] = p
            _audio_index.setdefault(p.stem, p)  # match even if extension differs
    return _audio_index


def locate_audio(audio_file: str):
    idx = build_audio_index()
    name = Path(audio_file).name
    if name in idx:
        return idx[name]
    if Path(audio_file).stem in idx:
        return idx[Path(audio_file).stem]
    return None


# ============================================================================
# STAGE: index -- what's resolvable before any heavy work
# ============================================================================
def stage_index(args):
    gt = load_ground_truth()
    print(f"Ground-truth speakers (production, official/citizen): {len(gt)}")
    print(f"  by city: {gt['city'].value_counts().to_dict()}")
    print(f"  by label: {gt['consensus_label'].value_counts().to_dict()}")

    have_diar = miss_diar = 0
    needed_audio = set()
    for row in gt.itertuples():
        segs = select_segments(row.city, row.meeting, row.speaker_id)
        if segs is None:
            miss_diar += 1
            continue
        have_diar += 1
        for _, _, af in segs:
            needed_audio.add(af)
    print(f"\nDiarization output found: {have_diar}   missing: {miss_diar}")
    print(f"Distinct source audio files needed: {len(needed_audio)}")

    if AUDIO_ROOT:
        resolvable = sum(1 for af in needed_audio if locate_audio(af))
        print(f"AUDIO_ROOT = {AUDIO_ROOT}")
        print(f"  audio files resolvable on disk: {resolvable} / {len(needed_audio)}")
        missing = sorted(af for af in needed_audio if not locate_audio(af))
        if missing:
            mf = OUT_DIR / "audio_files_to_make_available.txt"
            mf.write_text("\n".join(missing))
            print(f"  -> {len(missing)} missing; list written to {mf}")
            print("     (in Dropbox, 'make available offline' for these meetings)")
    else:
        print("\nAUDIO_ROOT not set. Set it to the Dropbox audio folder, then re-run `index`.")
        nf = OUT_DIR / "audio_files_needed.txt"
        nf.write_text("\n".join(sorted(needed_audio)))
        print(f"List of {len(needed_audio)} needed audio files written to {nf}")


# ============================================================================
# STAGE: extract -- pick clips, sample, write CLIPS_CSV (no audio decode yet)
# ============================================================================
def stage_extract(args):
    gt = load_ground_truth()
    rows = []
    for r in gt.itertuples():
        segs = select_segments(r.city, r.meeting, r.speaker_id)
        if not segs:
            continue
        for ci, (start, end, af) in enumerate(segs):
            rows.append(dict(city=r.city, meeting=r.meeting, speaker_id=r.speaker_id,
                             consensus_label=r.consensus_label, round=r.round,
                             clip_idx=ci, start=start, end=end, audio_file=af,
                             duration=round(end - start, 3)))
    clips = pd.DataFrame(rows)

    # Stratified subsample of SPEAKERS (oversample citizens -- the rare, hard class).
    if args.sample:
        spk = clips[["city", "meeting", "speaker_id", "consensus_label"]].drop_duplicates()
        rng = np.random.default_rng(20260617)
        cit = spk[spk.consensus_label == "citizen"]
        off = spk[spk.consensus_label == "official"]
        n_cit = min(len(cit), args.sample // 2)
        n_off = min(len(off), args.sample - n_cit)
        keep = pd.concat([cit.sample(n_cit, random_state=0), off.sample(n_off, random_state=1)])
        clips = clips.merge(keep[["city", "meeting", "speaker_id"]],
                            on=["city", "meeting", "speaker_id"])
        print(f"Sampled {len(keep)} speakers ({n_cit} citizen / {n_off} official)")

    clips.to_csv(CLIPS_CSV, index=False)
    n_spk = clips[["city", "meeting", "speaker_id"]].drop_duplicates().shape[0]
    print(f"Wrote {len(clips)} clips for {n_spk} speakers -> {CLIPS_CSV}")


# ============================================================================
# STAGE: asr -- transcribe each clip + capture quality metrics
# ============================================================================
def _is_local(path: Path) -> bool:
    """Online-only Dropbox files are dataless (st_blocks == 0)."""
    try:
        return getattr(path.stat(), "st_blocks", 1) != 0
    except OSError:
        return False


def _ffmpeg_clip(audio_path: Path, start: float, end: float) -> np.ndarray:
    """Extract [start-PAD, end+PAD] as 16k mono float32 using ffmpeg input-seek.
    Decodes only the clip window, not the whole (multi-hour) meeting."""
    import subprocess, tempfile, soundfile as sf
    a = max(0.0, start - PAD_SEC)
    dur = (end - start) + 2 * PAD_SEC
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{a:.3f}",
             "-t", f"{dur:.3f}", "-i", str(audio_path), "-ac", "1", "-ar", str(SR),
             "-y", tmp],
            check=True, timeout=180)
        y, _ = sf.read(tmp, dtype="float32")
        return y if y.ndim == 1 else y.mean(axis=1)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _snr_db(clip: np.ndarray) -> float:
    """Cheap acoustic-quality proxy, independent of the ASR model: ratio of loud
    (speech) frames to quiet (noise-floor) frames, in dB. Higher = cleaner."""
    if clip.size < SR // 10:
        return np.nan
    win = int(0.025 * SR)
    n = len(clip) // win
    if n < 4:
        return np.nan
    rms = np.sqrt((clip[: n * win].reshape(n, win) ** 2).mean(axis=1) + 1e-12)
    hi, lo = np.percentile(rms, 90), np.percentile(rms, 10)
    return float(20 * np.log10((hi + 1e-9) / (lo + 1e-9)))


def stage_asr(args):
    if not CLIPS_CSV.exists():
        sys.exit("Run `extract` first.")
    clips = pd.read_csv(CLIPS_CSV)

    from transformers import pipeline
    model_name = args.model or WHISPER_MODEL
    print(f"Loading Whisper {model_name} (transformers/cpu) ...", flush=True)
    asr = pipeline("automatic-speech-recognition", model=model_name,
                   chunk_length_s=30, device=-1)
    print("Model ready.", flush=True)

    # resume support
    done = set()
    if TRANSCRIPTS_CSV.exists() and not args.overwrite:
        prev = pd.read_csv(TRANSCRIPTS_CSV)
        done = set(zip(prev.audio_file, prev.start, prev.speaker_id))
        print(f"Resuming; {len(done)} clips already transcribed.", flush=True)

    fieldnames = list(clips.columns) + ["transcript", "snr_db", "n_words", "words_per_sec", "asr_ok"]
    mode = "a" if (TRANSCRIPTS_CSV.exists() and not args.overwrite) else "w"
    # Process clips grouped BY MEETING: decode each audio file once, slice in memory.
    # (Avoids librosa's O(offset) re-decode per clip and re-downloading files.)
    n_done = 0
    with open(TRANSCRIPTS_CSV, mode, newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        if mode == "w":
            w.writeheader()
        for fi, (af, grp) in enumerate(clips.groupby("audio_file")):
            ap = locate_audio(af)
            skip = ap is None or (args.local_only and not _is_local(ap))
            if skip:
                reason = "not found" if ap is None else "online-only (skipped)"
                print(f"[{fi+1}] SKIP {af}: {reason}", flush=True)
                for row in grp.itertuples():
                    if (af, row.start, row.speaker_id) in done:
                        continue
                    rec = {c: getattr(row, c) for c in clips.columns}
                    rec.update(transcript="", snr_db=np.nan, n_words=0,
                               words_per_sec=np.nan, asr_ok=0)
                    w.writerow(rec)
                fh.flush(); continue
            print(f"[{fi+1}] {af} ({len(grp)} clips) ...", flush=True)
            for row in grp.itertuples():
                if (af, row.start, row.speaker_id) in done:
                    continue
                rec = {c: getattr(row, c) for c in clips.columns}
                try:
                    clip = _ffmpeg_clip(ap, row.start, row.end)
                    text = (asr(clip)["text"] or "").strip()
                    nw = len(text.split())
                    dur = max(0.1, len(clip) / SR)
                    rec.update(transcript=text, snr_db=round(_snr_db(clip), 2),
                               n_words=nw, words_per_sec=round(nw / dur, 3), asr_ok=1)
                except Exception as e:  # noqa
                    rec.update(transcript="", snr_db=np.nan, n_words=0,
                               words_per_sec=np.nan, asr_ok=0)
                    print(f"    [asr err] @{row.start}: {e}", flush=True)
                w.writerow(rec); n_done += 1
            fh.flush()
            print(f"    done ({n_done} clips transcribed so far)", flush=True)
    print(f"Transcripts -> {TRANSCRIPTS_CSV}", flush=True)


# ============================================================================
# STAGE: classify -- Gemini-text + TF-IDF supervised, on the transcripts
# ============================================================================
def _speaker_transcripts(tr: pd.DataFrame) -> pd.DataFrame:
    """Concatenate clip transcripts to the speaker level (mirrors audio aggregation),
    carrying the worst (lowest) ASR quality across the speaker's clips."""
    g = (tr.sort_values("clip_idx")
           .groupby(["city", "meeting", "speaker_id", "consensus_label"], as_index=False)
           .agg(transcript=("transcript", lambda s: " ".join(x for x in s if isinstance(x, str))),
                snr_db=("snr_db", "min"),          # worst (noisiest) clip for the speaker
                n_words=("n_words", "sum"),
                duration=("duration", "sum")))
    return g


def _gemini_label(client, transcript: str, max_retries: int = 4) -> str:
    import time
    if not transcript or not transcript.strip():
        return "unknown"
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=TEXT_PROMPT.format(transcript=transcript[:4000]),
                config={"temperature": 0},
            )  # client-level http timeout guards against indefinite hangs
            t = (resp.text or "").lower()
            if "citizen" in t:
                return "citizen"
            if "official" in t:
                return "official"
            return "unknown"
        except Exception as e:  # noqa
            msg = str(e)
            if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < max_retries - 1:
                # free-tier quota is 5 req/min; back off and retry rather than dropping the speaker
                import re as _re
                m = _re.search(r"retry.*?(\d+(?:\.\d+)?)s", msg)
                wait = float(m.group(1)) + 1 if m else 15 * (attempt + 1)
                time.sleep(min(wait, 60))
                continue
            print(f"  [gemini err] {msg[:120]}", file=sys.stderr)
            return "unknown"
    return "unknown"


def stage_classify(args):
    if not TRANSCRIPTS_CSV.exists():
        sys.exit("Run `asr` first.")
    tr = pd.read_csv(TRANSCRIPTS_CSV)
    spk = _speaker_transcripts(tr)
    print(f"{len(spk)} speakers with concatenated transcripts.")

    # --- Arm 1: Gemini text-only (model held constant with the audio arm) ---
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        sys.exit("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment.")
    from google import genai
    from google.genai import types
    # client-level HTTP timeout: without it a single stalled request hangs forever (ms)
    client = genai.Client(api_key=api_key,
                          http_options=types.HttpOptions(timeout=60_000))

    # checkpoint/resume: cache speaker -> label so a restart doesn't redo calls
    ckpt = GEMINI_CKPT
    cache = {}
    if ckpt.exists():
        cdf = pd.read_csv(ckpt)
        cache = dict(zip(cdf["key"], cdf["text_gemini"]))
        print(f"Resuming Gemini arm; {len(cache)} cached.", flush=True)

    def _key(r):
        return f"{r.city}|{r.meeting}|{r.speaker_id}"

    labels, n_call = [], 0
    import time as _t
    t0 = _t.time()
    with open(ckpt, "a", newline="") as cf:
        cw = csv.writer(cf)
        if ckpt.stat().st_size == 0:
            cw.writerow(["key", "text_gemini"])
        for i, r in enumerate(spk.itertuples()):
            k = _key(r)
            if k in cache:
                labels.append(cache[k]); continue
            lab = _gemini_label(client, r.transcript)
            labels.append(lab); cache[k] = lab
            cw.writerow([k, lab]); cf.flush()
            if r.transcript and r.transcript.strip():
                n_call += 1
            if (i + 1) % 25 == 0:
                rate = n_call / max(1e-6, _t.time() - t0)
                print(f"  gemini {i+1}/{len(spk)} ({n_call} calls, {rate:.1f}/s)", flush=True)
    spk["text_gemini"] = labels
    print(f"Gemini arm done: {n_call} live calls.", flush=True)

    # --- Arm 2: supervised TF-IDF + logistic regression (grouped CV by meeting) ---
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold, cross_val_predict
    has_text = spk["transcript"].fillna("").str.strip().str.len() > 0
    sub = spk[has_text].copy()
    y = (sub["consensus_label"] == "citizen").astype(int).values
    groups = sub["meeting"].values
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
    pred = cross_val_predict(pipe, sub["transcript"].values, y,
                             groups=groups, cv=GroupKFold(n_splits=5))
    sub["text_tfidf"] = np.where(pred == 1, "citizen", "official")
    spk = spk.merge(sub[["city", "meeting", "speaker_id", "text_tfidf"]],
                    on=["city", "meeting", "speaker_id"], how="left")

    spk.to_csv(TEXT_PRED_CSV, index=False)
    print(f"Text-arm predictions -> {TEXT_PRED_CSV}")


# ============================================================================
# STAGE: report -- metrics + stratify by ASR quality, merged with audio arm
# ============================================================================
def _metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support
    mask = pd.Series(y_pred).isin(["official", "citizen"]).values
    yt, yp = np.asarray(y_true)[mask], np.asarray(y_pred)[mask]
    if len(yt) == 0:
        return dict(n=0, acc=np.nan, kappa=np.nan, cit_p=np.nan, cit_r=np.nan, cit_f1=np.nan)
    p, r, f1, _ = precision_recall_fscore_support(
        yt, yp, labels=["citizen"], average=None, zero_division=0)
    return dict(n=int(mask.sum()), acc=accuracy_score(yt, yp),
                kappa=cohen_kappa_score(yt, yp),
                cit_p=p[0], cit_r=r[0], cit_f1=f1[0])


def _audio_majority_for(speakers: pd.DataFrame) -> pd.Series:
    """Majority vote of the 3 production audio methods, restricted to our speakers."""
    keyed = {}
    for name, fp in AUDIO_RESULTS.items():
        if not fp.exists():
            print(f"  [warn] audio results missing: {fp}", file=sys.stderr); continue
        a = pd.read_csv(fp)[["city", "meeting", "speaker_id", "label"]]
        keyed[name] = a.set_index(["city", "meeting", "speaker_id"])["label"]
    def vote(row):
        labs = [keyed[n].get((row.city, row.meeting, row.speaker_id))
                for n in keyed if (row.city, row.meeting, row.speaker_id) in keyed[n].index]
        labs = [x for x in labs if isinstance(x, str)]
        if not labs:
            return np.nan
        return "citizen" if labs.count("citizen") > len(labs) / 2 else "official"
    return speakers.apply(vote, axis=1)


def stage_report(args):
    if not TEXT_PRED_CSV.exists():
        sys.exit("Run `classify` first.")
    spk = pd.read_csv(TEXT_PRED_CSV)
    spk["audio_majority"] = _audio_majority_for(spk)

    arms = ["audio_majority", "text_gemini", "text_tfidf"]
    valid = {"official", "citizen"}
    # FAIR comparison: restrict to speakers where EVERY arm produced a valid label
    # (text arms cover only speakers with transcripts; audio covers all). Otherwise
    # audio would be scored on a different, larger speaker set than the text arms.
    mask = np.ones(len(spk), dtype=bool)
    for a in arms:
        mask &= spk[a].isin(valid).values
    common = spk[mask]
    print(f"\nCommon evaluable speakers (valid label in all arms): {len(common)} "
          f"of {len(spk)} (text arms limited to transcribed speakers).")

    yt = common["consensus_label"].values
    rows = []
    for arm in arms:
        m = _metrics(yt, common[arm].values); m["arm"] = arm; rows.append(m)
    rep = pd.DataFrame(rows).set_index("arm")
    rep.to_csv(REPORT_CSV)
    print("\n=== Overall on the COMMON subset (modality is the only difference) ===")
    print(rep.round(3).to_string())
    # also report audio on the full GT, for context
    full_audio = _metrics(spk["consensus_label"].values, spk["audio_majority"].values)
    print(f"\n(context) audio_majority on all {full_audio['n']} GT speakers: "
          f"acc={full_audio['acc']:.3f}, cit_F1={full_audio['cit_f1']:.3f}")

    # --- the headline: stratify by acoustic quality (SNR proxy) ---
    q = spk.dropna(subset=["snr_db"]).copy()
    if len(q):
        q["snr_quartile"] = pd.qcut(q["snr_db"], 4,
                                    labels=["Q1 noisiest", "Q2", "Q3", "Q4 cleanest"],
                                    duplicates="drop")
        strata = []
        for lab, g in q.groupby("snr_quartile", observed=True):
            for arm in ["audio_majority", "text_gemini", "text_tfidf"]:
                m = _metrics(g["consensus_label"].values, g[arm].values)
                m.update(stratum=str(lab), arm=arm, mean_snr_db=round(g["snr_db"].mean(), 2))
                strata.append(m)
        sdf = pd.DataFrame(strata)
        sdf.to_csv(STRATA_CSV, index=False)
        print("\n=== Accuracy by acoustic-quality quartile (noisiest -> cleanest) ===")
        piv = sdf.pivot(index="stratum", columns="arm", values="acc").round(3)
        print(piv.to_string())
        print("\nExpected pattern: audio_majority ~flat across quartiles; "
              "text_* drops in Q1 (noisiest clips, where ASR fails).")
        print(f"\nWrote {REPORT_CSV} and {STRATA_CSV}")


# ============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("index")
    ex = sub.add_parser("extract"); ex.add_argument("--sample", type=int, default=0,
        help="stratified subsample to N speakers (oversamples citizens). 0 = all.")
    a = sub.add_parser("asr"); a.add_argument("--overwrite", action="store_true")
    a.add_argument("--model", default="", help="Whisper model (default large-v3; use 'small'/'medium' for a fast pilot)")
    a.add_argument("--local-only", action="store_true", help="skip online-only Dropbox files (use already-downloaded audio)")
    sub.add_parser("classify")
    sub.add_parser("report")
    args = ap.parse_args()
    {"index": stage_index, "extract": stage_extract, "asr": stage_asr,
     "classify": stage_classify, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()

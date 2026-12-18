#!/usr/bin/env python3
"""
W4 (reviewer): the audio-vs-text comparison is not matched. The audio arm in the
matched-N comparison (comparison_metrics.csv: `audio_majority` = 0.853) is the full
ENSEMBLE (5-shot + Pass-3 bootstrapping + window2b), while the text arm (`text_gemini`
= 0.818) is single-pass. This script gives the TEXT pipeline the SAME temporal
machinery and re-compares at matched N=593:

  - text 5-shot         (fixed exemplars, 4 official + 1 citizen per city, seed 42)
  - text Pass 0->3      (bootstrapping; k temporal-neighbor exemplars by first_appearance,
                         using the previous pass's predicted labels)
  - text window2b       (nearest transcribed neighbor before/after, labels from Pass 3)
  - ensemble            (majority vote of the three)

then reports accuracy vs. human GT overall and by SNR quartile, alongside the audio
ensemble (0.853) and the single-pass text baseline (0.818).

CONSTRAINT (documented): text temporal context is limited to speakers with a transcript
(n_words>0) -- an inherent cost of the text modality. Audio temporal exemplars can be
drawn from every diarized speaker; text ones cannot.

Runs on system python3 (fast pandas) and calls the Gemini REST API via stdlib urllib
(the google-genai SDK's import hangs in this environment). Parallel workers + checkpoint.

Usage (needs GEMINI_API_KEY in env):
  set -a; . ./.env; set +a
  python3 experiments/w4_text_temporal_ensemble.py --workers 6 --rpm 120
  python3 experiments/w4_text_temporal_ensemble.py --limit 6            # smoke test
  python3 experiments/w4_text_temporal_ensemble.py --score-only         # metrics from checkpoint
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXTPRED = PROJECT_ROOT / "output" / "asr_text_baseline" / "text_predictions.csv"
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
OUT_DIR = PROJECT_ROOT / "output" / "asr_text_baseline" / "w4_text_temporal"
CKPT = OUT_DIR / "checkpoint.csv"          # long format: method,passn,key,label
MODEL = "gemini-2.5-flash"
MAX_CHARS = 1500
K = 4
PASSES = 3
AUDIO_ENSEMBLE_ACC = 0.853                 # comparison_metrics.csv audio_majority
TEXT_SINGLEPASS_ACC = 0.818                 # comparison_metrics.csv text_gemini

# ----------------------------------------------------------------------------- data

def load_subset():
    df = pd.read_csv(TEXTPRED)
    df = df[df["consensus_label"].isin(["official", "citizen"])].copy()
    df = df[df["transcript"].notna() & (df["n_words"] > 0)].copy()
    df["transcript"] = df["transcript"].astype(str).str.slice(0, MAX_CHARS)
    m = pd.read_csv(MANIFEST, usecols=["city", "meeting", "speaker_id", "start_time"])
    first = m.groupby(["city", "meeting", "speaker_id"])["start_time"].min().reset_index(name="first_time")
    df = df.merge(first, on=["city", "meeting", "speaker_id"], how="left")
    df["first_time"] = df["first_time"].fillna(1e9)
    df = df.sort_values(["city", "meeting", "first_time"]).reset_index(drop=True)
    df["key"] = df["city"] + "||" + df["meeting"] + "||" + df["speaker_id"]
    return df


def fixed_exemplars(df, seed=42):
    ex = {}
    for city, g in df.groupby("city"):
        off = g[g["consensus_label"] == "official"]
        cit = g[g["consensus_label"] == "citizen"]
        if len(off) < 4 or len(cit) < 1:
            picks = g.sample(n=min(5, len(g)), random_state=seed)
        else:
            picks = pd.concat([off.sample(n=4, random_state=seed), cit.sample(n=1, random_state=seed)])
        ex[city] = [(r.transcript, r.consensus_label, r.key) for r in picks.itertuples()]
    return ex

# --------------------------------------------------------------------------- prompts

LABEL_TAIL = 'Respond with ONLY ONE WORD: either "official" or "citizen".'
HEADER = ("You are reading transcripts from a city council meeting. Classify a speaker as either:\n"
          '- "official" (government official or staff member)\n'
          '- "citizen" (member of the public)\n')


def prompt_zeroshot(t):
    return HEADER + f'\nTranscript: "{t}"\n\n' + LABEL_TAIL


def prompt_fewshot(exemplars, t):
    parts = [HEADER, "\nExamples from the same meeting context:"]
    for i, (et, el, _) in enumerate(exemplars, 1):
        parts.append(f'Example {i} - this speaker is "{el}":\n"{et}"')
    parts.append(f'\nNow classify THIS speaker.\nTranscript: "{t}"\n\n' + LABEL_TAIL)
    return "\n".join(parts)


def prompt_window(before, after, t):
    parts = [HEADER, "\nSpeakers appear in chronological order."]
    if before is not None:
        parts.append(f'The speaker immediately BEFORE was classified "{before[1]}" and said:\n"{before[0]}"')
    if after is not None:
        parts.append(f'The speaker immediately AFTER was classified "{after[1]}" and said:\n"{after[0]}"')
    parts.append(f'\nClassify the MIDDLE speaker.\nTranscript: "{t}"\n\n' + LABEL_TAIL)
    return "\n".join(parts)

# ------------------------------------------------------------------------ gemini REST

class Gemini:
    """Gemini REST API via stdlib urllib (the google-genai SDK import hangs here).
    Thread-safe: a lock spaces request *dispatch* by min_gap; requests overlap."""

    def __init__(self, rpm):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            sys.exit("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment.")
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent?key={key}"
        self.min_gap = 60.0 / rpm
        self._last = 0.0
        self._lock = threading.Lock()

    def _space(self):
        with self._lock:
            dt = time.time() - self._last
            if dt < self.min_gap:
                time.sleep(self.min_gap - dt)
            self._last = time.time()

    def label(self, prompt, retries=6):
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}],
                           "generationConfig": {"temperature": 0}}).encode()
        for attempt in range(retries):
            self._space()
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    d = json.load(r)
                t = d["candidates"][0]["content"]["parts"][0]["text"].strip().lower()
                if "citizen" in t:
                    return "citizen"
                if "official" in t:
                    return "official"
                return "unknown"
            except urllib.error.HTTPError as e:
                if attempt < retries - 1 and e.code in (429, 500, 503, 504):
                    time.sleep(min(90, 5 * (2 ** attempt)))
                    continue
                if attempt < retries - 1:
                    time.sleep(3)
                    continue
                return "error"
            except Exception:
                if attempt < retries - 1:
                    time.sleep(min(90, 5 * (2 ** attempt)))
                    continue
                return "error"
        return "error"

# --------------------------------------------------------------------- checkpointing

_CK_LOCK = threading.Lock()


def load_ckpt():
    if CKPT.exists():
        c = pd.read_csv(CKPT)
        return {(r.method, int(r.passn), r.key): r.label for r in c.itertuples()}
    return {}


def append_ckpt(method, passn, key, label):
    with _CK_LOCK:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        header = not CKPT.exists()
        pd.DataFrame([dict(method=method, passn=passn, key=key, label=label)]).to_csv(
            CKPT, mode="a", header=header, index=False)

# --------------------------------------------------------------------------- scoring

def metrics(y_true, y_pred):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score
    mask = pd.Series(list(y_pred)).isin(["official", "citizen"]).values
    yt = np.asarray(y_true)[mask]
    yp = np.asarray(y_pred)[mask]
    if len(yt) == 0:
        return dict(n=0, acc=float("nan"), kappa=float("nan"), cit_f1=float("nan"))
    cit_t = (yt == "citizen").astype(int)
    cit_p = (yp == "citizen").astype(int)
    kap = cohen_kappa_score(yt, yp) if len(set(yt)) > 1 and len(set(yp)) > 1 else float("nan")
    return dict(n=int(mask.sum()), acc=accuracy_score(yt, yp), kappa=kap,
                cit_f1=f1_score(cit_t, cit_p, zero_division=0))


def ensemble_vote(row):
    votes = [row.get("text_5shot"), row.get("text_pass3"), row.get("text_w2b")]
    votes = [v for v in votes if v in ("official", "citizen")]
    if not votes:
        return "unknown"
    return Counter(votes).most_common(1)[0][0]

# ------------------------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rpm", type=float, default=120)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    df = load_subset()
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    print(f"Subset: {len(df)} transcribed speakers, {df['meeting'].nunique()} meetings "
          f"({(df.consensus_label=='official').sum()} official / {(df.consensus_label=='citizen').sum()} public)",
          flush=True)

    done = load_ckpt()
    gem = None if args.score_only else Gemini(args.rpm)
    n_new = [0]
    t_start = time.time()

    def classify(method, passn, key, prompt):
        if (method, passn, key) in done:
            return done[(method, passn, key)]
        if args.score_only:
            return "unknown"
        lab = gem.label(prompt)
        append_ckpt(method, passn, key, lab)
        done[(method, passn, key)] = lab
        c = n_new[0] = n_new[0] + 1
        if c % 50 == 0:
            rate = c / max(1e-6, time.time() - t_start)
            print(f"    ... {c} new calls ({rate:.1f}/s)", flush=True)
        return lab

    def run_stage(method, passn, tasks):
        """tasks: list of (key, prompt). Returns {key: label}. Parallel."""
        out = {}
        if args.score_only:
            for key, _ in tasks:
                out[key] = done.get((method, passn, key), "unknown")
            return out
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(classify, method, passn, key, prompt): key for key, prompt in tasks}
            for f in as_completed(futs):
                out[futs[f]] = f.result()
        return out

    results = {k: {} for k in df["key"]}
    meetings = [(mtg, list(g.itertuples())) for mtg, g in df.groupby("meeting")]

    # ---- text bootstrapping: pass 0..PASSES ----
    labels_prev = {}
    for passn in range(PASSES + 1):
        print(f"[bootstrap] pass {passn} ...", flush=True)
        tasks = []
        for _, rows in meetings:
            for i, r in enumerate(rows):
                if passn == 0:
                    p = prompt_zeroshot(r.transcript)
                else:
                    others = [o for o in rows if o.key != r.key]
                    others.sort(key=lambda o: abs(o.first_time - r.first_time))
                    exs = [(o.transcript, labels_prev.get(o.key, "official"), o.key) for o in others[:K]]
                    p = prompt_fewshot(exs, r.transcript)
                tasks.append((r.key, p))
        res = run_stage("bootstrap", passn, tasks)
        labels_prev = {k: (v if v in ("official", "citizen") else labels_prev.get(k, "official"))
                       for k, v in res.items()}
        if passn == PASSES:
            for k, v in res.items():
                results[k]["text_pass3"] = v

    # ---- text 5-shot (fixed exemplars) ----
    print("[5-shot] ...", flush=True)
    ex_by_city = fixed_exemplars(df)
    tasks = []
    for r in df.itertuples():
        exs = [e for e in ex_by_city.get(r.city, []) if e[2] != r.key][:5]
        tasks.append((r.key, prompt_fewshot(exs, r.transcript)))
    for k, v in run_stage("fiveshot", 0, tasks).items():
        results[k]["text_5shot"] = v

    # ---- text window2b (neighbors labeled by pass3) ----
    print("[window2b] ...", flush=True)
    pass3 = {k: results[k].get("text_pass3") for k in results}
    tasks = []
    for _, rows in meetings:
        for i, r in enumerate(rows):
            before = (rows[i - 1].transcript, pass3.get(rows[i - 1].key, "official")) if i > 0 else None
            after = (rows[i + 1].transcript, pass3.get(rows[i + 1].key, "official")) if i < len(rows) - 1 else None
            tasks.append((r.key, prompt_window(before, after, r.transcript)))
    for k, v in run_stage("window2b", 0, tasks).items():
        results[k]["text_w2b"] = v

    # ---- assemble + score ----
    df["text_pass3"] = df["key"].map(lambda k: results.get(k, {}).get("text_pass3", "unknown"))
    df["text_5shot"] = df["key"].map(lambda k: results.get(k, {}).get("text_5shot", "unknown"))
    df["text_w2b"] = df["key"].map(lambda k: results.get(k, {}).get("text_w2b", "unknown"))
    df["text_ensemble"] = df.apply(ensemble_vote, axis=1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "w4_text_ensemble_predictions.csv", index=False)

    print("\n" + "=" * 78)
    print("W4: TEXT WITH TEMPORAL MACHINERY vs. AUDIO ENSEMBLE (matched N)")
    print("=" * 78)
    gt = df["consensus_label"].values
    rows_out = []
    for name, col in [("text single-pass (paper)", "text_gemini"),
                      ("text 5-shot", "text_5shot"),
                      ("text Pass 3 (bootstrap)", "text_pass3"),
                      ("text window2b", "text_w2b"),
                      ("text ENSEMBLE (new)", "text_ensemble")]:
        if col not in df:
            continue
        mm = metrics(gt, df[col].values)
        rows_out.append(dict(arm=name, **mm))
        print(f"  {name:<28} N={mm['n']:>3}  acc={mm['acc']*100:5.1f}%  kappa={mm['kappa']:.3f}  citF1={mm['cit_f1']:.3f}")
    print(f"  {'audio ENSEMBLE (paper)':<28} N=593  acc={AUDIO_ENSEMBLE_ACC*100:5.1f}%")

    print("\n--- by SNR quartile (text ENSEMBLE vs audio ensemble) ---")
    dq = df.dropna(subset=["snr_db"]).copy()
    if len(dq) >= 8:
        dq["q"] = pd.qcut(dq["snr_db"], 4, labels=["Q1 noisiest", "Q2", "Q3", "Q4 cleanest"])
        for q, gg in dq.groupby("q", observed=True):
            m = metrics(gg["consensus_label"].values, gg["text_ensemble"].values)
            print(f"  {q:<12} N={m['n']:>3}  text-ens acc={m['acc']*100:5.1f}%  (mean SNR {gg['snr_db'].mean():.1f} dB)")

    pd.DataFrame(rows_out).to_csv(OUT_DIR / "w4_comparison.csv", index=False)
    print(f"\nWrote {OUT_DIR/'w4_comparison.csv'} and w4_text_ensemble_predictions.csv "
          f"({n_new[0]} new API calls, {time.time()-t_start:.0f}s)")


if __name__ == "__main__":
    main()

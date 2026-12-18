#!/usr/bin/env python3
"""
Reviewer 2 (a): the comparison tables report point accuracies with no error range,
so the reader cannot judge whether e.g. 0.818 -> 0.877 is meaningful. This adds
meeting-CLUSTERED bootstrap 95% CIs (speakers within a meeting are correlated, so a
naive speaker-level bootstrap would be anticonservative). Also closes the paper's own
open Action-4 (meeting-clustered uncertainty).

Two comparisons:
  (1) Classification methods on the full GT (5-shot / Pass 3 / window2b / ensemble).
  (2) Input modality on the matched 593 subset (audio ensemble / Whisper+Gemini / Whisper+TF-IDF).

No API. Reuses production predictions + human GT already on disk.

Usage:
  python3 experiments/ci_bootstrap.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
from w5_temporal_ablation import load_ground_truth  # paper's 8-round human GT (N~1,762)

RESULTS = PROJECT_ROOT / "output" / "production_results"
RESULTS_5SHOT = PROJECT_ROOT / "output" / "production_results_5shot"
RESULTS_W2B = PROJECT_ROOT / "output" / "production_results_window2b"
TEXTPRED = PROJECT_ROOT / "output" / "asr_text_baseline" / "text_predictions.csv"
RNG = np.random.default_rng(42)
B = 3000


def _load(path, col):
    df = pd.read_csv(path)
    if "pass" in df.columns:
        df = df[df["pass"] == 3]
    df = df[df["label"].isin(["official", "citizen"])]
    return df[["city", "meeting", "speaker_id", "label"]].rename(columns={"label": col})


def majority(row):
    v = [row.get("p5"), row.get("p3"), row.get("pw")]
    v = [x for x in v if x in ("official", "citizen")]
    return Counter(v).most_common(1)[0][0] if v else np.nan


def clustered_ci(df, pred_col, gt_col="gt_label"):
    """Meeting-clustered bootstrap 95% CI of accuracy; returns (acc, lo, hi, n)."""
    d = df[df[pred_col].isin(["official", "citizen"])].copy()
    acc = (d[pred_col] == d[gt_col]).mean()
    # group correctness by meeting
    groups = [g[[pred_col, gt_col]].values for _, g in d.groupby("meeting")]
    n_m = len(groups)
    accs = []
    for _ in range(B):
        idx = RNG.integers(0, n_m, n_m)
        rows = np.concatenate([groups[i] for i in idx])
        accs.append((rows[:, 0] == rows[:, 1]).mean())
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return acc, lo, hi, len(d)


def main():
    gt = load_ground_truth()
    p5 = _load(RESULTS_5SHOT / "ALL_CITIES_5shot_results.csv", "p5")
    p3 = _load(RESULTS / "ALL_CITIES_pass3_results.csv", "p3")
    pw = _load(RESULTS_W2B / "ALL_CITIES_window2b_results.csv", "pw")
    m = gt.merge(p5, on=["city", "meeting", "speaker_id"], how="left") \
          .merge(p3, on=["city", "meeting", "speaker_id"], how="left") \
          .merge(pw, on=["city", "meeting", "speaker_id"], how="left")
    m["maj"] = m.apply(majority, axis=1)

    print("=" * 74)
    print("(1) CLASSIFICATION METHODS on human GT  —  meeting-clustered 95% CI")
    print("=" * 74)
    for name, col in [("5-shot (base)", "p5"), ("Pass 3 (bootstrap)", "p3"),
                      ("window2b", "pw"), ("Majority ensemble", "maj")]:
        acc, lo, hi, n = clustered_ci(m, col)
        print(f"  {name:<22} N={n:>4}  acc={acc*100:5.1f}%  95% CI [{lo*100:4.1f}, {hi*100:4.1f}]")

    # (2) modality on the matched 593 subset
    print("\n" + "=" * 74)
    print("(2) INPUT MODALITY on matched 593 subset  —  meeting-clustered 95% CI")
    print("=" * 74)
    tx = pd.read_csv(TEXTPRED)
    tx = tx[tx["consensus_label"].isin(["official", "citizen"])]
    tx = tx[tx["n_words"] > 0].copy()
    tx = tx.merge(m[["city", "meeting", "speaker_id", "maj"]], on=["city", "meeting", "speaker_id"], how="left")
    tx = tx.rename(columns={"consensus_label": "gt_label", "maj": "audio_majority"})
    for name, col in [("audio ensemble", "audio_majority"),
                      ("Whisper + Gemini (text)", "text_gemini"),
                      ("Whisper + TF-IDF (text)", "text_tfidf")]:
        if col not in tx:
            continue
        acc, lo, hi, n = clustered_ci(tx, col)
        print(f"  {name:<24} N={n:>4}  acc={acc*100:5.1f}%  95% CI [{lo*100:4.1f}, {hi*100:4.1f}]")


if __name__ == "__main__":
    main()

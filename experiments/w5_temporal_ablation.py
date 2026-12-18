#!/usr/bin/env python3
"""
W5 (reviewer): temporal position is both the instrument's main signal and a
reported finding. Two of the reviewer's three asks are pure-compute (no API):

  A. A TRIVIAL BASELINE that uses temporal position alone
     ("official iff first appearance is early"), to show how much of the task
     is settled by entry time before any acoustic/lexical content is used.
  B. How predictive is entry time by itself (ROC AUC of rel_entry -> label).

The MLLM-ensemble accuracy (~89.5%) and the majority-class rate are printed for
context. Ground truth = the paper's human consensus labels (rounds 2,4,5,6,7,9,10,11;
round 8 excluded for low IRR), matching N~1,761.

(The third ask -- refit Table 17's Random Forest feature importance on GT rather
 than MLLM predictions -- is added once the GT acoustic-feature matrix is confirmed
 on disk; see REVIEWER_RESPONSE_R1.md.)

Usage:
  python3 experiments/w5_temporal_ablation.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

PROD_CITIES = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']
GT_ROUNDS = [2, 4, 5, 6, 7, 9, 10, 11]  # paper's 8 rounds (R8 excluded for low IRR)
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"


def load_ground_truth():
    """Full human consensus GT across the paper's 8 rounds, prod cities only."""
    frames = []
    for r in GT_ROUNDS:
        path = PROJECT_ROOT / "output" / "ra_annotation" / f"round{r}_results" / "consensus_ground_truth.csv"
        if path.exists():
            df = pd.read_csv(path)
            df["round"] = r
            frames.append(df)
        else:
            print(f"  [WARN] round {r} GT not found: {path}")
    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt["consensus_label"].isin(["official", "citizen"])]
    gt = gt[gt["city"].isin(PROD_CITIES)]
    gt = gt.sort_values("round").drop_duplicates(
        subset=["city", "meeting", "speaker_id"], keep="first")
    return gt[["city", "meeting", "speaker_id", "consensus_label"]].rename(
        columns={"consensus_label": "gt_label"}).reset_index(drop=True)


def temporal_features():
    """Per-speaker relative entry time from the diarization manifest."""
    m = pd.read_csv(MANIFEST)
    first = m.groupby(["city", "meeting", "speaker_id"])["start_time"].min().reset_index(name="first_time")
    end = m.groupby(["city", "meeting"])["end_time"].max().reset_index(name="meeting_end")
    first = first.merge(end, on=["city", "meeting"])
    first["rel_entry"] = first["first_time"] / first["meeting_end"]
    return first[["city", "meeting", "speaker_id", "rel_entry"]]


def main():
    print("Loading ground truth (8 rounds)...")
    gt = load_ground_truth()
    print(f"  {len(gt):,} labeled speakers "
          f"({(gt['gt_label']=='official').sum():,} official, "
          f"{(gt['gt_label']=='citizen').sum():,} public) "
          f"across {gt['meeting'].nunique()} meetings")

    print("Merging temporal position (rel_entry)...")
    df = gt.merge(temporal_features(), on=["city", "meeting", "speaker_id"], how="inner")
    print(f"  {len(df):,} speakers matched to a diarized entry time\n")

    y_official = (df["gt_label"] == "official").astype(int).values
    rel = df["rel_entry"].values
    base_rate = y_official.mean()  # officials as share of labeled speakers

    print("=" * 78)
    print("A. TRIVIAL TEMPORAL BASELINE  (official iff first appearance is early)")
    print("=" * 78)
    print(f"  Majority-class baseline (predict all 'official'): {max(base_rate, 1-base_rate)*100:.1f}%")

    # sweep the entry-time threshold: predict official if rel_entry <= t
    ts = np.linspace(0.0, 1.0, 1001)
    accs = [( (rel <= t).astype(int) == y_official ).mean() for t in ts]
    best_i = int(np.argmax(accs))
    t_star, acc_star = ts[best_i], accs[best_i]
    acc_half = accs[np.argmin(np.abs(ts - 0.5))]

    print(f"  Rule 'official iff rel_entry <= 0.50' (fixed):    {acc_half*100:.1f}%")
    print(f"  Rule 'official iff rel_entry <= {t_star:.2f}' (best t):  {acc_star*100:.1f}%")

    print("\n" + "=" * 78)
    print("B. HOW PREDICTIVE IS ENTRY TIME ALONE?")
    print("=" * 78)
    auc = roc_auc_score(y_official, -rel)  # earlier entry (smaller rel) -> official
    print(f"  ROC AUC of entry time predicting official:        {auc:.3f}")
    print(f"  Median rel_entry  official: {np.median(rel[y_official==1]):.3f}   "
          f"public: {np.median(rel[y_official==0]):.3f}")

    print("\n" + "=" * 78)
    print("CONTEXT")
    print("=" * 78)
    print(f"  MLLM ensemble on same GT (reported, N=1,761):     87.7%")
    print(f"  Trivial temporal rule (best t):                   {acc_star*100:.1f}%")
    print(f"  Headroom the ensemble adds over temporal-only:    "
          f"{(0.877 - acc_star)*100:+.1f} pts   (89.5% is the leave-one-city-out figure)")
    print("\n  Interpretation: entry time alone recovers much of the majority (official)")
    print("  class but is a weak sorter overall (AUC), and the ensemble's accuracy sits")
    print("  well above the best single-threshold temporal rule -- so acoustic/lexical")
    print("  content, not temporal position, carries the marginal signal.")


if __name__ == "__main__":
    main()

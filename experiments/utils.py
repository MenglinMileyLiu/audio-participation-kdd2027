#!/usr/bin/env python3
"""
Shared utilities for KDD experiment scripts.

Provides:
- load_full_ground_truth()  — rounds 2, 4, 5, 6, 7 consensus labels
- compute_metrics()         — accuracy, kappa, citizen P/R/F1
- load_all_predictions()    — pass3, 5shot, window2b, majority vote
- PROD_CITIES, PROJECT_ROOT constants
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             precision_recall_fscore_support)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Paths
RESULTS_DIR   = PROJECT_ROOT / "output" / "production_results"
RESULTS_5SHOT = PROJECT_ROOT / "output" / "production_results_5shot"
RESULTS_W2B   = PROJECT_ROOT / "output" / "production_results_window2b"
MANIFEST      = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
DIAR_DIR      = PROJECT_ROOT / "output" / "diarization"
OUTPUT_DIR    = PROJECT_ROOT / "output" / "experiment_results"

PROD_CITIES = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']

GT_ROUNDS = [2, 4, 5, 6, 7]

CITY_MAP = {
    "Asbury": "Asbury_Park",
    "Brockton": "Brockton",
    "Inglewood": "Inglewood",
    "Jersey": "Jersey_City",
    "NB": "New_Brunswick",
}


def load_full_ground_truth():
    """Load and deduplicate consensus GT from rounds 2, 4, 5, 6, 7.

    Returns DataFrame with columns: city, meeting, speaker_id, gt_label.
    Only includes 'official' and 'citizen' labels for production cities.
    """
    frames = []
    for r in GT_ROUNDS:
        path = (PROJECT_ROOT / "output" / "ra_annotation" /
                f"round{r}_results" / "consensus_ground_truth.csv")
        if path.exists():
            df = pd.read_csv(path)
            df['round'] = r
            frames.append(df)
        else:
            print(f"  [WARN] Round {r} GT not found: {path}")

    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt['consensus_label'].isin(['official', 'citizen'])]
    gt = gt[gt['city'].isin(PROD_CITIES)]
    # Deduplicate: keep first occurrence (earlier round takes priority)
    gt = gt.sort_values('round').drop_duplicates(
        subset=['city', 'meeting', 'speaker_id'], keep='first')
    gt = gt[['city', 'meeting', 'speaker_id', 'consensus_label']].rename(
        columns={'consensus_label': 'gt_label'})
    return gt.reset_index(drop=True)


def compute_metrics(y_true, y_pred, label='citizen'):
    """Compute accuracy, Cohen's kappa, citizen precision/recall/F1."""
    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[label], average=None, zero_division=0)
    return acc, kappa, p[0], r[0], f1[0]


def _majority_vote(row):
    """Apply majority vote across 3 methods."""
    votes = [row.get('label_pass3'), row.get('label_5shot'), row.get('label_w2b')]
    votes = [v for v in votes if pd.notna(v) and v in ('official', 'citizen')]
    if len(votes) == 0:
        return np.nan
    counts = Counter(votes)
    return counts.most_common(1)[0][0]


def load_all_predictions():
    """Load pass3, 5shot, window2b predictions and compute majority vote.

    Returns DataFrame with columns:
      city, meeting, speaker_id, label_pass3, label_5shot, label_w2b, label_majority
    Plus pass3 metadata: first_appearance, total_sec, n_clips_sent, n_exemplars
    """
    # Pass3 (all passes for ablation; final labels from pass==3)
    pass3_all = pd.read_csv(RESULTS_DIR / "ALL_CITIES_pass3_results.csv")
    pass3 = pass3_all[pass3_all['pass'] == 3].copy()
    pass3 = pass3[pass3['label'].isin(['official', 'citizen'])]
    pass3_cols = pass3[['city', 'meeting', 'speaker_id', 'label',
                        'first_appearance', 'total_sec', 'n_clips_sent',
                        'n_exemplars']].rename(columns={'label': 'label_pass3'})

    # 5-shot
    fiveshot = pd.read_csv(RESULTS_5SHOT / "ALL_CITIES_5shot_results.csv")
    fiveshot = fiveshot[fiveshot['label'].isin(['official', 'citizen'])]
    fiveshot = fiveshot[['city', 'meeting', 'speaker_id', 'label']].rename(
        columns={'label': 'label_5shot'})

    # Window2b
    w2b = pd.read_csv(RESULTS_W2B / "ALL_CITIES_window2b_results.csv")
    w2b = w2b[w2b['label'].isin(['official', 'citizen'])]
    w2b = w2b[['city', 'meeting', 'speaker_id', 'label']].rename(
        columns={'label': 'label_w2b'})

    # Merge
    merged = pass3_cols.merge(fiveshot, on=['city', 'meeting', 'speaker_id'], how='outer')
    merged = merged.merge(w2b, on=['city', 'meeting', 'speaker_id'], how='outer')

    # Majority vote
    merged['label_majority'] = merged.apply(_majority_vote, axis=1)

    return merged


def load_pass3_all_passes():
    """Load pass3 results for ALL passes (0-3), for ablation analysis."""
    df = pd.read_csv(RESULTS_DIR / "ALL_CITIES_pass3_results.csv")
    df = df[df['label'].isin(['official', 'citizen'])]
    return df

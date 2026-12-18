#!/usr/bin/env python3
"""
W5, part 3 (reviewer): Table 17's Random Forest feature importance is fit on the
PRODUCTION corpus using MLLM predictions as labels, so it describes "what the model
relied on," not "what predicts human labels." This refits the SAME 79-feature RF
(identical feature construction to scripts/prosodic_classifier.py) on the human
ground-truth labels, and additionally splits accuracy into temporal-only vs.
acoustic-only vs. full feature sets to quantify how much of the signal is temporal.

No API calls: features are built on the fly from the diarization feature CSVs.

Usage:
  python3 experiments/w5_rf_refit_gt.py
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

from prosodic_classifier import load_features  # identical 79-feature builder as Table 17
from w5_temporal_ablation import load_ground_truth  # paper's 8-round human GT

TEMPORAL = ["n_segments", "total_duration", "first_appearance", "last_appearance", "rel_entry"]

# Production Table 17 (fit on MLLM labels) for side-by-side comparison
PROD_TABLE17 = [
    ("First appearance (temporal)", 0.073),
    ("Relative entry position (temporal)", 0.047),
    ("Number of segments (temporal)", 0.033),
    ("Total speaking duration (temporal)", 0.033),
    ("MFCC_5 mean", 0.023),
]


def rf():
    return RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def cv_accuracy(X, y, groups):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    preds = np.zeros(len(y)); true = np.zeros(len(y)); fold_acc = []
    for tr, te in splitter.split(X, y, groups):
        sc = StandardScaler()
        Xtr = sc.fit_transform(X.iloc[tr]); Xte = sc.transform(X.iloc[te])
        m = rf(); m.fit(Xtr, y.iloc[tr])
        p = m.predict(Xte)
        preds[te] = p; true[te] = y.iloc[te]; fold_acc.append(accuracy_score(y.iloc[te], p))
    return accuracy_score(true, preds), cohen_kappa_score(true, preds), f1_score(true, preds), np.std(fold_acc)


def main():
    print("Loading human ground truth (8 rounds)...")
    gt = load_ground_truth()
    print(f"  {len(gt):,} labeled speakers")

    print("Building 79-feature matrix for GT speakers (from diarization CSVs)...")
    feats = load_features(gt.rename(columns={"gt_label": "label"}))
    merged = feats.merge(gt, on=["city", "meeting", "speaker_id"], how="inner")
    print(f"  {len(merged):,} GT speakers matched to features\n")

    meta = ["city", "meeting", "speaker_id", "gt_label"]
    feat_cols = [c for c in merged.columns if c not in meta]
    temporal_cols = [c for c in feat_cols if c in TEMPORAL]
    acoustic_cols = [c for c in feat_cols if c not in TEMPORAL]

    def matrix(cols):
        Xm = merged[cols].replace([np.inf, -np.inf], np.nan)
        return Xm.fillna(Xm.median())

    y = (merged["gt_label"] == "citizen").astype(int)
    groups = merged["meeting"]

    print("=" * 74)
    print("RF ACCURACY ON HUMAN GT — feature-set ablation (5-fold grouped CV)")
    print("=" * 74)
    print(f"  {'Feature set':<28}{'#feat':>6}{'Acc':>9}{'κ':>8}{'CitF1':>8}")
    for name, cols in [("Full (79)", feat_cols),
                       ("Acoustic only (74)", acoustic_cols),
                       ("Temporal only (5)", temporal_cols)]:
        acc, kappa, f1, sd = cv_accuracy(matrix(cols), y, groups)
        print(f"  {name:<28}{len(cols):>6}{acc*100:>8.1f}%{kappa:>8.3f}{f1:>8.3f}")

    print("\n" + "=" * 74)
    print("TABLE 17 REFIT ON HUMAN GT vs. AS PUBLISHED (MLLM labels)")
    print("=" * 74)
    sc = StandardScaler()
    X_full = matrix(feat_cols)
    model = rf(); model.fit(sc.fit_transform(X_full), y)
    imp = pd.Series(model.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print(f"  {'GT-refit top 10':<34}{'imp':>7}   | published (MLLM) top 5")
    pub = PROD_TABLE17 + [("", None)] * 5
    for i, (feat, val) in enumerate(imp.head(10).items()):
        tag = " (temporal)" if feat in TEMPORAL else ""
        right = f"{pub[i][0]} = {pub[i][1]}" if i < len(PROD_TABLE17) else ""
        print(f"  {i+1:>2}. {feat+tag:<30}{val:>7.3f}   | {right}")


if __name__ == "__main__":
    main()

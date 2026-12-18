#!/usr/bin/env python3
"""
Prosodic Feature Classifier: Official vs Citizen.

Trains traditional ML classifiers on acoustic features (pitch, energy, MFCCs,
spectral features, duration, temporal position) extracted from diarization output.
Uses production classification labels as ground truth.

Evaluation: Grouped 5-fold CV with no meeting leakage across folds.

Purpose: Baseline comparison showing that acoustic features alone are informative
but substantially underperform the MLLM ensemble (93.2% → ~78% accuracy).

Usage:
  python scripts/prosodic_classifier.py
"""

import os
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_score, recall_score)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "output" / "production_results"
DIAR_DIR = PROJECT_ROOT / "output" / "diarization"

CITIES = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']
CITY_MAP = {"Asbury": "Asbury_Park", "Brockton": "Brockton", "Inglewood": "Inglewood",
            "Jersey": "Jersey_City", "NB": "New_Brunswick"}
FEAT_COLS = ['pitch_mean', 'pitch_std', 'pitch_range', 'energy_mean', 'energy_std',
             'zcr_mean', 'zcr_std', 'spectral_centroid_mean', 'spectral_centroid_std',
             'spectral_rolloff_mean',
             'mfcc_0_mean', 'mfcc_0_std', 'mfcc_1_mean', 'mfcc_1_std',
             'mfcc_2_mean', 'mfcc_2_std', 'mfcc_3_mean', 'mfcc_3_std',
             'mfcc_4_mean', 'mfcc_4_std', 'mfcc_5_mean', 'mfcc_5_std',
             'mfcc_6_mean', 'mfcc_6_std', 'mfcc_7_mean', 'mfcc_7_std',
             'mfcc_8_mean', 'mfcc_8_std', 'mfcc_9_mean', 'mfcc_9_std',
             'mfcc_10_mean', 'mfcc_10_std', 'mfcc_11_mean', 'mfcc_11_std',
             'mfcc_12_mean', 'mfcc_12_std', 'duration_seconds']


def load_labels():
    all_labels = []
    for city in CITIES:
        path = RESULTS_DIR / f"{city}_pass3_results.csv"
        if path.exists():
            df = pd.read_csv(path)
            all_labels.append(df[df['pass'] == 3][['city', 'meeting', 'speaker_id', 'label']])
    labels = pd.concat(all_labels, ignore_index=True)
    return labels[labels['label'].isin(['official', 'citizen'])].copy()


def load_features(labels):
    needed = set(zip(labels['city'], labels['meeting']))
    all_speaker_feats = []
    for root, dirs, files in os.walk(DIAR_DIR):
        for f in files:
            if not f.endswith('_pyannote_features.csv'):
                continue
            meeting_name = f.replace('_pyannote_features.csv', '')
            rel = os.path.relpath(root, DIAR_DIR)
            city = None
            for prefix, city_name in CITY_MAP.items():
                if rel.startswith(prefix):
                    city = city_name
                    break
            if city is None or (city, meeting_name) not in needed:
                continue
            try:
                seg_df = pd.read_csv(os.path.join(root, f))
                speaker_agg = seg_df.groupby('speaker_id')[FEAT_COLS].agg(['mean', 'std']).reset_index()
                speaker_agg.columns = ['speaker_id'] + [f'{c[0]}_{c[1]}' for c in speaker_agg.columns[1:]]
                seg_counts = seg_df.groupby('speaker_id').agg(
                    n_segments=('segment_id', 'count'),
                    total_duration=('duration_seconds', 'sum'),
                    first_appearance=('start_time', 'min'),
                    last_appearance=('end_time', 'max'),
                ).reset_index()
                meeting_end = seg_df['end_time'].max()
                seg_counts['rel_entry'] = seg_counts['first_appearance'] / meeting_end if meeting_end > 0 else 0
                speaker_agg = speaker_agg.merge(seg_counts, on='speaker_id')
                speaker_agg['city'] = city
                speaker_agg['meeting'] = meeting_name
                all_speaker_feats.append(speaker_agg)
            except Exception:
                pass
    return pd.concat(all_speaker_feats, ignore_index=True)


def main():
    print("Loading labels...")
    labels = load_labels()
    print(f"  {len(labels):,} speakers")

    print("Loading and aggregating features...")
    feats = load_features(labels)
    merged = feats.merge(labels, on=['city', 'meeting', 'speaker_id'], how='inner')
    print(f"  {len(merged):,} speakers with features + labels")

    meta_cols = ['city', 'meeting', 'speaker_id', 'label']
    feat_cols = [c for c in merged.columns if c not in meta_cols]

    X = merged[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(merged[feat_cols].median())
    y = (merged['label'] == 'citizen').astype(int)
    groups = merged['meeting']

    print(f"\n{'='*70}")
    print("PROSODIC FEATURE CLASSIFIER — OFFICIAL vs CITIZEN")
    print(f"{'='*70}")
    print(f"\nDataset: {len(merged):,} speakers, {len(feat_cols)} features")
    print(f"  Official: {(y==0).sum():,}, Citizen: {(y==1).sum():,}")

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=5, random_state=42),
    }

    print(f"\n--- 5-Fold Grouped CV (no meeting leakage) ---\n")
    for name, model in models.items():
        all_preds = np.zeros(len(y))
        all_true = np.zeros(len(y))
        fold_accs = []
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups)):
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X.iloc[train_idx])
            X_test_s = scaler.transform(X.iloc[test_idx])
            m = type(model)(**model.get_params())
            m.fit(X_train_s, y.iloc[train_idx])
            preds = m.predict(X_test_s)
            all_preds[test_idx] = preds
            all_true[test_idx] = y.iloc[test_idx]
            fold_accs.append(accuracy_score(y.iloc[test_idx], preds))

        acc = accuracy_score(all_true, all_preds)
        kappa = cohen_kappa_score(all_true, all_preds)
        cit_f1 = f1_score(all_true, all_preds)
        cit_p = precision_score(all_true, all_preds)
        cit_r = recall_score(all_true, all_preds)
        print(f"  {name}:")
        print(f"    Acc: {acc:.3f} (±{np.std(fold_accs):.3f}), κ: {kappa:.3f}, Cit F1: {cit_f1:.3f} (P={cit_p:.3f}, R={cit_r:.3f})")

    # Feature importance
    print(f"\n--- Top Features (Random Forest) ---")
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    rf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_s, y)
    importances = pd.Series(rf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    for feat, imp in importances.head(10).items():
        print(f"    {feat:<40} {imp:.4f}")


if __name__ == "__main__":
    main()

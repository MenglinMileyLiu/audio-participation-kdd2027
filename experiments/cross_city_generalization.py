#!/usr/bin/env python3
"""
Cross-City Generalization: Leave-One-City-Out (LOCO) Evaluation.

Sections:
  4a. Prosodic feature classifier LOCO
  4b. Speaker embedding classifier LOCO (ECAPA-TDNN)
  4c. MLLM per-city breakdown (from existing predictions)

Usage:
  python experiments/cross_city_generalization.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.utils import (
    PROJECT_ROOT, PROD_CITIES, DIAR_DIR, OUTPUT_DIR, CITY_MAP,
    load_full_ground_truth, load_all_predictions, compute_metrics,
)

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


def load_prosodic_features(gt):
    """Load and aggregate segment-level prosodic features to speaker level."""
    needed = set(zip(gt['city'], gt['meeting']))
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
                speaker_agg = seg_df.groupby('speaker_id')[FEAT_COLS].agg(
                    ['mean', 'std']).reset_index()
                speaker_agg.columns = ['speaker_id'] + [
                    f'{c[0]}_{c[1]}' for c in speaker_agg.columns[1:]]
                seg_counts = seg_df.groupby('speaker_id').agg(
                    n_segments=('segment_id', 'count'),
                    total_duration=('duration_seconds', 'sum'),
                    first_appearance=('start_time', 'min'),
                    last_appearance=('end_time', 'max'),
                ).reset_index()
                meeting_end = seg_df['end_time'].max()
                seg_counts['rel_entry'] = (
                    seg_counts['first_appearance'] / meeting_end
                    if meeting_end > 0 else 0)
                speaker_agg = speaker_agg.merge(seg_counts, on='speaker_id')
                speaker_agg['city'] = city
                speaker_agg['meeting'] = meeting_name
                all_speaker_feats.append(speaker_agg)
            except Exception:
                pass

    if not all_speaker_feats:
        return pd.DataFrame()
    return pd.concat(all_speaker_feats, ignore_index=True)


def load_embeddings(emb_path):
    """Load speaker embeddings from .npz file."""
    data = np.load(emb_path, allow_pickle=True)
    df = pd.DataFrame({
        'city': data['cities'],
        'meeting': data['meetings'],
        'speaker_id': data['speaker_ids'],
    })
    embeddings = data['embeddings']
    return df, embeddings


def run_loco_classification(X, y, cities, model_cls, model_kwargs, model_name):
    """Run leave-one-city-out classification.

    Returns list of dicts with per-city results.
    """
    results = []
    unique_cities = sorted(cities.unique())

    for held_out in unique_cities:
        train_mask = cities != held_out
        test_mask = cities == held_out

        if test_mask.sum() == 0 or train_mask.sum() == 0:
            continue

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_mask])
        X_test = scaler.transform(X[test_mask])
        y_train = y[train_mask]
        y_test = y[test_mask]

        model = model_cls(**model_kwargs)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        kappa = cohen_kappa_score(y_test, preds) if len(set(y_test)) > 1 else 0.0
        cit_f1 = f1_score(y_test, preds, zero_division=0)

        results.append({
            'method': model_name,
            'held_out_city': held_out,
            'n_train': int(train_mask.sum()),
            'n_test': int(test_mask.sum()),
            'accuracy': acc,
            'kappa': kappa,
            'cit_f1': cit_f1,
        })

    return results


def section_4a_prosodic_loco(gt):
    """4a. Prosodic classifier LOCO."""
    print(f"\n{'='*70}")
    print("  4a. PROSODIC FEATURE CLASSIFIER — LOCO")
    print(f"{'='*70}\n")

    print("  Loading prosodic features...")
    feats = load_prosodic_features(gt)
    if feats.empty:
        print("  [ERROR] No prosodic features found.")
        return []

    merged = feats.merge(gt, on=['city', 'meeting', 'speaker_id'], how='inner')
    print(f"  {len(merged)} speakers with features + GT labels")

    meta_cols = ['city', 'meeting', 'speaker_id', 'gt_label']
    feat_cols = [c for c in merged.columns if c not in meta_cols]

    X = merged[feat_cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).values
    y = (merged['gt_label'] == 'citizen').astype(int).values
    cities = merged['city']

    models = [
        ('Prosodic (LogReg)', LogisticRegression,
         dict(max_iter=1000, class_weight='balanced', random_state=42)),
        ('Prosodic (GBM)', GradientBoostingClassifier,
         dict(n_estimators=200, max_depth=5, random_state=42)),
    ]

    all_results = []
    for model_name, model_cls, model_kwargs in models:
        results = run_loco_classification(
            X, y, cities, model_cls, model_kwargs, model_name)
        all_results.extend(results)

        print(f"\n  {model_name}:")
        print(f"    {'Held-out City':<16} {'N':>5} {'Acc':>6} {'κ':>6} {'CitF1':>6}")
        print(f"    {'-'*45}")
        accs = []
        for r in results:
            print(f"    {r['held_out_city']:<16} {r['n_test']:>5} "
                  f"{r['accuracy']:>6.3f} {r['kappa']:>6.3f} {r['cit_f1']:>6.3f}")
            accs.append(r['accuracy'])
        print(f"    {'MACRO AVG':<16} {'':>5} {np.mean(accs):>6.3f}")

    return all_results


def section_4b_embedding_loco(gt):
    """4b. Speaker embedding classifier LOCO (ECAPA-TDNN)."""
    print(f"\n{'='*70}")
    print("  4b. SPEAKER EMBEDDING CLASSIFIER — LOCO")
    print(f"{'='*70}\n")

    ecapa_path = OUTPUT_DIR / "ecapa_embeddings.npz"
    if not ecapa_path.exists():
        print(f"  [SKIP] Embeddings not found: {ecapa_path}")
        print(f"  Run: python experiments/extract_embeddings.py")
        return []

    print("  Loading ECAPA-TDNN embeddings...")
    emb_df, embeddings = load_embeddings(ecapa_path)
    merged = emb_df.merge(gt, on=['city', 'meeting', 'speaker_id'], how='inner')
    # Get embedding indices that matched GT
    idx = merged.index.values
    X = embeddings[idx]
    y = (merged['gt_label'] == 'citizen').astype(int).values
    cities = merged['city']
    print(f"  {len(merged)} speakers with embeddings + GT labels")

    models = [
        ('ECAPA-TDNN (LogReg)', LogisticRegression,
         dict(max_iter=1000, class_weight='balanced', random_state=42)),
        ('ECAPA-TDNN (GBM)', GradientBoostingClassifier,
         dict(n_estimators=200, max_depth=5, random_state=42)),
    ]

    all_results = []
    for model_name, model_cls, model_kwargs in models:
        results = run_loco_classification(
            X, y, cities, model_cls, model_kwargs, model_name)
        all_results.extend(results)

        print(f"\n  {model_name}:")
        print(f"    {'Held-out City':<16} {'N':>5} {'Acc':>6} {'κ':>6} {'CitF1':>6}")
        print(f"    {'-'*45}")
        accs = []
        for r in results:
            print(f"    {r['held_out_city']:<16} {r['n_test']:>5} "
                  f"{r['accuracy']:>6.3f} {r['kappa']:>6.3f} {r['cit_f1']:>6.3f}")
            accs.append(r['accuracy'])
        print(f"    {'MACRO AVG':<16} {'':>5} {np.mean(accs):>6.3f}")

    return all_results


def section_4c_mllm_loco(gt):
    """4c. MLLM per-city breakdown (from existing predictions)."""
    print(f"\n{'='*70}")
    print("  4c. MLLM PER-CITY BREAKDOWN")
    print(f"{'='*70}\n")

    preds = load_all_predictions()
    merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')

    methods = [
        ('MLLM Pass3', 'label_pass3'),
        ('MLLM 5-shot', 'label_5shot'),
        ('MLLM Window2b', 'label_w2b'),
        ('MLLM Majority', 'label_majority'),
    ]

    all_results = []
    for method_name, col in methods:
        print(f"\n  {method_name}:")
        print(f"    {'City':<16} {'N':>5} {'Acc':>6} {'κ':>6} {'CitF1':>6}")
        print(f"    {'-'*45}")
        accs = []
        for city in sorted(merged['city'].unique()):
            c = merged[merged['city'] == city].dropna(subset=[col])
            if len(c) == 0:
                continue
            acc, kappa, cit_p, cit_r, cit_f1 = compute_metrics(
                c['gt_label'], c[col])
            all_results.append({
                'method': method_name,
                'held_out_city': city,
                'n_train': 0,  # not applicable for MLLM
                'n_test': len(c),
                'accuracy': acc,
                'kappa': kappa,
                'cit_f1': cit_f1,
            })
            accs.append(acc)
            print(f"    {city:<16} {len(c):>5} {acc:>6.3f} {kappa:>6.3f} {cit_f1:>6.3f}")
        if accs:
            print(f"    {'MACRO AVG':<16} {'':>5} {np.mean(accs):>6.3f}")

    return all_results


def main():
    print("=" * 70)
    print("  KDD CROSS-CITY GENERALIZATION (LOCO)")
    print("=" * 70)

    print("\nLoading ground truth (rounds 2, 4, 5, 6, 7)...")
    gt = load_full_ground_truth()
    print(f"  {len(gt)} speakers")
    print(f"  Per city: {gt.groupby('city').size().to_dict()}")

    results = []
    results.extend(section_4a_prosodic_loco(gt))
    results.extend(section_4b_embedding_loco(gt))
    results.extend(section_4c_mllm_loco(gt))

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "cross_city_results.csv"
    df = pd.DataFrame(results)
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(f"  {len(df)} rows")


if __name__ == "__main__":
    main()

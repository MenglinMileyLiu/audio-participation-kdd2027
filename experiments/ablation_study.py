#!/usr/bin/env python3
"""
Ablation Study for KDD Submission.

All analysis from existing data — no API calls required.

Sections:
  2a. Bootstrapping convergence (pass 0→3 metrics)
  2b. Effect of exemplar count (n_exemplars groups)
  2c. Effect of query clips (n_clips_sent groups)
  2d. Effect of speaking duration (binned total_sec)
  2e. Effect of temporal position (relative entry tertiles)
  2f. Method agreement (pairwise kappa, error overlap)
  2g. McNemar's test (pairwise statistical comparison)

Usage:
  python experiments/ablation_study.py
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.utils import (
    PROJECT_ROOT, PROD_CITIES, MANIFEST, RESULTS_DIR, OUTPUT_DIR, DIAR_DIR,
    CITY_MAP, load_full_ground_truth, load_all_predictions,
    load_pass3_all_passes, compute_metrics,
)
from sklearn.metrics import cohen_kappa_score


def section_header(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")


def ablation_2a_bootstrap_convergence(gt, pass3_all):
    """2a. Bootstrapping convergence: metrics at each pass (0-3)."""
    section_header("2a. BOOTSTRAPPING CONVERGENCE (Pass 0 → 3)")

    rows = []
    for p in sorted(pass3_all['pass'].unique()):
        preds = pass3_all[pass3_all['pass'] == p][
            ['city', 'meeting', 'speaker_id', 'label']
        ].rename(columns={'label': 'pred'})
        merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')
        if len(merged) == 0:
            continue
        acc, kappa, cit_p, cit_r, cit_f1 = compute_metrics(
            merged['gt_label'], merged['pred'])
        rows.append({
            'pass': int(p), 'n': len(merged),
            'accuracy': acc, 'kappa': kappa,
            'cit_precision': cit_p, 'cit_recall': cit_r, 'cit_f1': cit_f1,
        })
        print(f"  Pass {int(p)}:  N={len(merged):>4}  "
              f"Acc={acc:.3f}  κ={kappa:.3f}  CitF1={cit_f1:.3f}")

    return pd.DataFrame(rows)


def ablation_2b_exemplar_count(gt, pass3_all):
    """2b. Effect of exemplar count on pass 3 accuracy."""
    section_header("2b. EFFECT OF EXEMPLAR COUNT (Pass 3)")

    pass3 = pass3_all[pass3_all['pass'] == 3].copy()
    merged = gt.merge(
        pass3[['city', 'meeting', 'speaker_id', 'label', 'n_exemplars']],
        on=['city', 'meeting', 'speaker_id'], how='inner')
    merged['correct'] = (merged['gt_label'] == merged['label']).astype(int)

    rows = []
    for n_ex in sorted(merged['n_exemplars'].unique()):
        grp = merged[merged['n_exemplars'] == n_ex]
        acc = grp['correct'].mean()
        rows.append({'n_exemplars': int(n_ex), 'n': len(grp), 'accuracy': acc})
        print(f"  n_exemplars={int(n_ex)}:  N={len(grp):>4}  Acc={acc:.3f}")

    return pd.DataFrame(rows)


def ablation_2c_query_clips(gt, pass3_all):
    """2c. Effect of number of query clips sent."""
    section_header("2c. EFFECT OF QUERY CLIPS (Pass 3)")

    pass3 = pass3_all[pass3_all['pass'] == 3].copy()
    merged = gt.merge(
        pass3[['city', 'meeting', 'speaker_id', 'label', 'n_clips_sent']],
        on=['city', 'meeting', 'speaker_id'], how='inner')
    merged['correct'] = (merged['gt_label'] == merged['label']).astype(int)

    rows = []
    for n_cl in sorted(merged['n_clips_sent'].unique()):
        grp = merged[merged['n_clips_sent'] == n_cl]
        acc = grp['correct'].mean()
        rows.append({'n_clips_sent': int(n_cl), 'n': len(grp), 'accuracy': acc})
        print(f"  n_clips_sent={int(n_cl)}:  N={len(grp):>4}  Acc={acc:.3f}")

    return pd.DataFrame(rows)


def _load_speaker_summaries():
    """Load total speaking time from diarization speaker summaries."""
    summaries = []
    for root, dirs, files in os.walk(DIAR_DIR):
        for f in files:
            if not f.endswith('_speaker_summary.csv'):
                continue
            try:
                s = pd.read_csv(os.path.join(root, f))
                s['meeting'] = f.replace('_pyannote_speaker_summary.csv', '')
                rel = os.path.relpath(root, DIAR_DIR)
                city = None
                for prefix, city_name in CITY_MAP.items():
                    if rel.startswith(prefix):
                        city = city_name
                        break
                if city and city in PROD_CITIES:
                    s['city'] = city
                    summaries.append(s)
            except Exception:
                pass
    if not summaries:
        return pd.DataFrame()
    speakers = pd.concat(summaries, ignore_index=True)
    return speakers[['city', 'meeting', 'speaker_id', 'total_speaking_time_seconds']]


def ablation_2d_speaking_duration(gt, preds):
    """2d. Effect of speaking duration (binned) on each method."""
    section_header("2d. EFFECT OF SPEAKING DURATION")

    merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')

    # Use diarization speaker summaries for total speaking time
    spk_summ = _load_speaker_summaries()
    merged = merged.merge(
        spk_summ, on=['city', 'meeting', 'speaker_id'], how='inner')
    merged = merged.dropna(subset=['total_speaking_time_seconds'])

    bins = [0, 30, 120, 300, float('inf')]
    labels_bin = ['<30s', '30-120s', '120-300s', '>300s']
    merged['duration_bin'] = pd.cut(
        merged['total_speaking_time_seconds'], bins=bins, labels=labels_bin)

    methods = [
        ('Pass 3', 'label_pass3'),
        ('5-shot', 'label_5shot'),
        ('Window 2b', 'label_w2b'),
        ('Majority', 'label_majority'),
    ]

    rows = []
    for bin_label in labels_bin:
        grp = merged[merged['duration_bin'] == bin_label]
        n = len(grp)
        print(f"  {bin_label:<12} (N={n})")
        for method_name, col in methods:
            valid = grp.dropna(subset=[col])
            if len(valid) == 0:
                continue
            acc = (valid['gt_label'] == valid[col]).mean()
            rows.append({
                'duration_bin': bin_label, 'method': method_name,
                'n': len(valid), 'accuracy': acc,
            })
            print(f"    {method_name:<15} Acc={acc:.3f}")

    return pd.DataFrame(rows)


def ablation_2e_temporal_position(gt, preds):
    """2e. Effect of temporal position (relative entry tertiles)."""
    section_header("2e. EFFECT OF TEMPORAL POSITION")

    manifest = pd.read_csv(MANIFEST)
    # Compute first appearance per speaker and meeting length
    speaker_first = manifest.groupby(
        ['city', 'meeting', 'speaker_id'])['start_time'].min().reset_index(
        name='first_time')
    meeting_end = manifest.groupby(
        ['city', 'meeting'])['end_time'].max().reset_index(name='meeting_end')
    speaker_first = speaker_first.merge(meeting_end, on=['city', 'meeting'])
    speaker_first['rel_entry'] = speaker_first['first_time'] / speaker_first['meeting_end']

    merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')
    merged = merged.merge(
        speaker_first[['city', 'meeting', 'speaker_id', 'rel_entry']],
        on=['city', 'meeting', 'speaker_id'], how='inner')

    # Tertiles
    merged['position'] = pd.qcut(
        merged['rel_entry'], q=3, labels=['Early', 'Middle', 'Late'])

    methods = [
        ('Pass 3', 'label_pass3'),
        ('5-shot', 'label_5shot'),
        ('Window 2b', 'label_w2b'),
        ('Majority', 'label_majority'),
    ]

    rows = []
    for pos in ['Early', 'Middle', 'Late']:
        grp = merged[merged['position'] == pos]
        n = len(grp)
        print(f"  {pos:<10} (N={n})")
        for method_name, col in methods:
            valid = grp.dropna(subset=[col])
            if len(valid) == 0:
                continue
            acc = (valid['gt_label'] == valid[col]).mean()
            rows.append({
                'position': pos, 'method': method_name,
                'n': len(valid), 'accuracy': acc,
            })
            print(f"    {method_name:<15} Acc={acc:.3f}")

    return pd.DataFrame(rows)


def ablation_2f_method_agreement(gt, preds):
    """2f. Method agreement: pairwise kappa, error overlap."""
    section_header("2f. METHOD AGREEMENT")

    merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')
    merged = merged.dropna(subset=['label_pass3', 'label_5shot', 'label_w2b'])

    pairs = [
        ('Pass3', 'label_pass3', '5shot', 'label_5shot'),
        ('Pass3', 'label_pass3', 'Window2b', 'label_w2b'),
        ('5shot', 'label_5shot', 'Window2b', 'label_w2b'),
    ]

    rows = []
    for name_a, col_a, name_b, col_b in pairs:
        kappa = cohen_kappa_score(merged[col_a], merged[col_b])
        agree = (merged[col_a] == merged[col_b]).mean()
        rows.append({
            'pair': f'{name_a} vs {name_b}',
            'agreement': agree, 'kappa': kappa,
        })
        print(f"  {name_a} vs {name_b}:  Agreement={agree:.3f}  κ={kappa:.3f}")

    # Error overlap analysis
    print(f"\n  --- Error Overlap ---")
    methods = {
        'Pass3': 'label_pass3',
        '5shot': 'label_5shot',
        'Window2b': 'label_w2b',
    }
    errors = {}
    for name, col in methods.items():
        errors[name] = set(merged[merged[col] != merged['gt_label']].index)

    for name, err_set in errors.items():
        n_err = len(err_set)
        others = set()
        for other_name, other_set in errors.items():
            if other_name != name:
                others |= other_set
        unique = err_set - others
        shared = err_set & others
        print(f"  {name}: {n_err} errors total, "
              f"{len(unique)} unique ({len(unique)/max(n_err,1)*100:.0f}%), "
              f"{len(shared)} shared ({len(shared)/max(n_err,1)*100:.0f}%)")

    return pd.DataFrame(rows)


def ablation_2g_mcnemar(gt, preds):
    """2g. McNemar's test for pairwise method comparison."""
    section_header("2g. McNEMAR'S TEST")

    merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')
    merged = merged.dropna(subset=['label_pass3', 'label_5shot', 'label_w2b'])

    pairs = [
        ('Pass3', 'label_pass3', '5shot', 'label_5shot'),
        ('Pass3', 'label_pass3', 'Window2b', 'label_w2b'),
        ('5shot', 'label_5shot', 'Window2b', 'label_w2b'),
        ('Pass3', 'label_pass3', 'Majority', 'label_majority'),
        ('5shot', 'label_5shot', 'Majority', 'label_majority'),
        ('Window2b', 'label_w2b', 'Majority', 'label_majority'),
    ]

    rows = []
    for name_a, col_a, name_b, col_b in pairs:
        valid = merged.dropna(subset=[col_a, col_b])
        correct_a = (valid['gt_label'] == valid[col_a])
        correct_b = (valid['gt_label'] == valid[col_b])

        # McNemar contingency: b = A correct & B wrong, c = A wrong & B correct
        b = ((correct_a) & (~correct_b)).sum()
        c = ((~correct_a) & (correct_b)).sum()

        # McNemar's chi-squared (with continuity correction)
        if b + c == 0:
            chi2, p_val = 0.0, 1.0
        else:
            chi2 = (abs(b - c) - 1) ** 2 / (b + c)
            from scipy.stats import chi2 as chi2_dist
            p_val = 1 - chi2_dist.cdf(chi2, df=1)

        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
        rows.append({
            'pair': f'{name_a} vs {name_b}',
            'b_a_right_b_wrong': int(b), 'c_a_wrong_b_right': int(c),
            'chi2': chi2, 'p_value': p_val, 'significance': sig,
        })
        print(f"  {name_a} vs {name_b}:  b={b}, c={c}, "
              f"χ²={chi2:.2f}, p={p_val:.4f} {sig}")

    return pd.DataFrame(rows)


def main():
    print("=" * 70)
    print("  KDD ABLATION STUDY")
    print("=" * 70)

    print("\nLoading ground truth (rounds 2, 4, 5, 6, 7)...")
    gt = load_full_ground_truth()
    print(f"  Ground truth: {len(gt)} speakers")
    print(f"  Cities: {sorted(gt['city'].unique())}")
    print(f"  Labels: {gt['gt_label'].value_counts().to_dict()}")

    print("\nLoading predictions...")
    preds = load_all_predictions()
    pass3_all = load_pass3_all_passes()

    # Run all ablation sections
    results = {}
    results['2a'] = ablation_2a_bootstrap_convergence(gt, pass3_all)
    results['2b'] = ablation_2b_exemplar_count(gt, pass3_all)
    results['2c'] = ablation_2c_query_clips(gt, pass3_all)
    results['2d'] = ablation_2d_speaking_duration(gt, preds)
    results['2e'] = ablation_2e_temporal_position(gt, preds)
    results['2f'] = ablation_2f_method_agreement(gt, preds)
    results['2g'] = ablation_2g_mcnemar(gt, preds)

    # Save combined results
    out_path = OUTPUT_DIR / "ablation_results.csv"
    all_rows = []
    for section, df in results.items():
        df_copy = df.copy()
        df_copy.insert(0, 'section', section)
        all_rows.append(df_copy)
    combined = pd.concat(all_rows, ignore_index=True)
    combined.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print(f"  Total rows: {len(combined)}")


if __name__ == "__main__":
    main()

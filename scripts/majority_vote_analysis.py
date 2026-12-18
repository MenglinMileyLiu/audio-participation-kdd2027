#!/usr/bin/env python3
"""
Majority vote analysis: merge pass3 + 5shot + window2b labels,
apply majority vote, compute validation metrics against ground truth,
and re-run Section 6 descriptive analysis with majority vote labels.

Usage:
  python scripts/majority_vote_analysis.py
"""

import os
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "output" / "production_results"
RESULTS_5SHOT = PROJECT_ROOT / "output" / "production_results_5shot"
RESULTS_W2B = PROJECT_ROOT / "output" / "production_results_window2b"
GT_R2 = PROJECT_ROOT / "output" / "ra_annotation" / "round2_results" / "consensus_ground_truth.csv"
GT_R4 = PROJECT_ROOT / "output" / "ra_annotation" / "round4_results" / "consensus_ground_truth.csv"
DIAR_DIR = PROJECT_ROOT / "output" / "diarization"
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"

PROD_CITIES = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']


def gini(array):
    array = np.array(array, dtype=float)
    array = array[array > 0]
    if len(array) <= 1:
        return np.nan
    array = np.sort(array)
    n = len(array)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * array) - (n + 1) * np.sum(array)) / (n * np.sum(array))


def load_pass3():
    """Load pass 3 labels."""
    df = pd.read_csv(RESULTS_DIR / "ALL_CITIES_pass3_results.csv")
    df = df[df['pass'] == 3].copy()
    df = df[df['label'].isin(['official', 'citizen'])]
    return df[['city', 'meeting', 'speaker_id', 'label']].rename(columns={'label': 'label_pass3'})


def load_5shot():
    """Load 5-shot labels."""
    df = pd.read_csv(RESULTS_5SHOT / "ALL_CITIES_5shot_results.csv")
    df = df[df['label'].isin(['official', 'citizen'])]
    return df[['city', 'meeting', 'speaker_id', 'label']].rename(columns={'label': 'label_5shot'})


def load_window2b():
    """Load window2b labels."""
    df = pd.read_csv(RESULTS_W2B / "ALL_CITIES_window2b_results.csv")
    df = df[df['label'].isin(['official', 'citizen'])]
    return df[['city', 'meeting', 'speaker_id', 'label']].rename(columns={'label': 'label_w2b'})


def load_ground_truth():
    """Load and merge rounds 2+4 consensus ground truth (production cities only)."""
    r2 = pd.read_csv(GT_R2)
    r4 = pd.read_csv(GT_R4)
    gt = pd.concat([r2, r4], ignore_index=True)
    gt = gt[gt['consensus_label'].isin(['official', 'citizen'])]
    gt = gt.drop_duplicates(subset=['city', 'meeting', 'speaker_id'])
    gt = gt[gt['city'].isin(PROD_CITIES)]
    return gt[['city', 'meeting', 'speaker_id', 'consensus_label']].rename(
        columns={'consensus_label': 'gt_label'})


def majority_vote(row):
    """Apply majority vote across 3 methods."""
    votes = [row.get('label_pass3'), row.get('label_5shot'), row.get('label_w2b')]
    votes = [v for v in votes if pd.notna(v) and v in ('official', 'citizen')]
    if len(votes) == 0:
        return np.nan
    counts = Counter(votes)
    return counts.most_common(1)[0][0]


def compute_metrics(y_true, y_pred, label='citizen'):
    """Compute accuracy, kappa, precision, recall, F1."""
    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[label], average=None, zero_division=0)
    return acc, kappa, p[0], r[0], f1[0]


def load_speaker_summaries():
    """Load all speaker summary CSVs from diarization output."""
    summaries = []
    for root, dirs, files in os.walk(DIAR_DIR):
        for f in files:
            if f.endswith('_speaker_summary.csv'):
                try:
                    s = pd.read_csv(os.path.join(root, f))
                    s['meeting'] = f.replace('_pyannote_speaker_summary.csv', '')
                    rel = os.path.relpath(root, DIAR_DIR)
                    if rel.startswith('Asbury'):
                        s['city'] = 'Asbury_Park'
                    elif rel.startswith('Brockton'):
                        s['city'] = 'Brockton'
                    elif rel.startswith('Jersey'):
                        s['city'] = 'Jersey_City'
                    elif rel.startswith('Inglewood'):
                        s['city'] = 'Inglewood'
                    elif rel.startswith('East'):
                        s['city'] = 'East_Palo_Alto'
                    elif rel.startswith('NB') or rel.startswith('New'):
                        s['city'] = 'New_Brunswick'
                    else:
                        s['city'] = 'Other'
                    summaries.append(s)
                except Exception:
                    pass
    speakers = pd.concat(summaries, ignore_index=True)
    return speakers[speakers['city'].isin(PROD_CITIES)]


def main():
    # =========================================================================
    # PART 1: VALIDATION METRICS ON GROUND TRUTH (N=373)
    # =========================================================================
    print("=" * 70)
    print("PART 1: PRODUCTION VALIDATION METRICS")
    print("=" * 70)

    print("\nLoading labels from all 3 methods...")
    pass3 = load_pass3()
    fiveshot = load_5shot()
    w2b = load_window2b()
    gt = load_ground_truth()

    print(f"  Pass3: {len(pass3):,} speakers")
    print(f"  5-shot: {len(fiveshot):,} speakers")
    print(f"  Window2b: {len(w2b):,} speakers")
    print(f"  Ground truth (production cities): {len(gt)} speakers")

    # Merge all three with ground truth
    merged = gt.copy()
    merged = merged.merge(pass3, on=['city', 'meeting', 'speaker_id'], how='left')
    merged = merged.merge(fiveshot, on=['city', 'meeting', 'speaker_id'], how='left')
    merged = merged.merge(w2b, on=['city', 'meeting', 'speaker_id'], how='left')

    # Filter to speakers with all 3 predictions
    has_all3 = merged.dropna(subset=['label_pass3', 'label_5shot', 'label_w2b'])
    print(f"\n  GT speakers with all 3 predictions: {len(has_all3)}")
    print(f"  GT label distribution: {has_all3['gt_label'].value_counts().to_dict()}")

    # Apply majority vote
    has_all3 = has_all3.copy()
    has_all3['label_majority'] = has_all3.apply(majority_vote, axis=1)

    # AND ensembles
    has_all3['label_and_5shot_pass3'] = has_all3.apply(
        lambda r: 'citizen' if r['label_5shot'] == 'citizen' and r['label_pass3'] == 'citizen' else 'official', axis=1)
    has_all3['label_and_pass3_w2b'] = has_all3.apply(
        lambda r: 'citizen' if r['label_pass3'] == 'citizen' and r['label_w2b'] == 'citizen' else 'official', axis=1)

    N = len(has_all3)
    y_true = has_all3['gt_label']

    print(f"\n{'Method':<35} {'N':>4} {'Acc':>6} {'κ':>6} {'CitP':>6} {'CitR':>6} {'CitF1':>6}")
    print("-" * 75)

    for method, col in [
        ('5-shot (fixed exemplars)', 'label_5shot'),
        ('Pass 3 (bootstrapped)', 'label_pass3'),
        ('Window 2b (audio + labels)', 'label_w2b'),
        ('AND: 5-shot ∩ Pass 3', 'label_and_5shot_pass3'),
        ('AND: Pass 3 ∩ Window 2b', 'label_and_pass3_w2b'),
        ('Majority (2/3)', 'label_majority'),
    ]:
        acc, kappa, p, r, f1 = compute_metrics(y_true, has_all3[col])
        print(f"  {method:<33} {N:>4} {acc:>6.3f} {kappa:>6.3f} {p:>6.3f} {r:>6.3f} {f1:>6.3f}")

    # Per-city breakdown
    print(f"\n--- Per-City Breakdown (Majority Vote) ---")
    for city in sorted(has_all3['city'].unique()):
        c = has_all3[has_all3['city'] == city]
        if len(c) >= 5:
            acc, kappa, p, r, f1 = compute_metrics(c['gt_label'], c['label_majority'])
            n_cit = (c['gt_label'] == 'citizen').sum()
            n_off = (c['gt_label'] == 'official').sum()
            print(f"  {city:<16} N={len(c):>3} (off={n_off}, cit={n_cit})  "
                  f"Acc={acc:.3f}  κ={kappa:.3f}  CitF1={f1:.3f}")

    # =========================================================================
    # PART 2: DESCRIPTIVE ANALYSIS WITH MAJORITY VOTE LABELS
    # =========================================================================
    print("\n\n" + "=" * 70)
    print("PART 2: DESCRIPTIVE ANALYSIS WITH MAJORITY VOTE LABELS")
    print("=" * 70)

    # Merge all 3 methods for full production corpus
    all_labels = pass3.merge(fiveshot, on=['city', 'meeting', 'speaker_id'], how='outer')
    all_labels = all_labels.merge(w2b, on=['city', 'meeting', 'speaker_id'], how='outer')
    all_labels['label'] = all_labels.apply(majority_vote, axis=1)
    all_labels = all_labels.dropna(subset=['label'])
    all_labels = all_labels[['city', 'meeting', 'speaker_id', 'label']]

    print(f"\n  Total speakers with majority vote label: {len(all_labels):,}")
    print(f"  Meetings: {all_labels['meeting'].nunique()}")
    print(f"  Labels: {all_labels['label'].value_counts().to_dict()}")

    # Merge with speaker summaries
    speakers = load_speaker_summaries()
    merged = all_labels.merge(
        speakers[['city', 'meeting', 'speaker_id', 'total_speaking_time_seconds', 'num_segments']],
        on=['city', 'meeting', 'speaker_id'], how='inner'
    )
    print(f"  Merged with speaking time: {len(merged):,} speakers, {merged['meeting'].nunique()} meetings")

    # --- 1. Label Distribution ---
    print(f"\n{'─'*70}\n1. LABEL DISTRIBUTION\n{'─'*70}")
    total = len(merged)
    for lbl in ['official', 'citizen']:
        n = (merged['label'] == lbl).sum()
        print(f"  {lbl:<10} {n:>6,} ({n/total*100:.1f}%)")
    print(f"\n  By city:")
    for city in sorted(merged['city'].unique()):
        c = merged[merged['city'] == city]
        off = (c['label'] == 'official').mean() * 100
        print(f"    {city:<16} official: {off:.1f}%  citizen: {100-off:.1f}%  (n={len(c):,})")

    # --- 2. Speaking Time by Role ---
    print(f"\n{'─'*70}\n2. SPEAKING TIME BY ROLE\n{'─'*70}")
    for lbl in ['official', 'citizen']:
        st = merged[merged['label'] == lbl]['total_speaking_time_seconds']
        print(f"\n  {lbl.upper()} (n={len(st):,}):")
        print(f"    Median: {st.median():.0f}s ({st.median()/60:.1f} min)")
        print(f"    Mean:   {st.mean():.0f}s ({st.mean()/60:.1f} min)")
        print(f"    ≤30s: {(st<=30).mean()*100:.1f}%  30s-2m: {((st>30)&(st<=120)).mean()*100:.1f}%  "
              f"2-5m: {((st>120)&(st<=300)).mean()*100:.1f}%  >5m: {(st>300).mean()*100:.1f}%  >15m: {(st>900).mean()*100:.1f}%")
    off_med = merged[merged['label']=='official']['total_speaking_time_seconds'].median()
    cit_med = merged[merged['label']=='citizen']['total_speaking_time_seconds'].median()
    print(f"\n  Official median: {off_med:.0f}s, Citizen median: {cit_med:.0f}s")

    # --- 3. Floor Share ---
    print(f"\n{'─'*70}\n3. MEETING-LEVEL FLOOR SHARE\n{'─'*70}")
    mt = merged.groupby(['city', 'meeting', 'label'])['total_speaking_time_seconds'].sum().unstack(fill_value=0)
    mt['total'] = mt.sum(axis=1)
    mt['citizen_share'] = mt.get('citizen', 0) / mt['total']
    cs = mt['citizen_share']
    print(f"  Citizen floor share: median {cs.median()*100:.1f}%, mean {cs.mean()*100:.1f}%")
    print(f"  Meetings with <5% citizen floor: {(cs < 0.05).mean()*100:.1f}%")
    print(f"\n  By city:")
    for city in sorted(merged['city'].unique()):
        cm = mt.loc[mt.index.get_level_values('city') == city, 'citizen_share']
        print(f"    {city:<16} {cm.median()*100:.1f}% (median)")

    # --- 4. Speaker Counts & Meetings with 0 citizens ---
    print(f"\n{'─'*70}\n4. SPEAKER COUNTS PER MEETING\n{'─'*70}")
    mc = merged.groupby(['city', 'meeting', 'label']).size().unstack(fill_value=0).reset_index()
    if 'citizen' in mc.columns:
        print(f"  Meetings with 0 citizens: {(mc['citizen']==0).sum()} ({(mc['citizen']==0).mean()*100:.1f}%)")
        print(f"  Citizens/meeting: median {mc['citizen'].median():.0f}, mean {mc['citizen'].mean():.1f}")

    # --- 5. Inequality ---
    print(f"\n{'─'*70}\n5. WITHIN-ROLE INEQUALITY (Gini)\n{'─'*70}")
    all_g = merged.groupby(['city','meeting'])['total_speaking_time_seconds'].apply(gini).dropna()
    off_g = merged[merged['label']=='official'].groupby(['city','meeting'])['total_speaking_time_seconds'].apply(gini).dropna()
    cit_g = merged[merged['label']=='citizen'].groupby(['city','meeting'])['total_speaking_time_seconds'].apply(gini).dropna()
    print(f"  Overall:         {all_g.median():.3f}")
    print(f"  Within-official: {off_g.median():.3f}")
    print(f"  Within-citizen:  {cit_g.median():.3f}")

    # --- 6. Top Speaker ---
    print(f"\n{'─'*70}\n6. TOP SPEAKER IDENTITY\n{'─'*70}")
    def top1_is_off(g):
        return 1 if g.nlargest(1, 'total_speaking_time_seconds').iloc[0]['label'] == 'official' else 0
    def top3_all_off(g):
        top3 = g.nlargest(3, 'total_speaking_time_seconds')
        return 1 if (top3['label'] == 'official').all() else 0
    top1 = merged.groupby(['city','meeting']).apply(top1_is_off)
    top3 = merged.groupby(['city','meeting']).apply(top3_all_off)
    print(f"  Top-1 speaker is official: {top1.mean()*100:.1f}%")
    print(f"  Top-3 speakers all official: {top3.mean()*100:.1f}%")

    # --- 7. Temporal Entry ---
    print(f"\n{'─'*70}\n7. TEMPORAL ENTRY BY ROLE\n{'─'*70}")
    manifest = pd.read_csv(MANIFEST)
    sf = manifest.groupby(['city','meeting','speaker_id'])['start_time'].min().reset_index(name='first_time')
    me = manifest.groupby(['city','meeting'])['end_time'].max().reset_index(name='meeting_end')
    sf = sf.merge(me, on=['city','meeting'])
    sf['rel_entry'] = sf['first_time'] / sf['meeting_end']
    el = sf.merge(all_labels, on=['city','meeting','speaker_id'], how='inner')
    for lbl in ['official', 'citizen']:
        re = el[el['label'] == lbl]['rel_entry']
        print(f"  {lbl.upper()}: median entry at {re.median()*100:.0f}% of meeting")

    # --- 8. COVID ---
    print(f"\n{'─'*70}\n8. COVID TRANSITION\n{'─'*70}")
    manifest['iso_date'] = pd.to_datetime(manifest['iso_date'], errors='coerce')
    md = manifest.groupby(['city','meeting'])['iso_date'].first().reset_index()
    mc_d = mc.merge(md, on=['city','meeting'], how='left')
    mc_d['year'] = mc_d['iso_date'].dt.year
    mc_d = mc_d[mc_d['year'].between(2017, 2023)]

    # Also compute floor share per meeting per period
    mt_reset = mt.reset_index()
    mt_d = mt_reset.merge(md, on=['city','meeting'], how='left')
    mt_d['year'] = mt_d['iso_date'].dt.year

    for pname, yrs in [('Pre-COVID (2017-19)', [2017,2018,2019]),
                        ('COVID (2020-21)', [2020,2021]),
                        ('Post-COVID (2022-23)', [2022,2023])]:
        p = mc_d[mc_d['year'].isin(yrs)]
        pt = mt_d[mt_d['year'].isin(yrs)]
        if len(p) > 0 and 'citizen' in p.columns:
            cit_share_speakers = (p['citizen'] / (p['official'] + p['citizen'])).dropna()
            cit_floor = pt['citizen_share'].dropna()
            print(f"  {pname:<22} n={len(p):>4}  "
                  f"cit speaker share: {cit_share_speakers.median()*100:.1f}%  "
                  f"cit floor share: {cit_floor.median()*100:.1f}%")

    # --- Summary table for LaTeX ---
    print(f"\n{'─'*70}\nSUMMARY TABLE FOR LATEX (Table 8)\n{'─'*70}")
    for city in sorted(merged['city'].unique()) + ['All']:
        if city == 'All':
            c = merged
            cm = mt
        else:
            c = merged[merged['city'] == city]
            cm = mt.loc[mt.index.get_level_values('city') == city]
        n_meetings = c[['city','meeting']].drop_duplicates().shape[0]
        n_speakers = len(c)
        off_pct = (c['label'] == 'official').mean() * 100
        cit_pct = (c['label'] == 'citizen').mean() * 100
        cit_floor = cm['citizen_share'].median() * 100
        gini_val = c.groupby(['city','meeting'])['total_speaking_time_seconds'].apply(gini).dropna().median()
        print(f"  {city:<16} {n_meetings:>5} meetings, {n_speakers:>6,} speakers, "
              f"off {off_pct:.1f}%, cit {cit_pct:.1f}%, floor {cit_floor:.1f}%, gini {gini_val:.3f}")


if __name__ == "__main__":
    main()

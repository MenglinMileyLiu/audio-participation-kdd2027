#!/usr/bin/env python3
"""
Analysis of production classification results for Section 6 (Results).

Merges Gemini classification labels (pass 3 = final bootstrapped consensus)
with raw diarization speaker summaries to produce role-disaggregated statistics.

Usage:
  python scripts/production_results_analysis.py
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "output" / "production_results"
DIAR_DIR = PROJECT_ROOT / "output" / "diarization"
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"

PROD_CITIES = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']


def gini(array):
    """Compute Gini coefficient of inequality."""
    array = np.array(array, dtype=float)
    array = array[array > 0]
    if len(array) <= 1:
        return np.nan
    array = np.sort(array)
    n = len(array)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * array) - (n + 1) * np.sum(array)) / (n * np.sum(array))


def load_labels():
    """Load pass 3 (final bootstrapped) labels from all cities."""
    all_dfs = []
    for city in PROD_CITIES:
        path = RESULTS_DIR / f"{city}_pass3_results.csv"
        if path.exists():
            df = pd.read_csv(path)
            df_p3 = df[df['pass'] == 3].copy()
            all_dfs.append(df_p3)
    labels = pd.concat(all_dfs, ignore_index=True)
    labels = labels[labels['label'] != 'error'].copy()
    return labels[['city', 'meeting', 'speaker_id', 'label']]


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
    print("Loading classification labels (pass 3)...")
    labels = load_labels()
    print(f"  {len(labels):,} speakers, {labels['meeting'].nunique()} meetings")

    print("Loading speaker summaries...")
    speakers = load_speaker_summaries()

    print("Merging...")
    merged = labels.merge(
        speakers[['city', 'meeting', 'speaker_id', 'total_speaking_time_seconds', 'num_segments']],
        on=['city', 'meeting', 'speaker_id'], how='inner'
    )
    print(f"  Merged: {len(merged):,} speakers, {merged['meeting'].nunique()} meetings\n")

    # =========================================================================
    print("=" * 70)
    print("PRODUCTION CLASSIFICATION RESULTS — PASS 3 (BOOTSTRAPPED)")
    print("=" * 70)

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
    print(f"\n{'─'*70}\n2. SPEAKING TIME BY ROLE (uncapped)\n{'─'*70}")
    for lbl in ['official', 'citizen']:
        st = merged[merged['label'] == lbl]['total_speaking_time_seconds']
        print(f"\n  {lbl.upper()} (n={len(st):,}):")
        print(f"    Median: {st.median():.0f}s ({st.median()/60:.1f} min)")
        print(f"    Mean:   {st.mean():.0f}s ({st.mean()/60:.1f} min)")
        print(f"    IQR:    [{st.quantile(0.25):.0f}s, {st.quantile(0.75):.0f}s]")
        print(f"    ≤30s: {(st<=30).mean()*100:.1f}%  >5min: {(st>300).mean()*100:.1f}%  >15min: {(st>900).mean()*100:.1f}%")
    off_med = merged[merged['label']=='official']['total_speaking_time_seconds'].median()
    cit_med = merged[merged['label']=='citizen']['total_speaking_time_seconds'].median()
    print(f"\n  Ratio (official/citizen median): {off_med/cit_med:.2f}x")

    # --- 3. Floor Share ---
    print(f"\n{'─'*70}\n3. MEETING-LEVEL FLOOR SHARE\n{'─'*70}")
    mt = merged.groupby(['city', 'meeting', 'label'])['total_speaking_time_seconds'].sum().unstack(fill_value=0)
    mt['total'] = mt.sum(axis=1)
    mt['citizen_share'] = mt.get('citizen', 0) / mt['total']
    cs = mt['citizen_share']
    print(f"  Citizen floor share: median {cs.median()*100:.1f}%, mean {cs.mean()*100:.1f}%")
    print(f"\n  By city:")
    for city in sorted(merged['city'].unique()):
        cm = mt.loc[mt.index.get_level_values('city') == city, 'citizen_share']
        print(f"    {city:<16} {cm.median()*100:.1f}% (median)")

    # --- 4. Speaker Counts ---
    print(f"\n{'─'*70}\n4. SPEAKER COUNTS PER MEETING\n{'─'*70}")
    mc = merged.groupby(['city', 'meeting', 'label']).size().unstack(fill_value=0).reset_index()
    print(f"  Officials/meeting: median {mc['official'].median():.0f}")
    if 'citizen' in mc.columns:
        print(f"  Citizens/meeting:  median {mc['citizen'].median():.0f}")
        print(f"  Meetings with 0 citizens: {(mc['citizen']==0).mean()*100:.1f}%")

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
    top1 = merged.groupby(['city','meeting']).apply(top1_is_off)
    print(f"  Top-1 speaker is official: {top1.mean()*100:.1f}%")

    # --- 7. Temporal Entry ---
    print(f"\n{'─'*70}\n7. TEMPORAL ENTRY BY ROLE\n{'─'*70}")
    manifest = pd.read_csv(MANIFEST)
    sf = manifest.groupby(['city','meeting','speaker_id'])['start_time'].min().reset_index(name='first_time')
    me = manifest.groupby(['city','meeting'])['end_time'].max().reset_index(name='meeting_end')
    sf = sf.merge(me, on=['city','meeting'])
    sf['rel_entry'] = sf['first_time'] / sf['meeting_end']
    el = sf.merge(labels, on=['city','meeting','speaker_id'], how='inner')
    for lbl in ['official', 'citizen']:
        re = el[el['label'] == lbl]['rel_entry']
        print(f"  {lbl.upper()}: median entry at {re.median()*100:.1f}% of meeting")

    # --- 8. COVID ---
    print(f"\n{'─'*70}\n8. COVID TRANSITION\n{'─'*70}")
    manifest['iso_date'] = pd.to_datetime(manifest['iso_date'], errors='coerce')
    md = manifest.groupby(['city','meeting'])['iso_date'].first().reset_index()
    mc_d = mc.merge(md, on=['city','meeting'], how='left')
    mc_d['year'] = mc_d['iso_date'].dt.year
    mc_d = mc_d[mc_d['year'].between(2017, 2023)]
    for pname, yrs in [('Pre-COVID (2017-19)', [2017,2018,2019]),
                        ('COVID (2020-21)', [2020,2021]),
                        ('Post-COVID (2022-23)', [2022,2023])]:
        p = mc_d[mc_d['year'].isin(yrs)]
        if len(p) > 0 and 'citizen' in p.columns:
            share = (p['citizen'] / (p['official'] + p['citizen'])).median() * 100
            print(f"  {pname:<22} n={len(p):>3}  citizens: {p['citizen'].median():.0f}  share: {share:.1f}%")

    # --- Summary ---
    print(f"\n{'─'*70}\nSUMMARY\n{'─'*70}")
    tot_off = merged[merged['label']=='official']['total_speaking_time_seconds'].sum()
    tot_cit = merged[merged['label']=='citizen']['total_speaking_time_seconds'].sum()
    tot_all = tot_off + tot_cit
    print(f"  {merged['meeting'].nunique()} meetings, {len(merged):,} speakers")
    print(f"  {tot_all/3600:.0f} hrs speech (officials: {tot_off/3600:.0f}, citizens: {tot_cit/3600:.0f})")
    print(f"  Citizens: {(merged['label']=='citizen').mean()*100:.1f}% of speakers, {tot_cit/tot_all*100:.1f}% of floor time")


if __name__ == "__main__":
    main()

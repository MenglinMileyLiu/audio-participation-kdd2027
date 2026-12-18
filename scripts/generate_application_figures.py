#!/usr/bin/env python3
"""
Generate figures for the Application section (Section 6) of the paper.

Figure 1: The Participation Gap — grouped bar chart of citizen headcount share
           vs citizen floor share by city.
Figure 2: COVID-19 Participation Shock — quarterly time series of citizen
           speaker share and floor share with pandemic shading.

Usage:
  python scripts/generate_application_figures.py
"""

import os
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "output" / "production_results"
RESULTS_5SHOT = PROJECT_ROOT / "output" / "production_results_5shot"
RESULTS_W2B = PROJECT_ROOT / "output" / "production_results_window2b"
DIAR_DIR = PROJECT_ROOT / "output" / "diarization"
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"

PROD_CITIES = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']

CITY_LABELS = {
    'Asbury_Park': 'Asbury Park',
    'Brockton': 'Brockton',
    'Inglewood': 'Inglewood',
    'Jersey_City': 'Jersey City',
    'New_Brunswick': 'New Brunswick',
}


# ── Data loading (reused from majority_vote_analysis.py) ──────────────────────

def load_pass3():
    df = pd.read_csv(RESULTS_DIR / "ALL_CITIES_pass3_results.csv")
    df = df[df['pass'] == 3].copy()
    df = df[df['label'].isin(['official', 'citizen'])]
    return df[['city', 'meeting', 'speaker_id', 'label']].rename(columns={'label': 'label_pass3'})


def load_5shot():
    df = pd.read_csv(RESULTS_5SHOT / "ALL_CITIES_5shot_results.csv")
    df = df[df['label'].isin(['official', 'citizen'])]
    return df[['city', 'meeting', 'speaker_id', 'label']].rename(columns={'label': 'label_5shot'})


def load_window2b():
    df = pd.read_csv(RESULTS_W2B / "ALL_CITIES_window2b_results.csv")
    df = df[df['label'].isin(['official', 'citizen'])]
    return df[['city', 'meeting', 'speaker_id', 'label']].rename(columns={'label': 'label_w2b'})


def majority_vote(row):
    votes = [row.get('label_pass3'), row.get('label_5shot'), row.get('label_w2b')]
    votes = [v for v in votes if pd.notna(v) and v in ('official', 'citizen')]
    if len(votes) == 0:
        return np.nan
    counts = Counter(votes)
    return counts.most_common(1)[0][0]


def load_speaker_summaries():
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


def load_merged_data():
    """Load and merge all label sources + speaking time data."""
    pass3 = load_pass3()
    fiveshot = load_5shot()
    w2b = load_window2b()

    all_labels = pass3.merge(fiveshot, on=['city', 'meeting', 'speaker_id'], how='outer')
    all_labels = all_labels.merge(w2b, on=['city', 'meeting', 'speaker_id'], how='outer')
    all_labels['label'] = all_labels.apply(majority_vote, axis=1)
    all_labels = all_labels.dropna(subset=['label'])
    all_labels = all_labels[['city', 'meeting', 'speaker_id', 'label']]

    speakers = load_speaker_summaries()
    merged = all_labels.merge(
        speakers[['city', 'meeting', 'speaker_id', 'total_speaking_time_seconds', 'num_segments']],
        on=['city', 'meeting', 'speaker_id'], how='inner'
    )
    return merged, all_labels


# ── Figure 1: The Participation Gap ──────────────────────────────────────────

def figure_participation_gap(merged):
    """Grouped bar chart: citizen headcount share vs citizen floor share by city."""
    cities_order = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']

    headcount = []
    floorshare = []

    # Both bars are POOLED (corpus) shares so headcount and floor time are on the
    # same basis (W1: the median-across-meetings floor share is not comparable to a
    # pooled headcount proportion). Meeting-median floor shares + skew are reported
    # in Table 3 and the text.
    def pooled_floor(df):
        tot = df['total_speaking_time_seconds'].sum()
        pub = df.loc[df['label'] == 'citizen', 'total_speaking_time_seconds'].sum()
        return 0.0 if tot == 0 else pub / tot * 100

    # Per-meeting cells for a meeting-CLUSTERED bootstrap of both shares (Action 4-iv:
    # uncertainty bands on the headline figure).
    cells = merged.groupby(['city', 'meeting'])[['label', 'total_speaking_time_seconds']].apply(
        lambda m: pd.Series({
            'n_cit': float((m['label'] == 'citizen').sum()),
            'n_tot': float(len(m)),
            'pub_sec': m.loc[m['label'] == 'citizen', 'total_speaking_time_seconds'].sum(),
            'tot_sec': m['total_speaking_time_seconds'].sum(),
        })).reset_index()
    rng = np.random.default_rng(42)
    B = 2000

    def boot_ci(sub):
        a = sub[['n_cit', 'n_tot', 'pub_sec', 'tot_sec']].values.astype(float)
        n = len(a)
        hc, fl = [], []
        for _ in range(B):
            s = a[rng.integers(0, n, n)].sum(axis=0)
            hc.append(s[0] / s[1] * 100)
            fl.append(s[2] / s[3] * 100)
        return np.percentile(hc, [2.5, 97.5]), np.percentile(fl, [2.5, 97.5])

    hc_err = [[], []]
    fl_err = [[], []]
    for city in cities_order + ['ALL']:
        c = merged if city == 'ALL' else merged[merged['city'] == city]
        sub = cells if city == 'ALL' else cells[cells['city'] == city]
        h = (c['label'] == 'citizen').mean() * 100
        f = pooled_floor(c)
        headcount.append(h)
        floorshare.append(f)
        (hlo, hhi), (flo, fhi) = boot_ci(sub)
        hc_err[0].append(max(0, h - hlo)); hc_err[1].append(max(0, hhi - h))
        fl_err[0].append(max(0, f - flo)); fl_err[1].append(max(0, fhi - f))

    labels = [CITY_LABELS[c] for c in cities_order] + ['All']

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(labels))
    width = 0.32

    ekw = dict(capsize=2, error_kw=dict(elinewidth=0.8, capthick=0.8, ecolor='#222222'))
    bars1 = ax.bar(x - width / 2, headcount, width, label='Citizen Headcount Share',
                   color='#555555', edgecolor='black', linewidth=0.5, yerr=hc_err, **ekw)
    bars2 = ax.bar(x + width / 2, floorshare, width, label='Citizen Floor Share',
                   color='#BBBBBB', edgecolor='black', linewidth=0.5,
                   hatch='///', yerr=fl_err, **ekw)

    ax.set_ylabel('Share (%)', fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, rotation=20, ha='right')
    ax.legend(fontsize=9, loc='upper left', framealpha=0.9)
    ax.set_ylim(0, 50)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f'))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linewidth=0.5)

    # Add value labels on bars (placed above the upper CI cap so they don't collide)
    for i, bar in enumerate(bars1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + hc_err[1][i] + 0.9, f'{h:.1f}',
                ha='center', va='bottom', fontsize=7)
    for i, bar in enumerate(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + fl_err[1][i] + 0.9, f'{h:.1f}',
                ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    outpath = FIGURES_DIR / "participation_gap.pdf"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ── Figure 2: COVID-19 Participation Shock ───────────────────────────────────

def figure_covid(merged, all_labels):
    """Time series: quarterly citizen speaker share and floor share."""
    manifest = pd.read_csv(MANIFEST)
    manifest['iso_date'] = pd.to_datetime(manifest['iso_date'], errors='coerce')

    # Get meeting dates
    md = manifest.groupby(['city', 'meeting'])['iso_date'].first().reset_index()

    # Speaker share by quarter
    mc = merged.groupby(['city', 'meeting', 'label']).size().unstack(fill_value=0).reset_index()
    mc_d = mc.merge(md, on=['city', 'meeting'], how='left')
    mc_d = mc_d.dropna(subset=['iso_date'])
    mc_d['quarter'] = mc_d['iso_date'].dt.to_period('Q')

    # Floor share by quarter
    mt = merged.groupby(['city', 'meeting', 'label'])['total_speaking_time_seconds'].sum().unstack(fill_value=0)
    mt['total'] = mt.sum(axis=1)
    mt['citizen_share'] = mt.get('citizen', 0) / mt['total']
    mt_reset = mt.reset_index()
    mt_d = mt_reset.merge(md, on=['city', 'meeting'], how='left')
    mt_d = mt_d.dropna(subset=['iso_date'])
    mt_d['quarter'] = mt_d['iso_date'].dt.to_period('Q')

    # Filter to 2017-2023
    mc_d = mc_d[mc_d['iso_date'].dt.year.between(2017, 2023)]
    mt_d = mt_d[mt_d['iso_date'].dt.year.between(2017, 2023)]

    # Aggregate by quarter
    q_speakers = mc_d.groupby('quarter').agg(
        n_meetings=('city', 'size'),
        n_citizen=('citizen', 'sum') if 'citizen' in mc_d.columns else ('city', 'size'),
        n_official=('official', 'sum') if 'official' in mc_d.columns else ('city', 'size'),
    ).reset_index()
    q_speakers['cit_speaker_share'] = q_speakers['n_citizen'] / (q_speakers['n_citizen'] + q_speakers['n_official']) * 100

    q_floor = mt_d.groupby('quarter')['citizen_share'].median().reset_index()
    q_floor['citizen_share'] *= 100
    q_floor.columns = ['quarter', 'cit_floor_share']

    # Merge
    q = q_speakers.merge(q_floor, on='quarter', how='inner')
    # Filter quarters with >= 5 meetings
    q = q[q['n_meetings'] >= 5]
    q = q.sort_values('quarter')

    # Convert to datetime for plotting
    q['date'] = q['quarter'].apply(lambda p: p.start_time)

    # Meeting-clustered bootstrap CI per quarter (Action 4-iv: bands on the COVID figure)
    rng2 = np.random.default_rng(42)
    Bq = 1000

    def q_band(vals, stat):
        n = len(vals)
        if n < 3:
            return np.nan, np.nan
        out = [stat(vals[rng2.integers(0, n, n)]) for _ in range(Bq)]
        return np.percentile(out, [2.5, 97.5])

    for col in ('citizen', 'official'):
        if col not in mc_d.columns:
            mc_d[col] = 0
    sp_lo, sp_hi, fl_lo, fl_hi = [], [], [], []
    for qq in q['quarter']:
        sp = mc_d.loc[mc_d['quarter'] == qq, ['citizen', 'official']].values.astype(float)
        a, b = q_band(sp, lambda z: z[:, 0].sum() / z.sum() * 100)
        sp_lo.append(a); sp_hi.append(b)
        fv = mt_d.loc[mt_d['quarter'] == qq, 'citizen_share'].values.astype(float)
        c, d = q_band(fv, lambda z: np.median(z) * 100)
        fl_lo.append(c); fl_hi.append(d)

    # Pre-COVID baselines
    pre = q[q['date'] < '2020-03-01']
    baseline_speaker = pre['cit_speaker_share'].mean()
    baseline_floor = pre['cit_floor_share'].mean()

    fig, ax1 = plt.subplots(figsize=(7, 4))

    # Plot speaker share
    line1, = ax1.plot(q['date'], q['cit_speaker_share'], 'o-',
                      color='#333333', markersize=4, linewidth=1.5,
                      label='Citizen Speaker Share')
    ax1.set_ylabel('Citizen Speaker Share (%)', fontsize=10, color='#333333')
    ax1.tick_params(axis='y', labelcolor='#333333')

    # Secondary y-axis for floor share
    ax2 = ax1.twinx()
    line2, = ax2.plot(q['date'], q['cit_floor_share'], 's--',
                      color='#888888', markersize=4, linewidth=1.5,
                      label='Citizen Floor Share')
    ax2.set_ylabel('Citizen Floor Share (%)', fontsize=10, color='#888888')
    ax2.tick_params(axis='y', labelcolor='#888888')

    # 95% meeting-clustered bootstrap bands
    ax1.fill_between(q['date'], sp_lo, sp_hi, color='#333333', alpha=0.13, linewidth=0, zorder=1)
    ax2.fill_between(q['date'], fl_lo, fl_hi, color='#888888', alpha=0.15, linewidth=0, zorder=1)

    # COVID shading
    covid_start = pd.Timestamp('2020-03-01')
    covid_end = pd.Timestamp('2021-06-30')
    ax1.axvspan(covid_start, covid_end, alpha=0.12, color='gray', zorder=0)
    ax1.text(covid_start + (covid_end - covid_start) / 2, ax1.get_ylim()[1] * 0.95,
             'COVID-19', ha='center', va='top', fontsize=8, fontstyle='italic',
             color='#555555')

    # Pre-COVID baseline reference lines
    ax1.axhline(baseline_speaker, color='#333333', linestyle=':', linewidth=0.8, alpha=0.5)
    ax2.axhline(baseline_floor, color='#888888', linestyle=':', linewidth=0.8, alpha=0.5)

    # Combined legend
    lines = [line1, line2]
    labels_legend = [l.get_label() for l in lines]
    ax1.legend(lines, labels_legend, fontsize=8.5, loc='lower left', framealpha=0.9)

    ax1.set_xlabel('')
    ax1.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax1.grid(axis='y', alpha=0.2, linewidth=0.5)

    # Align y-axis zeros
    ax1.set_ylim(bottom=0)
    ax2.set_ylim(bottom=0)

    plt.tight_layout()
    outpath = FIGURES_DIR / "covid_participation.pdf"
    fig.savefig(outpath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading data...")
    merged, all_labels = load_merged_data()
    print(f"  {len(merged):,} speakers across {merged['meeting'].nunique()} meetings\n")

    print("Generating Figure 1: Participation Gap...")
    figure_participation_gap(merged)

    print("Generating Figure 2: COVID-19 Participation Shock...")
    figure_covid(merged, all_labels)

    print("\nDone.")


if __name__ == "__main__":
    main()

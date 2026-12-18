#!/usr/bin/env python3
"""
Descriptive analysis of diarization output for Section 6 (Results).

Produces meeting-level and speaker-level statistics from the full corpus
without requiring classification labels. Uses both:
  - ALL_CITIES_MANIFEST.csv (sampled segments with timestamps)
  - Speaker summary files from output/diarization/ (uncapped totals)

Usage:
  python scripts/descriptive_analysis.py
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
DIAR_DIR = PROJECT_ROOT / "output" / "diarization"

PROD_CITIES = ['Asbury_Park', 'Brockton', 'Jersey_City', 'Inglewood',
               'East_Palo_Alto', 'New_Brunswick']


def gini(array):
    """Compute Gini coefficient of inequality."""
    array = np.array(array, dtype=float)
    array = array[array > 0]
    if len(array) <= 1:
        return 0.0
    array = np.sort(array)
    n = len(array)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * array) - (n + 1) * np.sum(array)) / (n * np.sum(array))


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
    return pd.concat(summaries, ignore_index=True)


def main():
    print("Loading manifest...")
    manifest = pd.read_csv(MANIFEST)
    manifest['iso_date'] = pd.to_datetime(manifest['iso_date'], errors='coerce')

    print("Loading speaker summaries...")
    speakers_full = load_speaker_summaries()
    speakers_full = speakers_full[speakers_full['city'].isin(PROD_CITIES)]

    # =========================================================================
    # MEETING-LEVEL STATS (from manifest)
    # =========================================================================
    meeting_stats = manifest.groupby(['city', 'meeting']).agg(
        n_segments=('segment_id', 'count'),
        n_speakers=('speaker_id', 'nunique'),
        meeting_end_sec=('end_time', 'max'),
        date=('iso_date', 'first'),
    ).reset_index()
    meeting_stats['duration_min'] = meeting_stats['meeting_end_sec'] / 60

    # Filter very short recordings
    meetings = meeting_stats[meeting_stats['duration_min'] >= 5].copy()

    # =========================================================================
    # SPEAKING CONCENTRATION (from uncapped speaker summaries)
    # =========================================================================
    meeting_totals = speakers_full.groupby(['city', 'meeting']).agg(
        total_speech_sec=('total_speaking_time_seconds', 'sum'),
        n_speakers=('speaker_id', 'nunique'),
    ).reset_index()

    # Gini per meeting
    multi = speakers_full.groupby(['city', 'meeting']).filter(lambda g: len(g) > 1)
    mgini = multi.groupby(['city', 'meeting'])['total_speaking_time_seconds'].apply(
        gini).reset_index(name='gini')

    # Top-k shares
    def top_k(group, k):
        total = group['total_speaking_time_seconds'].sum()
        return group.nlargest(k, 'total_speaking_time_seconds')[
            'total_speaking_time_seconds'].sum() / total if total > 0 else 0

    top1 = speakers_full.groupby(['city', 'meeting']).apply(
        lambda g: top_k(g, 1)).reset_index(name='top1_share')
    top3 = speakers_full.groupby(['city', 'meeting']).apply(
        lambda g: top_k(g, 3)).reset_index(name='top3_share')

    # =========================================================================
    # TEMPORAL PATTERNS
    # =========================================================================
    speaker_entry = manifest.groupby(['city', 'meeting', 'speaker_id'])[
        'start_time'].min().reset_index(name='first_time')
    meeting_end = manifest.groupby(['city', 'meeting'])[
        'end_time'].max().reset_index(name='meeting_end_sec')
    speaker_entry = speaker_entry.merge(meeting_end, on=['city', 'meeting'])
    speaker_entry['rel_entry'] = speaker_entry['first_time'] / speaker_entry['meeting_end_sec']

    # =========================================================================
    # COVID TRENDS
    # =========================================================================
    dated = meetings[meetings['date'].notna()].copy()
    dated['year'] = dated['date'].dt.year
    dated = dated[(dated['year'] >= 2017) & (dated['year'] <= 2023)]

    # =========================================================================
    # PRINT RESULTS
    # =========================================================================
    print("\n" + "=" * 65)
    print("DESCRIPTIVE STATISTICS — FULL CORPUS")
    print("=" * 65)

    print(f"\n--- Corpus Scale ---")
    print(f"  Meetings (≥5 min): {len(meetings):,}")
    print(f"  Total segments: {manifest.shape[0]:,}")
    print(f"  Unique speakers (meeting-level): {speakers_full.shape[0]:,}")
    print(f"  Total meeting audio: {meetings['meeting_end_sec'].sum()/3600:.0f} hours")
    print(f"  Total detected speech: {speakers_full['total_speaking_time_seconds'].sum()/3600:.0f} hours")

    print(f"\n--- Meeting Characteristics ---")
    print(f"  Duration: median {meetings['duration_min'].median():.0f} min "
          f"(IQR: {meetings['duration_min'].quantile(0.25):.0f}–{meetings['duration_min'].quantile(0.75):.0f})")
    print(f"  Speakers: median {meetings['n_speakers'].median():.0f} "
          f"(IQR: {meetings['n_speakers'].quantile(0.25):.0f}–{meetings['n_speakers'].quantile(0.75):.0f})")
    print(f"  Speech/meeting: median {meeting_totals['total_speech_sec'].median()/60:.0f} min")

    print(f"\n--- Cross-City ---")
    for city in sorted(meetings['city'].unique()):
        cm = meetings[meetings['city'] == city]
        print(f"  {city:<16} {len(cm):>4} meetings, "
              f"median {cm['duration_min'].median():.0f} min, "
              f"{cm['n_speakers'].median():.0f} speakers")

    print(f"\n--- Speaking Time Inequality ---")
    print(f"  Gini: {mgini['gini'].median():.3f} (median)")
    print(f"  Top-1 share: {top1['top1_share'].median():.3f} (median)")
    print(f"  Top-3 share: {top3['top3_share'].median():.3f} (median)")

    print(f"\n--- Speaker Time Distribution ---")
    st = speakers_full['total_speaking_time_seconds']
    print(f"  Median: {st.median():.0f}s ({st.median()/60:.1f} min)")
    print(f"  Brief (≤30s): {(st <= 30).mean()*100:.1f}%")
    print(f"  Dominant (>15min): {(st > 900).mean()*100:.1f}%")

    print(f"\n--- Temporal Entry ---")
    re = speaker_entry['rel_entry']
    print(f"  Entering first 10%: {(re <= 0.10).mean()*100:.1f}%")
    print(f"  Entering after 75%: {(re > 0.75).mean()*100:.1f}%")

    print(f"\n--- COVID Transition ---")
    pre = dated[dated['year'].isin([2017, 2018, 2019])]
    during = dated[dated['year'].isin([2020, 2021])]
    post = dated[dated['year'].isin([2022, 2023])]
    print(f"  Pre-COVID (2017-19): {pre['n_speakers'].median():.0f} speakers/meeting")
    print(f"  COVID (2020-21):     {during['n_speakers'].median():.0f} speakers/meeting")
    print(f"  Post-COVID (2022-23):{post['n_speakers'].median():.0f} speakers/meeting")


if __name__ == "__main__":
    main()

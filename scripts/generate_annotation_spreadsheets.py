#!/usr/bin/env python3
"""
Generate ready-to-use annotation spreadsheets for RAs.

Three-paradigm annotation plan:
  Paradigm 1 (Full):      2 meetings/city  -> ~14 meetings, watch entire video
  Paradigm 2 (Beginning): 5 meetings/city  -> ~35 meetings, watch first 15%
  Paradigm 3 (Random):    Same P2 meetings -> 5 random timestamps per meeting

Outputs:
  - meeting_assignments.csv   (one row per meeting)
  - speaker_labels.csv        (20 rows per meeting, pre-filled speaker numbers)

Author: auto-generated
Date: 2026-03-10
"""

import pandas as pd
import numpy as np
import os

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
INPUT_CSV = "/Users/menglinliu/Documents/AI4SocSci/audio_participation/data/rent_control_videos_to_scrape.csv"
OUTPUT_DIR = "/Users/menglinliu/Documents/AI4SocSci/audio_participation/output/ra_video_annotation/batch1"

# Duration filter (minutes)
MIN_LENGTH = 45
MAX_LENGTH = 120

# Paradigm sizes
P1_PER_CITY = 2   # full annotation
P2_PER_CITY = 5   # beginning + random

# Random timestamp parameters
N_RANDOM_TIMESTAMPS = 5
TS_MIN_PCT = 0.15   # earliest timestamp at 15% of video
TS_MAX_PCT = 0.90   # latest  timestamp at 90% of video
TS_MIN_GAP_MIN = 5  # minimum 5 minutes between timestamps

# Titles to EXCLUDE (case-insensitive substring match)
EXCLUDE_PATTERNS = [
    "school",
    "board of education",
    "parking",
    "housing authority",
    "planning board",
    "candidate",
    "reorganization",
    "re-organization",
    "zoning",
    "special session",
    "workshop",
    "work session",
    "finance committee",
    "committee meeting",
    "utilities authority",
    "improvement authority",
    "insurance fund",
    "board of elections",
    "board of governors",
    "board of trustees",
    "town hall",
    "real estate committee",
    "joint session",
    "ward",
    "quarterly",
    "opposing hb",
    "barking boutique",
    "county",
    "rent control board",
    "subdivision",
    "vo-tech",
    "public services committee",
    "board of health",
    "economic development authority",
    "subcommittee",
    "accelerated repair",
    "policy subcommittee",
    "sine die",
    "caucus",
    "telephone meeting",
]

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def minutes_to_mmss(minutes):
    """Convert fractional minutes to MM:SS string."""
    total_seconds = int(round(minutes * 60))
    mm = total_seconds // 60
    ss = total_seconds % 60
    return f"{mm}:{ss:02d}"


def generate_random_timestamps(duration_min, n=N_RANDOM_TIMESTAMPS,
                                min_pct=TS_MIN_PCT, max_pct=TS_MAX_PCT,
                                min_gap=TS_MIN_GAP_MIN):
    """
    Generate n random timestamps within [min_pct, max_pct] of video duration,
    each at least min_gap minutes apart. Returns sorted list in MM:SS format.
    """
    lo = duration_min * min_pct
    hi = duration_min * max_pct

    # Try rejection sampling
    for _ in range(1000):
        candidates = np.sort(np.random.uniform(lo, hi, size=n))
        gaps = np.diff(candidates)
        if np.all(gaps >= min_gap):
            return [minutes_to_mmss(t) for t in candidates]

    # Fallback: evenly spaced with small jitter
    base = np.linspace(lo, hi, n)
    jitter = np.random.uniform(-1, 1, size=n)
    timestamps = np.clip(base + jitter, lo, hi)
    timestamps = np.sort(timestamps)
    return [minutes_to_mmss(t) for t in timestamps]


def is_council_meeting(title):
    """
    Return True if the title looks like an actual city council meeting.
    Must contain 'council' AND not match any exclude pattern.
    """
    title_lower = title.lower()

    # Positive filter: must contain 'council'
    if "council" not in title_lower:
        return False

    # Negative filter: exclude known non-council patterns
    for pattern in EXCLUDE_PATTERNS:
        if pattern in title_lower:
            return False

    return True


def select_diverse_years(df, n):
    """
    Select n meetings from df, preferring diversity of years.
    Strategy: sample one per year (shuffled), then fill remaining randomly.
    """
    if len(df) <= n:
        return df

    years = df["year"].unique().tolist()
    np.random.shuffle(years)

    selected_indices = []
    remaining = df.copy()

    # One per year round-robin until we have enough
    for year in years:
        if len(selected_indices) >= n:
            break
        year_rows = remaining[remaining["year"] == year]
        if len(year_rows) > 0:
            pick = year_rows.sample(n=1, random_state=np.random.randint(0, 100000))
            selected_indices.append(pick.index[0])
            remaining = remaining.drop(pick.index)

    # Fill remainder randomly from what is left
    if len(selected_indices) < n:
        still_needed = n - len(selected_indices)
        extra = remaining.sample(n=min(still_needed, len(remaining)),
                                  random_state=np.random.randint(0, 100000))
        selected_indices.extend(extra.index.tolist())

    return df.loc[selected_indices[:n]]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # 1. Read data
    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} videos from {df['place_name'].nunique()} cities.\n")

    # 2. Filter to council meetings in duration range
    df["is_council"] = df["vid_title"].apply(is_council_meeting)
    council = df[df["is_council"]].copy()
    print(f"After excluding non-council meetings: {len(council)} videos remain.")

    council = council[
        (council["vid_length_min"] >= MIN_LENGTH) &
        (council["vid_length_min"] <= MAX_LENGTH)
    ].copy()
    print(f"After duration filter ({MIN_LENGTH}-{MAX_LENGTH} min): {len(council)} videos remain.")

    # Check per-city availability
    print("\nAvailable council meetings per city (after filtering):")
    city_counts = council.groupby("place_name").size()
    for city, count in city_counts.items():
        years = sorted(council[council["place_name"] == city]["year"].unique())
        print(f"  {city}: {count} meetings, years: {years}")

    # Cities with enough meetings
    eligible_cities = city_counts[city_counts >= 1].index.tolist()
    print(f"\nEligible cities ({len(eligible_cities)}): {eligible_cities}")

    # 3. Select meetings per paradigm
    p1_meetings = []  # Full annotation
    p2_meetings = []  # Beginning + random

    for city in sorted(eligible_cities):
        city_df = council[council["place_name"] == city].copy()

        # Paradigm 1: select P1_PER_CITY meetings
        n_p1 = min(P1_PER_CITY, len(city_df))
        p1_selection = select_diverse_years(city_df, n_p1)
        p1_meetings.append(p1_selection)

        # Paradigm 2: select P2_PER_CITY from REMAINING meetings
        remaining = city_df.drop(p1_selection.index)
        n_p2 = min(P2_PER_CITY, len(remaining))
        if n_p2 > 0:
            p2_selection = select_diverse_years(remaining, n_p2)
            p2_meetings.append(p2_selection)

    p1_df = pd.concat(p1_meetings, ignore_index=True) if p1_meetings else pd.DataFrame()
    p2_df = pd.concat(p2_meetings, ignore_index=True) if p2_meetings else pd.DataFrame()

    print(f"\nParadigm 1 (Full):      {len(p1_df)} meetings selected")
    print(f"Paradigm 2 (Beginning): {len(p2_df)} meetings selected")
    print(f"Total:                  {len(p1_df) + len(p2_df)} meetings\n")

    # 4. Build meeting_assignments rows
    assignment_rows = []
    video_counter = 1

    # --- Paradigm 1 meetings ---
    for _, row in p1_df.iterrows():
        vid_id = f"V{video_counter:02d}"
        video_counter += 1
        assignment_rows.append({
            "video_id": vid_id,
            "city": row["place_name"],
            "state": row["state_name"],
            "meeting_title": row["vid_title"],
            "meeting_date": row["meeting_date"],
            "youtube_url": row["youtube_url"],
            "video_length_min": round(row["vid_length_min"], 1),
            "annotation_type": "full",
            "watch_until": "end",
            "total_speakers_identified": "",
            "total_officials": "",
            "total_citizens": "",
            "total_staff": "",
            "video_quality_notes": "",
        })

    # --- Paradigm 2 meetings ---
    for _, row in p2_df.iterrows():
        vid_id = f"V{video_counter:02d}"
        video_counter += 1
        duration = row["vid_length_min"]

        # Beginning: first 15% of meeting
        beginning_end = duration * 0.15
        beginning_ts = minutes_to_mmss(beginning_end)

        # Random: 5 timestamps
        random_ts = generate_random_timestamps(duration)
        random_ts_str = "; ".join(random_ts)

        assignment_rows.append({
            "video_id": vid_id,
            "city": row["place_name"],
            "state": row["state_name"],
            "meeting_title": row["vid_title"],
            "meeting_date": row["meeting_date"],
            "youtube_url": row["youtube_url"],
            "video_length_min": round(duration, 1),
            "annotation_type": "beginning + random",
            "watch_until": f"beginning: {beginning_ts} | random: {random_ts_str}",
            "total_speakers_identified": "",
            "total_officials": "",
            "total_citizens": "",
            "total_staff": "",
            "video_quality_notes": "",
        })

    assignments_df = pd.DataFrame(assignment_rows)

    # 5. Build speaker_labels rows (20 per meeting)
    speaker_rows = []
    for _, arow in assignments_df.iterrows():
        for spk_num in range(1, 21):
            speaker_rows.append({
                "video_id": arow["video_id"],
                "city": arow["city"],
                "meeting_title": arow["meeting_title"],
                "youtube_url": arow["youtube_url"],
                "speaker_number": spk_num,
                "speaker_description": "",
                "role": "",
                "confidence": "",
                "first_seen_timestamp": "",
                "how_identified": "",
                "notes": "",
            })

    speakers_df = pd.DataFrame(speaker_rows)

    # 6. Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    assignments_path = os.path.join(OUTPUT_DIR, "meeting_assignments.csv")
    speakers_path = os.path.join(OUTPUT_DIR, "speaker_labels.csv")

    assignments_df.to_csv(assignments_path, index=False)
    speakers_df.to_csv(speakers_path, index=False)

    print(f"Saved: {assignments_path}")
    print(f"Saved: {speakers_path}")
    print(f"  meeting_assignments.csv: {len(assignments_df)} rows")
    print(f"  speaker_labels.csv:      {len(speakers_df)} rows")

    # 7. Summary
    print("\n" + "=" * 70)
    print("ANNOTATION BATCH 1 SUMMARY")
    print("=" * 70)

    print("\nMeetings by annotation type:")
    type_counts = assignments_df["annotation_type"].value_counts()
    for atype, count in type_counts.items():
        print(f"  {atype}: {count}")

    print("\nMeetings by city and annotation type:")
    city_type = assignments_df.groupby(["city", "annotation_type"]).size().unstack(fill_value=0)
    print(city_type.to_string())

    print("\nAnnotation time estimates:")
    full_meetings = assignments_df[assignments_df["annotation_type"] == "full"]
    beg_meetings = assignments_df[assignments_df["annotation_type"] == "beginning + random"]

    full_total_min = full_meetings["video_length_min"].sum()
    # Beginning: 15% of each video + ~2 min per random timestamp (5 timestamps)
    beg_watch_min = (beg_meetings["video_length_min"] * 0.15).sum()
    random_watch_min = len(beg_meetings) * N_RANDOM_TIMESTAMPS * 2  # ~2 min per jump

    print(f"  Full annotation watch time:        {full_total_min:.0f} min ({full_total_min/60:.1f} hr)")
    print(f"  Beginning segments watch time:      {beg_watch_min:.0f} min ({beg_watch_min/60:.1f} hr)")
    print(f"  Random timestamps watch time (est): {random_watch_min:.0f} min ({random_watch_min/60:.1f} hr)")
    total_watch = full_total_min + beg_watch_min + random_watch_min
    # Add ~50% overhead for annotation/note-taking
    total_with_overhead = total_watch * 1.5
    print(f"  ---")
    print(f"  Total estimated watch time:         {total_watch:.0f} min ({total_watch/60:.1f} hr)")
    print(f"  Total with annotation overhead:     {total_with_overhead:.0f} min ({total_with_overhead/60:.1f} hr)")

    print("\nDetailed meeting list:")
    print("-" * 130)
    print(f"  {'ID':<5s} {'City':<25s} {'Type':<22s} {'Length':>8s} {'Date':<12s} Title")
    print("-" * 130)
    for _, r in assignments_df.iterrows():
        title_short = r["meeting_title"][:55]
        print(f"  {r['video_id']:<5s} {r['city']:<25s} {r['annotation_type']:<22s} "
              f"{r['video_length_min']:6.1f}m  {str(r['meeting_date']):<12s} {title_short}")

    print("\n" + "=" * 70)
    print("Done! Files ready for RA distribution.")


if __name__ == "__main__":
    main()

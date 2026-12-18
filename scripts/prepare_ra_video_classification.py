"""
Prepare video classification feasibility task for RAs.

Selects a diverse sample of city council meeting videos from YouTube
for RAs to watch and attempt to classify speakers as officials vs citizens.

This is a feasibility study: can humans distinguish officials from citizens
by watching video recordings of council meetings?
"""

import csv
import random
from pathlib import Path

random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
VIDEOS_CSV = BASE_DIR / "data" / "rent_control_videos_to_scrape.csv"
OUTPUT_DIR = BASE_DIR / "output" / "ra_video_classification"


def load_videos():
    """Load all video metadata."""
    with open(VIDEOS_CSV) as f:
        reader = csv.DictReader(f)
        return list(reader)


def select_meetings(videos, target_per_city=2, total_target=10):
    """
    Select a diverse sample of city council meetings.
    Criteria:
    - Actual council meetings (not school boards, parking authorities, etc.)
    - 45-180 min length (long enough for public comment)
    - Spread across cities and years
    """
    # Filter to council meetings of reasonable length
    council_keywords = ["council meeting", "city council"]
    exclude_keywords = ["school", "parking", "housing authority", "board of education",
                        "planning board", "candidate forum", "reorganization",
                        "special council"]

    filtered = []
    for v in videos:
        title_lower = v["vid_title"].lower()
        try:
            length = float(v["vid_length_min"])
        except (ValueError, TypeError):
            continue

        # Must be a council meeting
        if not any(kw in title_lower for kw in council_keywords):
            continue
        # Exclude non-standard meetings
        if any(kw in title_lower for kw in exclude_keywords):
            continue
        # Reasonable length (45 min to 3 hours)
        if length < 45 or length > 180:
            continue

        filtered.append(v)

    print(f"Filtered to {len(filtered)} regular council meetings (45-180 min)")

    # Group by city
    from collections import defaultdict
    by_city = defaultdict(list)
    for v in filtered:
        by_city[v["place_name"]].append(v)

    # Select from each city
    selected = []
    cities_used = sorted(by_city.keys())
    print(f"Cities with eligible meetings: {cities_used}")

    for city in cities_used:
        city_meetings = by_city[city]
        # Prefer meetings from different years for diversity
        by_year = defaultdict(list)
        for m in city_meetings:
            by_year[m.get("year", "unknown")].append(m)

        city_selected = []
        years = sorted(by_year.keys())
        # Pick from different years
        for year in years:
            if len(city_selected) >= target_per_city:
                break
            pick = random.choice(by_year[year])
            city_selected.append(pick)

        selected.extend(city_selected[:target_per_city])

    # If we have too many, trim; if too few, that's fine
    if len(selected) > total_target:
        selected = random.sample(selected, total_target)

    random.shuffle(selected)
    return selected


def generate_classification_sheet(selected_meetings):
    """
    Generate the spreadsheet for RAs to fill in while watching videos.
    Each meeting gets multiple rows (one per speaker the RA identifies).
    We pre-fill the meeting info and leave speaker rows for RAs to add.
    """
    rows = []
    for i, meeting in enumerate(selected_meetings, 1):
        vid_len = float(meeting["vid_length_min"])
        # Pre-create rows for up to 15 speakers per meeting
        # RAs will fill in as many as they can identify
        for speaker_num in range(1, 16):
            rows.append({
                "video_id": f"V{i:02d}",
                "city": meeting["place_name"],
                "state": meeting["state_name"],
                "meeting_title": meeting["vid_title"],
                "meeting_date": meeting.get("meeting_date", ""),
                "youtube_url": meeting["youtube_url"],
                "video_length_min": f"{vid_len:.0f}",
                "speaker_number": speaker_num,
                # RA fills these in:
                "speaker_description": "",
                "classification": "",
                "confidence": "",
                "visual_cues_used": "",
                "timestamp_first_seen": "",
                "notes": "",
            })
    return rows


def generate_meeting_summary(selected_meetings):
    """Generate a summary sheet listing just the meetings to watch."""
    rows = []
    for i, meeting in enumerate(selected_meetings, 1):
        vid_len = float(meeting["vid_length_min"])
        rows.append({
            "video_id": f"V{i:02d}",
            "city": meeting["place_name"],
            "state": meeting["state_name"],
            "meeting_title": meeting["vid_title"],
            "meeting_date": meeting.get("meeting_date", ""),
            "youtube_url": meeting["youtube_url"],
            "video_length_min": f"{vid_len:.0f}",
            "watch_first_N_min": "60",
            "total_speakers_identified": "",
            "total_officials": "",
            "total_citizens": "",
            "difficulty_rating": "",
            "general_notes": "",
        })
    return rows


def write_csv(filepath, rows, fieldnames):
    """Write rows to CSV."""
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {filepath} ({len(rows)} rows)")


def main():
    print("=" * 60)
    print("PREPARING VIDEO CLASSIFICATION FEASIBILITY TASK FOR RAs")
    print("=" * 60)

    # Load all videos
    videos = load_videos()
    print(f"\nTotal videos in database: {len(videos)}")

    # Select diverse sample
    print("\n--- Selecting Meetings ---")
    selected = select_meetings(videos, target_per_city=2, total_target=10)
    print(f"\nSelected {len(selected)} meetings:")
    for i, m in enumerate(selected, 1):
        vid_len = float(m["vid_length_min"])
        print(f"  V{i:02d}: {m['place_name']} - {m['vid_title']} ({vid_len:.0f} min)")
        print(f"       {m['youtube_url']}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate spreadsheets
    print("\n--- Writing Output Files ---")

    # 1. Meeting summary (one row per meeting)
    summary = generate_meeting_summary(selected)
    summary_fields = [
        "video_id", "city", "state", "meeting_title", "meeting_date",
        "youtube_url", "video_length_min", "watch_first_N_min",
        "total_speakers_identified", "total_officials", "total_citizens",
        "difficulty_rating", "general_notes",
    ]
    write_csv(OUTPUT_DIR / "video_meeting_list.csv", summary, summary_fields)

    # 2. Speaker classification sheet (multiple rows per meeting for RAs to fill)
    classification = generate_classification_sheet(selected)
    class_fields = [
        "video_id", "city", "state", "meeting_title", "meeting_date",
        "youtube_url", "video_length_min", "speaker_number",
        "speaker_description", "classification", "confidence",
        "visual_cues_used", "timestamp_first_seen", "notes",
    ]
    write_csv(OUTPUT_DIR / "video_speaker_classification.csv", classification, class_fields)

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Meetings selected:  {len(selected)}")
    cities = set(m["place_name"] for m in selected)
    print(f"Cities represented: {len(cities)} ({', '.join(sorted(cities))})")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"\nFiles for RA:")
    print(f"  1. video_meeting_list.csv            - List of meetings to watch")
    print(f"  2. video_speaker_classification.csv   - Speaker classification form")


if __name__ == "__main__":
    main()

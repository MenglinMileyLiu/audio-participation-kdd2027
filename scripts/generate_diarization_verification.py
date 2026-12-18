#!/usr/bin/env python3
"""
Generate RA diarization verification package (Round 1).

Samples segment pairs from production city meetings for human verification
of pyannote speaker diarization accuracy. The task asks RAs to listen to
two clips and judge whether they are the same speaker or different speakers.

Design:
  - 3 meetings from different production cities (varied audio quality)
  - ~40 pairs per meeting (20 same-speaker, 20 different-speaker)
  - Balanced by speaker frequency (dominant vs brief speakers)
  - All 3 RAs label the same pairs (full overlap for IRR)

Output:
  output/RA_Diarization_Round1/
    ├── RA_DIARIZATION_VERIFICATION_GUIDE.md
    ├── RA2_diarization_verification.xlsx
    ├── RA3_diarization_verification.xlsx
    ├── RA1_diarization_verification.xlsx
    └── audio_clips/
        ├── pair_001_A.wav
        ├── pair_001_B.wav
        ├── pair_002_A.wav
        ...

Usage:
  python scripts/generate_diarization_verification.py
  python scripts/generate_diarization_verification.py --dry-run
"""

import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
CLIPS_BASE = PROJECT_ROOT / "output" / "production_clips"
DIAR_DIR = PROJECT_ROOT / "output" / "diarization"
SEED_BASE = 123
N_PAIRS_PER_MEETING = 40  # 20 same-speaker + 20 different-speaker
RA_NAMES = ["RA2", "RA3", "RA1"]

# Round configs: round -> (output_dir_suffix, seed, cities)
ROUND_CONFIGS = {
    1: (1, 123, ["Asbury_Park", "Brockton", "Inglewood"]),
    2: (2, 456, ["Jersey_City", "New_Brunswick"]),
    3: (3, 789, ["Asbury_Park", "Jersey_City", "Inglewood"]),
    4: (4, 1012, ["Brockton", "New_Brunswick", "Jersey_City"]),
}

# Defaults — overridden by --round
OUTPUT_DIR = None
SEED = None
TARGET_CITIES = None

# City directory mapping (diarization output uses abbreviated names)
CITY_DIAR_MAP = {
    "Asbury_Park": "Asbury",
    "Brockton": "Brockton",
    "Inglewood": "Inglewood",
    "Jersey_City": "Jersey",
    "New_Brunswick": "NB",
    "East_Palo_Alto": "East",
}

# Meeting exclusion patterns (same as annotation rounds)
EXCLUDE_PATTERNS = [
    "school committee", "board of education", "planning board",
    "zoning board", "zoning appeals", "parking authority",
    "housing authority", "finance committee", "ad hoc",
    "candidate forum", "reorganization", "work session",
    "workshop", "subcommittee", "cannabis control board",
    "board of governors", "board of health", "board of elections",
    "advisory board", "community schools", "public schools",
    "woodbridge", "old bridge", "township council",
    "rutgers", "middlesex", "piscataway",
    "redevelopment authority", "real estate committee",
]


# =============================================================================
# HELPERS
# =============================================================================

def is_valid_meeting(name):
    """Check meeting title against exclusion patterns."""
    lower = name.lower()
    return not any(pat in lower for pat in EXCLUDE_PATTERNS)


def select_meetings(manifest):
    """Select one meeting per target city with good characteristics."""
    rng = np.random.default_rng(SEED)
    selected = []

    for city in TARGET_CITIES:
        city_df = manifest[manifest['city'] == city]
        # Get meetings with enough speakers and segments
        meeting_stats = city_df.groupby('meeting').agg(
            n_speakers=('speaker_id', 'nunique'),
            n_segments=('segment_id', 'count'),
        ).reset_index()
        # Filter: >= 8 speakers, >= 30 segments, valid name
        good = meeting_stats[
            (meeting_stats['n_speakers'] >= 8) &
            (meeting_stats['n_segments'] >= 30) &
            (meeting_stats['meeting'].apply(is_valid_meeting))
        ]
        if len(good) == 0:
            print(f"  WARNING: No suitable meetings for {city}, relaxing criteria")
            good = meeting_stats[meeting_stats['n_speakers'] >= 5]

        # Pick one randomly
        chosen = good.sample(1, random_state=rng.integers(1e6))['meeting'].iloc[0]
        selected.append((city, chosen))
        print(f"  {city}: {chosen} ({good[good['meeting']==chosen]['n_speakers'].iloc[0]} speakers, "
              f"{good[good['meeting']==chosen]['n_segments'].iloc[0]} segments)")

    return selected


def sample_pairs(manifest, city, meeting, rng):
    """
    Sample N_PAIRS_PER_MEETING segment pairs from a meeting.

    Strategy:
      - 20 same-speaker pairs: pick 2 different segments from the same speaker
      - 20 different-speaker pairs: pick 1 segment from each of 2 different speakers
      - Balance across dominant/brief speakers
    """
    mdf = manifest[(manifest['city'] == city) & (manifest['meeting'] == meeting)].copy()

    # Get speaker stats
    speaker_segs = mdf.groupby('speaker_id').size().reset_index(name='n_segs')
    speakers_with_multiple = speaker_segs[speaker_segs['n_segs'] >= 2]['speaker_id'].tolist()
    all_speakers = speaker_segs['speaker_id'].tolist()

    n_same = N_PAIRS_PER_MEETING // 2
    n_diff = N_PAIRS_PER_MEETING // 2

    pairs = []

    # --- Same-speaker pairs ---
    # Sample speakers (with replacement if needed), then pick 2 segments each
    if len(speakers_with_multiple) < n_same:
        # Use all available, repeat if needed
        spk_pool = speakers_with_multiple * (n_same // len(speakers_with_multiple) + 1)
    else:
        spk_pool = speakers_with_multiple

    rng.shuffle(spk_pool)
    same_count = 0
    used_pairs = set()

    for spk in spk_pool:
        if same_count >= n_same:
            break
        segs = mdf[mdf['speaker_id'] == spk].sample(frac=1, random_state=rng.integers(1e6))
        if len(segs) < 2:
            continue
        # Pick 2 non-adjacent segments (different temporal positions)
        seg_a = segs.iloc[0]
        seg_b = segs.iloc[-1] if len(segs) > 2 else segs.iloc[1]
        pair_key = (seg_a['segment_id'], seg_b['segment_id'])
        if pair_key in used_pairs:
            continue
        used_pairs.add(pair_key)
        pairs.append({
            'pair_type': 'same_speaker',
            'true_answer': 'same',
            'speaker_a': spk,
            'speaker_b': spk,
            'seg_a_id': seg_a['segment_id'],
            'seg_b_id': seg_b['segment_id'],
            'clip_a': seg_a['audio_file'],
            'clip_b': seg_b['audio_file'],
            'clip_a_path': seg_a['audio_path'],
            'clip_b_path': seg_b['audio_path'],
            'start_a': seg_a['start_time'],
            'start_b': seg_b['start_time'],
        })
        same_count += 1

    # --- Different-speaker pairs ---
    diff_count = 0
    rng.shuffle(all_speakers)
    speaker_pairs_tried = set()

    for i in range(len(all_speakers)):
        if diff_count >= n_diff:
            break
        for j in range(i + 1, len(all_speakers)):
            if diff_count >= n_diff:
                break
            spk_a, spk_b = all_speakers[i], all_speakers[j]
            pair_key = tuple(sorted([spk_a, spk_b]))
            if pair_key in speaker_pairs_tried:
                continue
            speaker_pairs_tried.add(pair_key)

            segs_a = mdf[mdf['speaker_id'] == spk_a]
            segs_b = mdf[mdf['speaker_id'] == spk_b]
            if len(segs_a) == 0 or len(segs_b) == 0:
                continue

            seg_a = segs_a.sample(1, random_state=rng.integers(1e6)).iloc[0]
            seg_b = segs_b.sample(1, random_state=rng.integers(1e6)).iloc[0]

            pairs.append({
                'pair_type': 'different_speaker',
                'true_answer': 'different',
                'speaker_a': spk_a,
                'speaker_b': spk_b,
                'seg_a_id': seg_a['segment_id'],
                'seg_b_id': seg_b['segment_id'],
                'clip_a': seg_a['audio_file'],
                'clip_b': seg_b['audio_file'],
                'clip_a_path': seg_a['audio_path'],
                'clip_b_path': seg_b['audio_path'],
                'start_a': seg_a['start_time'],
                'start_b': seg_b['start_time'],
            })
            diff_count += 1

    # Shuffle so RAs don't know the pattern
    rng.shuffle(pairs)
    return pairs


def create_guide():
    """Generate the RA diarization verification guide."""
    return """# RA Diarization Verification Guide
**Project:** Measuring Citizen Participation in Local Government
**Task:** Speaker Diarization Accuracy Verification
**PI:** Prof. Menglin (Miley) Liu

---

## What You Are Doing

You will listen to **pairs of audio clips** from city council meetings and judge whether the two clips contain **the same speaker** or **different speakers**. This verifies the accuracy of our automatic speaker identification system.

---

## Setup

1. **Download your assignment file** (e.g., `RA2_diarization_verification.xlsx`)
2. **Download the `audio_clips/` folder** — keep it accessible on your computer
3. **Open your Excel file** in Excel or Google Sheets
4. **Use headphones** — this task requires careful listening to voice characteristics

---

## Your Excel File

The file has one sheet per meeting. Each row is a **pair of clips** to compare.

| Column | What it means |
|--------|---------------|
| `pair_id` | Pair number (e.g., pair_001) |
| `city` | Which city the meeting is from |
| `meeting` | Meeting name/date |
| `clip_A` | Filename of the first audio clip |
| `clip_B` | Filename of the second audio clip |
| `time_A` | When clip A occurs in the meeting (seconds from start) |
| `time_B` | When clip B occurs in the meeting (seconds from start) |
| **`judgment`** | **YOU FILL THIS IN** — `same` or `different` |
| **`confidence`** | **YOU FILL THIS IN** — `high`, `medium`, or `low` |
| **`notes`** | **YOU FILL THIS IN** (optional) |

---

## How to Judge

Listen to **Clip A** and then **Clip B**. Ask yourself:

> "Is this the same person speaking in both clips?"

### Cues to consider:
- **Voice pitch** — Is the fundamental pitch similar?
- **Speaking pace/rhythm** — Does the person speak at a similar speed?
- **Accent/dialect** — Are regional or ethnic speech patterns consistent?
- **Vocal quality** — Breathiness, nasality, resonance
- **Register/formality** — Similar level of formality?

### Important notes:
- The same person may sound slightly different at different points in a meeting (e.g., tired vs. energetic, reading vs. speaking freely)
- Background noise may differ between clips from the same meeting
- Focus on the **voice itself**, not the content of what is said
- Some clips may have brief overlapping speech from other people — focus on the **primary/loudest** speaker

---

## The Labels

| Label | When to use |
|-------|-------------|
| `same` | You believe both clips contain the same person speaking |
| `different` | You believe the clips contain two different people |
| `unclear` | You genuinely cannot tell (use sparingly) |

---

## Confidence Levels

| Level | Meaning |
|-------|---------|
| `high` | Very confident in your judgment |
| `medium` | Fairly confident but some uncertainty |
| `low` | Unsure; clips are ambiguous |

---

## Tips

- Listen to each clip **at least twice** before judging
- If one clip has overlapping voices, focus on the dominant/louder speaker
- Short clips (< 3 seconds) are harder — use `low` confidence if unsure
- You can replay clips as many times as needed
- It's okay to mark `unclear` — that's valuable information too

---

## Time Estimate

~120 pairs total across 3 meetings. At ~30 seconds per pair, this should take approximately **1–1.5 hours**.

---

## Questions?

Contact Prof. Liu if anything is unclear about the task.
"""


def create_excel(pairs_by_meeting, ra_name, output_dir):
    """Create an Excel workbook for one RA with all meeting pairs."""
    wb = Workbook()
    wb.remove(wb.active)

    # Instructions sheet
    ws_instr = wb.create_sheet("Instructions")
    ws_instr['A1'] = "DIARIZATION VERIFICATION TASK"
    ws_instr['A1'].font = Font(bold=True, size=14)
    ws_instr['A3'] = "Listen to each pair of audio clips and judge: SAME speaker or DIFFERENT speaker?"
    ws_instr['A5'] = "See RA_DIARIZATION_VERIFICATION_GUIDE.md for full instructions."
    ws_instr['A7'] = "Fill in the 'judgment' column with: same, different, or unclear"
    ws_instr['A8'] = "Fill in the 'confidence' column with: high, medium, or low"
    ws_instr['A9'] = "The 'notes' column is optional — use for any comments."
    ws_instr.column_dimensions['A'].width = 80

    for meeting_info, pairs in pairs_by_meeting:
        city, meeting = meeting_info
        # Sheet name (truncate to 31 chars for Excel limit)
        sheet_name = f"{city[:10]}_{meeting[:18]}"[:31]
        ws = wb.create_sheet(sheet_name)

        # Header row
        headers = ['pair_id', 'city', 'meeting', 'clip_A', 'clip_B',
                   'time_A_sec', 'time_B_sec', 'judgment', 'confidence', 'notes']
        header_font = Font(bold=True)
        header_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")

        for col_idx, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col_idx, value=header)
            cell.font = header_font
            cell.fill = header_fill

        # Data rows
        for row_idx, pair in enumerate(pairs, 2):
            ws.cell(row=row_idx, column=1, value=pair['pair_id'])
            ws.cell(row=row_idx, column=2, value=city)
            ws.cell(row=row_idx, column=3, value=meeting)
            ws.cell(row=row_idx, column=4, value=pair['clip_a_renamed'])
            ws.cell(row=row_idx, column=5, value=pair['clip_b_renamed'])
            ws.cell(row=row_idx, column=6, value=round(pair['start_a'], 1))
            ws.cell(row=row_idx, column=7, value=round(pair['start_b'], 1))
            # judgment, confidence, notes left blank for RA to fill

        # Add data validation for judgment column
        dv_judgment = DataValidation(type="list", formula1='"same,different,unclear"', allow_blank=True)
        dv_judgment.error = "Please enter: same, different, or unclear"
        ws.add_data_validation(dv_judgment)
        dv_judgment.add(f"H2:H{len(pairs)+1}")

        # Add data validation for confidence column
        dv_conf = DataValidation(type="list", formula1='"high,medium,low"', allow_blank=True)
        ws.add_data_validation(dv_conf)
        dv_conf.add(f"I2:I{len(pairs)+1}")

        # Column widths
        widths = [10, 14, 40, 30, 30, 10, 10, 12, 12, 30]
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w

    # Save
    out_path = output_dir / f"{ra_name}_diarization_verification.xlsx"
    wb.save(out_path)
    return out_path


def main():
    global OUTPUT_DIR, SEED, TARGET_CITIES

    parser = argparse.ArgumentParser(description="Generate diarization verification package")
    parser.add_argument("--round", type=int, default=1, help="Round number (1 or 2)")
    parser.add_argument("--dry-run", action="store_true", help="Preview without copying files")
    args = parser.parse_args()

    if args.round not in ROUND_CONFIGS:
        print(f"Unknown round {args.round}. Available: {list(ROUND_CONFIGS.keys())}")
        return

    round_num, SEED, TARGET_CITIES = ROUND_CONFIGS[args.round]
    OUTPUT_DIR = PROJECT_ROOT / "output" / f"RA_Diarization_Round{round_num}"
    rng = np.random.default_rng(SEED)

    print("=" * 65)
    print(f"DIARIZATION VERIFICATION — ROUND {round_num}")
    print("=" * 65)

    # Load manifest
    print("\nLoading manifest...")
    manifest = pd.read_csv(MANIFEST)
    print(f"  {len(manifest):,} segments across {manifest['meeting'].nunique()} meetings")

    # Select meetings
    print(f"\nSelecting meetings from {TARGET_CITIES}...")
    selected = select_meetings(manifest)

    # Sample pairs for each meeting
    print(f"\nSampling {N_PAIRS_PER_MEETING} pairs per meeting...")
    all_pairs_by_meeting = []
    total_pairs = 0
    clip_copy_list = []  # (src, dst) tuples

    for city, meeting in selected:
        pairs = sample_pairs(manifest, city, meeting, rng)
        print(f"  {city}: {len(pairs)} pairs ({sum(1 for p in pairs if p['true_answer']=='same')} same, "
              f"{sum(1 for p in pairs if p['true_answer']=='different')} diff)")

        # Rename clips for the package (pair_001_A.wav, pair_001_B.wav)
        meeting_short = city[:3].upper()
        for i, pair in enumerate(pairs):
            pair_id = f"{meeting_short}_pair_{i+1:03d}"
            pair['pair_id'] = pair_id
            pair['clip_a_renamed'] = f"{pair_id}_A.wav"
            pair['clip_b_renamed'] = f"{pair_id}_B.wav"

            # Source paths for copying
            src_a = CLIPS_BASE / city / "audio_clips" / pair['clip_a']
            src_b = CLIPS_BASE / city / "audio_clips" / pair['clip_b']
            clip_copy_list.append((src_a, pair['clip_a_renamed']))
            clip_copy_list.append((src_b, pair['clip_b_renamed']))

        all_pairs_by_meeting.append(((city, meeting), pairs))
        total_pairs += len(pairs)

    print(f"\n  Total: {total_pairs} pairs, {len(clip_copy_list)} audio clips to copy")

    if args.dry_run:
        print("\n[DRY RUN] Would generate:")
        print(f"  Output dir: {OUTPUT_DIR}")
        print(f"  3 RA Excel files")
        print(f"  {len(clip_copy_list)} audio clips")
        print(f"  1 guide markdown file")

        # Save answer key even in dry run
        print("\n  Answer key preview:")
        for (city, meeting), pairs in all_pairs_by_meeting:
            same = sum(1 for p in pairs if p['true_answer'] == 'same')
            diff = sum(1 for p in pairs if p['true_answer'] == 'different')
            print(f"    {city}: {same} same + {diff} different = {len(pairs)} pairs")
        return

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    clips_dir = OUTPUT_DIR / "audio_clips"
    clips_dir.mkdir(exist_ok=True)

    # Copy audio clips
    print(f"\nCopying audio clips to {clips_dir}...")
    copied = 0
    missing = 0
    for src_path, dst_name in clip_copy_list:
        dst_path = clips_dir / dst_name
        if src_path.exists():
            shutil.copy2(src_path, dst_path)
            copied += 1
        else:
            missing += 1
            if missing <= 5:
                print(f"  WARNING: missing {src_path}")
    print(f"  Copied: {copied}, Missing: {missing}")

    # Generate Excel files for each RA (all get same pairs)
    print(f"\nGenerating Excel files...")
    for ra_name in RA_NAMES:
        out_path = create_excel(all_pairs_by_meeting, ra_name, OUTPUT_DIR)
        print(f"  {out_path.name}")

    # Write guide
    guide_path = OUTPUT_DIR / "RA_DIARIZATION_VERIFICATION_GUIDE.md"
    guide_path.write_text(create_guide())
    print(f"  {guide_path.name}")

    # Save answer key (for PI use only, not distributed to RAs)
    answer_key = []
    for (city, meeting), pairs in all_pairs_by_meeting:
        for pair in pairs:
            answer_key.append({
                'pair_id': pair['pair_id'],
                'city': city,
                'meeting': meeting,
                'true_answer': pair['true_answer'],
                'speaker_a': pair['speaker_a'],
                'speaker_b': pair['speaker_b'],
                'clip_a': pair['clip_a_renamed'],
                'clip_b': pair['clip_b_renamed'],
                'original_clip_a': pair['clip_a'],
                'original_clip_b': pair['clip_b'],
                'start_a': pair['start_a'],
                'start_b': pair['start_b'],
            })
    ak_df = pd.DataFrame(answer_key)
    ak_path = OUTPUT_DIR / "ANSWER_KEY_DO_NOT_DISTRIBUTE.csv"
    ak_df.to_csv(ak_path, index=False)
    print(f"  {ak_path.name} (PI only)")

    # Summary
    print(f"\n{'='*65}")
    print(f"PACKAGE COMPLETE: {OUTPUT_DIR}")
    print(f"{'='*65}")
    print(f"  Meetings: {len(selected)}")
    print(f"  Pairs: {total_pairs} ({total_pairs//2} same + {total_pairs//2} different)")
    print(f"  Audio clips: {copied}")
    print(f"  RA files: {len(RA_NAMES)}")
    print(f"\n  Distribute to RAs:")
    for ra in RA_NAMES:
        print(f"    - {ra}_diarization_verification.xlsx")
    print(f"    - audio_clips/ folder")
    print(f"    - RA_DIARIZATION_VERIFICATION_GUIDE.md")


if __name__ == "__main__":
    main()

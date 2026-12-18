"""
Prepare diarization accuracy check data for RAs.

Generates two evaluation spreadsheets:
1. Speaker pairs (same + different speaker pairs shuffled together):
   - Same-speaker pairs: clips from the SAME speaker_id.
     RA verifies they sound like the same person.
     Detects MERGE errors (model grouped different people as one speaker).
   - Different-speaker pairs: clips from DIFFERENT speaker_ids.
     RA verifies they sound like different people.
     Detects SPLIT errors (model split one person into multiple speaker IDs).

2. Single clip quality check: individual clips for boundary assessment.
   RA checks if clip has clean start/end, single speaker, audible speech.

Uses existing labeled clips from Chino Round 2 (3 meetings).
"""

import csv
import random
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path

random.seed(42)

BASE_DIR = Path(__file__).resolve().parent.parent
GROUND_TRUTH = BASE_DIR / "output" / "samples_for_labeling" / "round2_chino_3meetings_IN_PROGRESS" / "GROUND_TRUTH_chino_round2.csv"
AUDIO_CLIPS_DIR = BASE_DIR / "output" / "samples_for_labeling" / "round2_chino_3meetings_IN_PROGRESS" / "audio_clips"
OUTPUT_DIR = BASE_DIR / "output" / "ra_diarization_check"


def load_ground_truth():
    """Load and deduplicate ground truth data."""
    with open(GROUND_TRUTH) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    seen = set()
    dedup = []
    for r in rows:
        key = (r["segment_id"], r["meeting"], r["speaker_id"])
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    return dedup


def group_by_meeting_speaker(rows):
    """Group clips by (meeting, speaker_id)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["meeting"], r["speaker_id"])].append(r)
    return groups


def generate_same_speaker_pairs(groups, max_pairs_per_speaker=2):
    """
    For each speaker with >= 2 clips, sample pairs of clips.
    RA verifies they sound like the same person.
    Detects MERGE errors: if RA says "different person", the model
    incorrectly merged two real people under one speaker_id.
    """
    pairs = []
    for (meeting, speaker_id), clips in sorted(groups.items()):
        if len(clips) < 2:
            continue
        all_pairs = list(combinations(clips, 2))
        sampled = random.sample(all_pairs, min(max_pairs_per_speaker, len(all_pairs)))
        for clip_a, clip_b in sampled:
            pairs.append({
                "pair_id": "",  # assigned later
                "pair_type": "same_speaker",
                "meeting": meeting,
                "speaker_id_A": speaker_id,
                "speaker_id_B": speaker_id,
                "segment_id_A": clip_a["segment_id"],
                "segment_id_B": clip_b["segment_id"],
                "audio_file_A": clip_a["audio_file"],
                "audio_file_B": clip_b["audio_file"],
                "start_time_A": clip_a["start_time"],
                "start_time_B": clip_b["start_time"],
                "duration_A": clip_a["duration_seconds"],
                "duration_B": clip_b["duration_seconds"],
                # RA fills these in:
                "same_person": "",
                "confidence": "",
                "boundary_quality_A": "",
                "boundary_quality_B": "",
                "notes": "",
            })
    random.shuffle(pairs)
    return pairs


def generate_different_speaker_pairs(groups, max_pairs_per_meeting=15):
    """
    For each meeting, sample pairs of clips from DIFFERENT speakers.
    RA verifies they sound like different people.
    Detects SPLIT errors: if RA says "same person", the model
    incorrectly split one real person into multiple speaker_ids.
    """
    pairs = []
    meetings = defaultdict(list)
    for (meeting, speaker_id), clips in groups.items():
        meetings[meeting].append((speaker_id, clips))

    for meeting, speakers in sorted(meetings.items()):
        if len(speakers) < 2:
            continue
        speaker_pairs = list(combinations(speakers, 2))
        sampled_speaker_pairs = random.sample(
            speaker_pairs, min(max_pairs_per_meeting, len(speaker_pairs))
        )
        for (spk_a, clips_a), (spk_b, clips_b) in sampled_speaker_pairs:
            clip_a = random.choice(clips_a)
            clip_b = random.choice(clips_b)
            pairs.append({
                "pair_id": "",  # assigned later
                "pair_type": "different_speaker",
                "meeting": meeting,
                "speaker_id_A": spk_a,
                "speaker_id_B": spk_b,
                "segment_id_A": clip_a["segment_id"],
                "segment_id_B": clip_b["segment_id"],
                "audio_file_A": clip_a["audio_file"],
                "audio_file_B": clip_b["audio_file"],
                "start_time_A": clip_a["start_time"],
                "start_time_B": clip_b["start_time"],
                "duration_A": clip_a["duration_seconds"],
                "duration_B": clip_b["duration_seconds"],
                # RA fills these in:
                "same_person": "",
                "confidence": "",
                "boundary_quality_A": "",
                "boundary_quality_B": "",
                "notes": "",
            })
    random.shuffle(pairs)
    return pairs


def generate_single_clip_quality_check(groups, clips_per_speaker=1):
    """
    Sample individual clips for boundary quality assessment.
    RA checks whether the clip contains a single speaker with clean boundaries.
    """
    checks = []
    for (meeting, speaker_id), clips in sorted(groups.items()):
        sampled = random.sample(clips, min(clips_per_speaker, len(clips)))
        for clip in sampled:
            checks.append({
                "check_id": "",  # assigned later
                "meeting": meeting,
                "speaker_id": speaker_id,
                "segment_id": clip["segment_id"],
                "audio_file": clip["audio_file"],
                "start_time": clip["start_time"],
                "end_time": clip["end_time"],
                "duration_seconds": clip["duration_seconds"],
                # RA fills these in:
                "single_speaker": "",
                "boundary_quality": "",
                "speech_audible": "",
                "notes": "",
            })
    random.shuffle(checks)
    return checks


def write_csv(filepath, rows, fieldnames):
    """Write rows to CSV."""
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {filepath} ({len(rows)} rows)")


def main():
    print("=" * 60)
    print("PREPARING DIARIZATION ACCURACY CHECK FOR RAs")
    print("=" * 60)

    # Load data
    rows = load_ground_truth()
    print(f"\nLoaded {len(rows)} unique labeled segments")

    groups = group_by_meeting_speaker(rows)
    print(f"Grouped into {len(groups)} (meeting, speaker) combinations")

    # Verify audio clips exist
    existing_clips = set(os.listdir(AUDIO_CLIPS_DIR))
    found = sum(1 for r in rows if r["audio_file"] in existing_clips)
    print(f"Audio clips found: {found}/{len(rows)}")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Same-speaker pairs (detects merge errors)
    print("\n--- Same-Speaker Pairs (detects MERGE errors) ---")
    same_pairs = generate_same_speaker_pairs(groups, max_pairs_per_speaker=2)
    print(f"Generated {len(same_pairs)} same-speaker pairs")

    # 2. Different-speaker pairs (detects split errors)
    print("\n--- Different-Speaker Pairs (detects SPLIT errors) ---")
    diff_pairs = generate_different_speaker_pairs(groups, max_pairs_per_meeting=15)
    print(f"Generated {len(diff_pairs)} different-speaker pairs")

    # 3. Single clip quality check
    print("\n--- Single Clip Quality Checks ---")
    quality_checks = generate_single_clip_quality_check(groups, clips_per_speaker=1)
    print(f"Generated {len(quality_checks)} quality checks")

    # Combine and shuffle all pairs (hide pair_type from RA to reduce bias)
    all_pairs = same_pairs + diff_pairs
    random.shuffle(all_pairs)
    # Assign sequential pair IDs
    for i, pair in enumerate(all_pairs, 1):
        pair["pair_id"] = f"P{i:03d}"
    for i, check in enumerate(quality_checks, 1):
        check["check_id"] = f"Q{i:03d}"

    # Write outputs
    print("\n--- Writing Output Files ---")

    pair_fields = [
        "pair_id", "pair_type", "meeting",
        "speaker_id_A", "speaker_id_B",
        "segment_id_A", "segment_id_B",
        "audio_file_A", "audio_file_B",
        "start_time_A", "start_time_B",
        "duration_A", "duration_B",
        "same_person", "confidence",
        "boundary_quality_A", "boundary_quality_B", "notes",
    ]
    write_csv(OUTPUT_DIR / "diarization_speaker_pairs.csv", all_pairs, pair_fields)

    # Also write a version WITHOUT pair_type column for the RA
    # (so they don't know the expected answer)
    blind_fields = [
        "pair_id", "meeting",
        "speaker_id_A", "speaker_id_B",
        "segment_id_A", "segment_id_B",
        "audio_file_A", "audio_file_B",
        "start_time_A", "start_time_B",
        "duration_A", "duration_B",
        "same_person", "confidence",
        "boundary_quality_A", "boundary_quality_B", "notes",
    ]
    blind_pairs = [{k: p[k] for k in blind_fields} for p in all_pairs]
    write_csv(OUTPUT_DIR / "diarization_speaker_pairs_RA_VERSION.csv", blind_pairs, blind_fields)

    quality_fields = [
        "check_id", "meeting", "speaker_id", "segment_id", "audio_file",
        "start_time", "end_time", "duration_seconds",
        "single_speaker", "boundary_quality", "speech_audible", "notes",
    ]
    write_csv(OUTPUT_DIR / "diarization_clip_quality.csv", quality_checks, quality_fields)

    # Write answer key (for PI to score later)
    answer_key = []
    for p in all_pairs:
        expected = "yes" if p["pair_type"] == "same_speaker" else "no"
        answer_key.append({
            "pair_id": p["pair_id"],
            "pair_type": p["pair_type"],
            "expected_same_person": expected,
            "meeting": p["meeting"],
            "speaker_id_A": p["speaker_id_A"],
            "speaker_id_B": p["speaker_id_B"],
        })
    answer_fields = ["pair_id", "pair_type", "expected_same_person", "meeting", "speaker_id_A", "speaker_id_B"]
    write_csv(OUTPUT_DIR / "diarization_answer_key_DO_NOT_SHARE.csv", answer_key, answer_fields)

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    print(f"Same-speaker pairs (detect merge errors):    {len(same_pairs)}")
    print(f"Different-speaker pairs (detect split errors): {len(diff_pairs)}")
    print(f"Total pairs to evaluate:                     {len(all_pairs)}")
    print(f"Clip quality checks:                         {len(quality_checks)}")
    print(f"\nOutput directory: {OUTPUT_DIR}")
    print(f"Audio clips directory: {AUDIO_CLIPS_DIR}")
    print(f"\nFiles for RA (share these):")
    print(f"  1. diarization_speaker_pairs_RA_VERSION.csv  (no pair_type column)")
    print(f"  2. diarization_clip_quality.csv")
    print(f"\nFiles for PI only (do NOT share with RA):")
    print(f"  3. diarization_speaker_pairs.csv             (includes pair_type)")
    print(f"  4. diarization_answer_key_DO_NOT_SHARE.csv   (expected answers)")


if __name__ == "__main__":
    main()

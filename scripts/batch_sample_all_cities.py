#!/usr/bin/env python3
"""
Production Batch Sampling: All 7 Cities
========================================

Loops over every diarization features CSV, runs weighted sampling per meeting,
and extracts audio clips from Dropbox to a local output directory.

Output structure:
  output/production_clips/{city}/audio_clips/*.wav
  output/production_clips/{city}/manifest.csv        ← per-city manifest
  output/production_clips/ALL_CITIES_MANIFEST.csv    ← combined manifest

The combined manifest is the direct input to the production classifier.

Usage:
  python scripts/batch_sample_all_cities.py                  # all cities
  python scripts/batch_sample_all_cities.py --city Brockton  # one city
  python scripts/batch_sample_all_cities.py --dry-run        # no audio extracted
  python scripts/batch_sample_all_cities.py --resume         # skip already-done meetings
"""

import argparse
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import subprocess

import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# PATHS & CONFIG
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DROPBOX_BASE = Path("/Users/menglinliu/Library/CloudStorage/Dropbox/Local_Audio/rent_control_cities")
OUTPUT_BASE  = PROJECT_ROOT / "output" / "production_clips"

# Map city label → (diarization subfolder, Dropbox subfolder)
CITY_CONFIG = {
    "Brockton":      ("Brockton",  "Brockton_city"),
    "Asbury_Park":   ("Asbury",    "Asbury_Park_city"),
    "Jersey_City":   ("Jersey",    "Jersey_City_city"),
    "New_Brunswick": ("NB",        "New_Brunswick_city"),
    "Inglewood":     ("Inglewood", "Inglewood_city"),
    "East_Palo_Alto":("East",      "East_Palo_Alto_city"),
    # Oakland excluded: all 9 scraped files are Michigan content (scraping error),
    # not Oakland CA city council meetings.
}

MAX_SECONDS_PER_SPEAKER = 30
MIN_SEGMENT_DURATION    = 2.0   # seconds — drop very short segments
CONTEXT_SECONDS         = 2.0   # seconds of audio padding before/after clip
AUDIO_SAMPLE_RATE       = 16000  # output WAV sample rate (ffmpeg resamples)
RANDOM_SEED             = 42

# Create output dir before logging setup (log file lives there)
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUT_BASE / "batch_sampling.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# =============================================================================
# HELPERS
# =============================================================================

def parse_date_from_stem(stem: str) -> str:
    """
    Try to extract an ISO date (YYYY-MM-DD) from a meeting filename stem.
    Returns 'UNKNOWN' if no date found.

    Handles patterns like:
      "1st Quarterly Councilor-At-Large Meeting 2-12-20"
      "2019 02 14 Jersey City Municipal Council Meeting February 14, 2019"
      "01-04-2022 Inglewood City Council Meeting"
      "Albany City Council - Feb. 3, 2020"
      "Asbury Park Board of Education - Dec. 21, 2019"
    """
    # Pattern 1: "Month D(D), YYYY"  e.g. "February 14, 2019" / "Feb. 3, 2020"
    m = re.search(r'(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|'
                  r'Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|'
                  r'Dec(?:ember)?)[.]?\s+(\d{1,2}),?\s+(\d{4})', stem, re.IGNORECASE)
    if m:
        try:
            dt = datetime.strptime(f"{m.group(1).rstrip('.')} {m.group(2)} {m.group(3)}",
                                   "%B %d %Y")
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            try:
                dt = datetime.strptime(f"{m.group(1).rstrip('.')} {m.group(2)} {m.group(3)}",
                                       "%b %d %Y")
                return dt.strftime("%Y-%m-%d")
            except ValueError:
                pass

    # Pattern 2: MM-DD-YY or MM-DD-YYYY  e.g. "2-12-20" or "01-04-2022"
    m = re.search(r'\b(\d{1,2})-(\d{1,2})-(\d{2,4})\b', stem)
    if m:
        month, day, year = m.group(1), m.group(2), m.group(3)
        if len(year) == 2:
            year = "20" + year
        try:
            dt = datetime.strptime(f"{month}/{day}/{year}", "%m/%d/%Y")
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            pass

    # Pattern 3: YYYY MM DD  e.g. "2019 02 14"
    m = re.search(r'\b(20\d{2})\s+(\d{2})\s+(\d{2})\b', stem)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"

    return "UNKNOWN"


def weighted_sample(df: pd.DataFrame, max_sec: float, min_dur: float, seed: int) -> pd.DataFrame:
    """
    For each speaker: keep all segments if total ≤ max_sec,
    otherwise randomly sample until we reach max_sec.
    Returns a filtered DataFrame of selected segments.
    """
    np.random.seed(seed)
    df = df[df["duration_seconds"] >= min_dur].copy()
    parts = []
    for speaker_id, grp in df.groupby("speaker_id"):
        total = grp["duration_seconds"].sum()
        if total <= max_sec:
            parts.append(grp)
        else:
            shuffled = grp.sample(frac=1, random_state=seed)
            cum, keep = 0.0, []
            for idx, row in shuffled.iterrows():
                if cum >= max_sec:
                    break
                keep.append(idx)
                cum += row["duration_seconds"]
            parts.append(df.loc[keep])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def extract_clips(audio_path: Path, samples: pd.DataFrame,
                  clips_dir: Path, city: str, iso_date: str,
                  context_sec: float, sr: int) -> pd.DataFrame:
    """
    Use ffmpeg to cut one WAV clip per selected segment directly from the source
    MP3, seeking to the timestamp without decoding the whole file first.
    Much faster than loading the full audio into memory with librosa.

    Adds 'audio_file' and 'audio_path' (relative from PROJECT_ROOT) columns.
    """
    clips_dir = clips_dir.resolve()
    clips_dir.mkdir(parents=True, exist_ok=True)

    clip_filenames = []
    clip_relpaths  = []

    for _, row in tqdm(samples.iterrows(), total=len(samples), leave=False,
                       desc="      clips"):
        t0       = max(0.0, row["start_time"] - context_sec)
        duration = (row["end_time"] + context_sec) - t0

        fname = f"{city}_{iso_date}_seg_{int(row['segment_id']):04d}_{row['speaker_id']}.wav"
        fpath = clips_dir / fname

        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{t0:.3f}",          # seek before input (fast)
            "-i", str(audio_path),
            "-t", f"{duration:.3f}",
            "-ar", str(sr),              # resample to 16 kHz
            "-ac", "1",                  # mono
            "-loglevel", "error",
            str(fpath),
        ]
        try:
            subprocess.run(cmd, check=True, timeout=300)
        except Exception as e:
            log.warning(f"      ffmpeg failed for seg {int(row['segment_id'])}: {e}")
            clip_filenames.append("")
            clip_relpaths.append("")
            continue

        clip_filenames.append(fname)
        clip_relpaths.append(str(fpath.relative_to(PROJECT_ROOT)))

    samples = samples.copy()
    samples["audio_file"] = clip_filenames
    samples["audio_path"] = clip_relpaths
    return samples


# =============================================================================
# MAIN PER-CITY LOOP
# =============================================================================

def process_city(city_label: str, diар_subdir: str, audio_subdir: str,
                 dry_run: bool, resume: bool) -> list[dict]:
    """
    Process all meetings for one city.
    Returns a list of manifest row dicts.
    """
    diар_dir   = PROJECT_ROOT / "output" / "diarization" / diар_subdir
    audio_dir  = DROPBOX_BASE / audio_subdir
    clips_root = OUTPUT_BASE / city_label / "audio_clips"
    manifest_path = OUTPUT_BASE / city_label / "manifest.csv"

    feature_files = sorted(diар_dir.glob("*_pyannote_features.csv"))
    log.info(f"\n{'='*60}")
    log.info(f"CITY: {city_label}  ({len(feature_files)} meetings)")
    log.info(f"  diarization : {diар_dir}")
    log.info(f"  audio       : {audio_dir}")
    log.info(f"  clips out   : {clips_root}")

    # Load existing manifest for resume mode
    done_meetings: set[str] = set()
    if resume and manifest_path.exists():
        existing = pd.read_csv(manifest_path)
        done_meetings = set(existing["meeting"].unique())
        log.info(f"  Resume: {len(done_meetings)} meetings already done, skipping.")

    all_rows: list[dict] = []
    n_skipped = n_ok = n_err = 0

    for feat_file in tqdm(feature_files, desc=city_label):
        stem = feat_file.stem.replace("_pyannote_features", "")

        if resume and stem in done_meetings:
            n_skipped += 1
            continue

        iso_date  = parse_date_from_stem(stem)
        audio_path = audio_dir / (stem + ".mp3")

        if not audio_path.exists():
            log.warning(f"  [MISS] audio not found: {audio_path.name}")
            n_err += 1
            continue

        # ------------------------------------------------------------------
        # Load diarization features
        # ------------------------------------------------------------------
        try:
            df = pd.read_csv(feat_file)
        except Exception as e:
            log.error(f"  [ERR] could not read {feat_file.name}: {e}")
            n_err += 1
            continue

        if df.empty or "speaker_id" not in df.columns:
            log.warning(f"  [SKIP] empty or malformed: {feat_file.name}")
            n_err += 1
            continue

        # ------------------------------------------------------------------
        # Weighted sampling
        # ------------------------------------------------------------------
        samples = weighted_sample(df, MAX_SECONDS_PER_SPEAKER,
                                  MIN_SEGMENT_DURATION, RANDOM_SEED)
        if samples.empty:
            log.warning(f"  [SKIP] no segments after sampling: {stem}")
            n_err += 1
            continue

        n_speakers = samples["speaker_id"].nunique()
        n_segs     = len(samples)

        if dry_run:
            log.info(f"  [DRY] {stem[:60]}  →  {n_speakers} speakers, {n_segs} segments")
            # Still record metadata rows, just no audio files
            for _, row in samples.iterrows():
                all_rows.append({
                    "city":         city_label,
                    "meeting":      stem,
                    "iso_date":     iso_date,
                    "segment_id":   int(row["segment_id"]),
                    "speaker_id":   row["speaker_id"],
                    "start_time":   row["start_time"],
                    "end_time":     row["end_time"],
                    "duration_seconds": row["duration_seconds"],
                    "audio_file":   "DRY_RUN",
                    "audio_path":   "DRY_RUN",
                })
            n_ok += 1
            continue

        # ------------------------------------------------------------------
        # Extract audio clips
        # ------------------------------------------------------------------
        clips_dir = clips_root  # flat per-city directory
        samples = extract_clips(audio_path, samples, clips_dir,
                                city_label, iso_date,
                                CONTEXT_SECONDS, AUDIO_SAMPLE_RATE)

        if "audio_path" not in samples.columns:
            log.error(f"  [ERR] clip extraction failed for {stem}")
            n_err += 1
            continue

        meeting_rows = []
        for _, row in samples.iterrows():
            meeting_rows.append({
                "city":         city_label,
                "meeting":      stem,
                "iso_date":     iso_date,
                "segment_id":   int(row["segment_id"]),
                "speaker_id":   row["speaker_id"],
                "start_time":   row["start_time"],
                "end_time":     row["end_time"],
                "duration_seconds": row["duration_seconds"],
                "audio_file":   row.get("audio_file", ""),
                "audio_path":   row.get("audio_path", ""),
            })
        all_rows.extend(meeting_rows)

        # Incremental manifest save after each meeting (enables --resume on crash)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        meeting_df = pd.DataFrame(meeting_rows)
        if manifest_path.exists():
            existing = pd.read_csv(manifest_path)
            meeting_df = pd.concat([existing, meeting_df], ignore_index=True)
        meeting_df.to_csv(manifest_path, index=False)

        log.info(f"  [OK] {stem[:60]}  →  {n_speakers} spk, {n_segs} clips")
        n_ok += 1

    log.info(f"\n  {city_label} summary: {n_ok} done, {n_skipped} skipped, {n_err} errors")
    log.info(f"  Manifest saved: {manifest_path}  ({len(all_rows)} new rows)")

    return all_rows


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Production weighted sampling for all cities")
    parser.add_argument("--city",    type=str, default=None,
                        help="Process only this city (e.g. Brockton). Default: all.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without extracting audio.")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip meetings already present in the city manifest.")
    args = parser.parse_args()

    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    cities = (
        {args.city: CITY_CONFIG[args.city]}
        if args.city and args.city in CITY_CONFIG
        else CITY_CONFIG
    )
    if args.city and args.city not in CITY_CONFIG:
        log.error(f"Unknown city '{args.city}'. Valid: {list(CITY_CONFIG.keys())}")
        sys.exit(1)

    log.info("=" * 60)
    log.info("PRODUCTION BATCH SAMPLING")
    log.info(f"Cities     : {list(cities.keys())}")
    log.info(f"Dry run    : {args.dry_run}")
    log.info(f"Resume     : {args.resume}")
    log.info(f"Output     : {OUTPUT_BASE}")
    log.info("=" * 60)

    all_rows = []
    for city_label, (diar_sub, audio_sub) in cities.items():
        rows = process_city(city_label, diar_sub, audio_sub,
                            dry_run=args.dry_run, resume=args.resume)
        all_rows.extend(rows)

    # Save combined manifest
    if all_rows:
        combined_path = OUTPUT_BASE / "ALL_CITIES_MANIFEST.csv"
        combined = pd.DataFrame(all_rows)

        # If resuming, merge with existing combined manifest
        if args.resume and combined_path.exists():
            existing = pd.read_csv(combined_path)
            combined = pd.concat([existing, combined], ignore_index=True)
            combined = combined.drop_duplicates(subset=["city", "meeting", "segment_id", "speaker_id"])

        combined.to_csv(combined_path, index=False)
        log.info(f"\nAll-cities manifest: {combined_path}")
        log.info(f"Total rows: {len(combined)}")
        log.info(f"Cities: {combined['city'].value_counts().to_dict()}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()

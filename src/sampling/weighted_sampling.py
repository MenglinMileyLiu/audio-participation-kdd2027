"""
Weighted Sampling for Ground Truth Creation
============================================

Implements the weighted sampling strategy:
- Sample 30 seconds per speaker (without replacement)
- Prevents bias toward verbose speakers
- Creates balanced training data for classifier

This generates audio samples for RAs to manually label.

Usage:
    python 04_weighted_sampling.py
"""

import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import re


def parse_meeting_info(audio_filename):
    """
    Parse meeting information from audio filename.

    Examples:
        "City of Chino Council Meeting - November 17, 2020.mp3"
        → ("Chino", "2020-11-17")

        "Albany City Council - Feb. 3, 2020.mp3"
        → ("Albany", "2020-02-03")

    Returns:
        tuple: (city_name, iso_date_string)
    """
    filename = Path(audio_filename).stem  # Remove extension

    # Try to extract city name - look for patterns
    if "Chino" in filename:
        city = "Chino"
    elif "Albany" in filename:
        city = "Albany"
    else:
        # Generic extraction - take first word after "City of" or before "City Council"
        city_match = re.search(r'(?:City of )?(\w+)', filename)
        city = city_match.group(1) if city_match else "Unknown"

    # Extract date - look for common date patterns
    # Pattern 1: "Month DD, YYYY" (e.g., "November 17, 2020")
    date_match = re.search(r'(\w+)\s+(\d{1,2}),?\s+(\d{4})', filename)
    if date_match:
        month_str, day_str, year_str = date_match.groups()
        # Parse using datetime
        try:
            date_obj = datetime.strptime(f"{month_str} {day_str} {year_str}", "%B %d %Y")
            iso_date = date_obj.strftime("%Y-%m-%d")
        except ValueError:
            # Try abbreviated month name
            try:
                date_obj = datetime.strptime(f"{month_str} {day_str} {year_str}", "%b %d %Y")
                iso_date = date_obj.strftime("%Y-%m-%d")
            except:
                iso_date = "UNKNOWN"
    else:
        iso_date = "UNKNOWN"

    return city, iso_date


def load_diarization_results(features_file):
    """
    Load speaker diarization results.
    """
    print(f"Loading: {features_file.name}")
    df = pd.read_csv(features_file)
    print(f"  {len(df)} segments from {df['speaker_id'].nunique()} speakers")
    return df


def calculate_speaking_time_per_speaker(df):
    """
    Calculate total speaking time for each speaker.
    """
    speaker_stats = df.groupby('speaker_id').agg({
        'duration_seconds': ['sum', 'count'],
        'start_time': 'min',
        'end_time': 'max'
    }).reset_index()

    speaker_stats.columns = ['speaker_id', 'total_duration', 'num_segments', 'first_appearance', 'last_appearance']

    return speaker_stats


def weighted_sampling(df, max_seconds_per_speaker=30, min_segment_duration=2.0, seed=42):
    """
    Weighted sampling: sample up to max_seconds_per_speaker from each speaker.

    Strategy:
    - If speaker talks < max_seconds total → sample all segments
    - If speaker talks > max_seconds total → randomly sample segments until we reach max_seconds
    - Sample WITHOUT replacement

    Args:
        df: DataFrame with speaker segments
        max_seconds_per_speaker: Maximum seconds to sample per speaker
        min_segment_duration: Minimum segment duration to include
        seed: Random seed for reproducibility

    Returns:
        DataFrame of selected samples
    """
    print("\n" + "=" * 80)
    print("WEIGHTED SAMPLING")
    print("=" * 80)
    print(f"Max seconds per speaker: {max_seconds_per_speaker}")
    print(f"Min segment duration: {min_segment_duration}s")

    np.random.seed(seed)

    # Filter out very short segments
    df_filtered = df[df['duration_seconds'] >= min_segment_duration].copy()
    print(f"\nFiltered to {len(df_filtered)} segments (≥{min_segment_duration}s)")

    # Group by speaker
    samples = []

    for speaker_id, speaker_df in df_filtered.groupby('speaker_id'):
        total_duration = speaker_df['duration_seconds'].sum()

        print(f"\n{speaker_id}:")
        print(f"  Total speaking time: {total_duration:.1f}s ({total_duration/60:.2f} min)")
        print(f"  Total segments: {len(speaker_df)}")

        if total_duration <= max_seconds_per_speaker:
            # Sample all segments
            selected = speaker_df.copy()
            print(f"  → Sampling ALL segments ({total_duration:.1f}s)")

        else:
            # Randomly sample segments until we reach max_seconds_per_speaker
            shuffled = speaker_df.sample(frac=1, random_state=seed).copy()
            cumulative_duration = 0
            selected_indices = []

            for idx, row in shuffled.iterrows():
                if cumulative_duration >= max_seconds_per_speaker:
                    break
                selected_indices.append(idx)
                cumulative_duration += row['duration_seconds']

            selected = df_filtered.loc[selected_indices].copy()
            print(f"  → Sampled {len(selected)} segments ({selected['duration_seconds'].sum():.1f}s)")

        # Add sample metadata
        selected['sampled_for_labeling'] = True
        selected['sample_strategy'] = 'all' if total_duration <= max_seconds_per_speaker else 'random'
        samples.append(selected)

    # Combine all samples
    samples_df = pd.concat(samples, ignore_index=True)

    print("\n" + "=" * 80)
    print("SAMPLING SUMMARY")
    print("=" * 80)
    print(f"Total speakers: {samples_df['speaker_id'].nunique()}")
    print(f"Total segments sampled: {len(samples_df)}")
    print(f"Total duration: {samples_df['duration_seconds'].sum():.1f}s ({samples_df['duration_seconds'].sum()/60:.2f} min)")
    print(f"\nAverage per speaker: {samples_df['duration_seconds'].sum() / samples_df['speaker_id'].nunique():.1f}s")

    return samples_df


def stratify_samples(samples_df, target_officials=50, target_citizens=50):
    """
    Stratify samples for balanced labeling.

    Strategy:
    - Assume first ~5 speakers are likely officials (council members, mayor, staff)
    - Assume remaining speakers are likely citizens
    - Sample more evenly across these groups

    This is a heuristic - RAs will provide ground truth labels.
    """
    print("\n" + "=" * 80)
    print("STRATIFIED SAMPLING (HEURISTIC)")
    print("=" * 80)

    # Sort speakers by total speaking time
    speaker_order = samples_df.groupby('speaker_id')['duration_seconds'].sum().sort_values(ascending=False)

    # Heuristic: top 5 speakers by time are likely officials
    likely_officials = speaker_order.head(5).index.tolist()
    likely_citizens = speaker_order.iloc[5:].index.tolist()

    print(f"\nLikely officials (top 5 by speaking time): {likely_officials}")
    print(f"Likely citizens (remaining): {likely_citizens}")

    # Sample from each group
    officials_samples = samples_df[samples_df['speaker_id'].isin(likely_officials)]
    citizens_samples = samples_df[samples_df['speaker_id'].isin(likely_citizens)]

    print(f"\nOfficial samples available: {len(officials_samples)} segments")
    print(f"Citizen samples available: {len(citizens_samples)} segments")

    # For now, just mark the categories - RAs will label properly
    samples_df['likely_role'] = 'unknown'
    samples_df.loc[samples_df['speaker_id'].isin(likely_officials), 'likely_role'] = 'likely_official'
    samples_df.loc[samples_df['speaker_id'].isin(likely_citizens), 'likely_role'] = 'likely_citizen'

    return samples_df


def export_audio_samples(audio_path, samples_df, output_dir, context_seconds=5.0):
    """
    Extract and save audio clips for each sample.

    This allows RAs to listen to samples for labeling.

    Args:
        audio_path: Path to audio file
        samples_df: DataFrame with sample metadata
        output_dir: Directory to save audio clips
        context_seconds: Seconds of context to add before/after each segment (default: 5.0)
    """
    print("\n" + "=" * 80)
    print("EXPORTING AUDIO SAMPLES")
    print("=" * 80)
    print(f"Adding {context_seconds} seconds of context before/after each segment")
    print(f"Total context added: {context_seconds * 2} seconds per clip")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse meeting info for standardized naming
    city, iso_date = parse_meeting_info(audio_path)
    print(f"Parsed meeting info: {city} on {iso_date}")

    # Load full audio
    print(f"\nLoading audio: {audio_path}")
    audio, sr = librosa.load(audio_path, sr=16000)
    audio_duration = len(audio) / sr

    print(f"Exporting {len(samples_df)} audio clips...")

    for idx, row in tqdm(samples_df.iterrows(), total=len(samples_df)):
        # Extract segment with context
        # Add context_seconds before and after, but don't go beyond audio boundaries
        start_time_with_context = max(0, row['start_time'] - context_seconds)
        end_time_with_context = min(audio_duration, row['end_time'] + context_seconds)

        start_sample = int(start_time_with_context * sr)
        end_sample = int(end_time_with_context * sr)
        segment_audio = audio[start_sample:end_sample]

        # Create standardized filename: {City}_{YYYY-MM-DD}_seg_{segment_id}_{speaker_id}.wav
        filename = f"{city}_{iso_date}_seg_{row['segment_id']:04d}_{row['speaker_id']}.wav"
        filepath = output_dir / filename

        # Save audio
        sf.write(filepath, segment_audio, sr)

        # Update dataframe with filepath
        samples_df.at[idx, 'audio_sample_path'] = str(filepath)

    print(f"✓ Saved audio samples to: {output_dir}")

    return samples_df


def create_labeling_manifest(samples_df, output_path):
    """
    Create a manifest file for RAs to use during labeling.

    Format: CSV with columns for labeling
    """
    labeling_df = samples_df[[
        'segment_id',
        'speaker_id',
        'start_time',
        'end_time',
        'duration_seconds',
        'likely_role',
        'audio_sample_path'
    ]].copy()

    # Add empty columns for RA to fill in
    labeling_df['label'] = ''  # official, citizen, staff, other
    labeling_df['confidence'] = ''  # high, medium, low
    labeling_df['notes'] = ''
    labeling_df['ra_initials'] = ''
    labeling_df['labeled_date'] = ''

    # Save
    labeling_df.to_csv(output_path, index=False)
    print(f"\n✓ Created labeling manifest: {output_path}")
    print(f"\nRA Instructions:")
    print("1. Open the manifest CSV in Excel or Google Sheets")
    print("2. For each row:")
    print("   - Listen to the audio file (audio_sample_path)")
    print("   - Label as: official, citizen, staff, or other")
    print("   - Record confidence: high, medium, or low")
    print("   - Add notes if needed")
    print("   - Add your initials and date")
    print("3. Save the completed manifest")

    return labeling_df


def main():
    """
    Main execution function.
    """
    print("\n" + "=" * 80)
    print("WEIGHTED SAMPLING FOR GROUND TRUTH CREATION")
    print("=" * 80)

    # Setup paths
    base_dir = Path("/Users/menglinliu/Documents/AI4SocSci/audio_participation")
    output_dir = base_dir / "output"
    audio_dir = Path("/Users/menglinliu/Library/CloudStorage/Dropbox/Local_Audio")

    # Input file - use consensus results if available, otherwise pyannote, otherwise resemblyzer
    file_stem = "City of Chino Council Meeting - October 20, 2020"
    consensus_file = output_dir / "consensus" / f"{file_stem}_consensus_segments.csv"
    pyannote_file = output_dir / "pyannote" / f"{file_stem}_pyannote_features.csv"
    resemblyzer_file = output_dir / "resemblyzer" / f"{file_stem}_pyannote_features.csv"

    if consensus_file.exists():
        print("Using consensus segments (high-confidence matches)")
        features_file = consensus_file
    elif pyannote_file.exists():
        print("Using pyannote results (consensus not available)")
        features_file = pyannote_file
    elif resemblyzer_file.exists():
        print("Using Resemblyzer results")
        features_file = resemblyzer_file
    else:
        print("ERROR: No diarization results found")
        print("Run diarization scripts first:")
        print("  python 01_audio_diarization_starter.py")
        print("  python 02_speaker_diarization_resemblyzer.py")
        print("  python 03_diarization_consensus.py")
        return

    # Load diarization results
    df = load_diarization_results(features_file)

    # Calculate speaker stats
    speaker_stats = calculate_speaking_time_per_speaker(df)
    print("\nSpeaker Statistics:")
    print(speaker_stats.to_string(index=False))

    # Perform weighted sampling
    samples_df = weighted_sampling(
        df,
        max_seconds_per_speaker=30,
        min_segment_duration=2.0,
        seed=42
    )

    # Stratify samples (heuristic)
    samples_df = stratify_samples(samples_df)

    # Create output directory for samples - Round 2 Chino
    samples_output_dir = base_dir / "output" / "samples_for_labeling" / "round2_chino_3meetings_IN_PROGRESS"
    samples_output_dir.mkdir(parents=True, exist_ok=True)
    audio_clips_dir = samples_output_dir / "audio_clips"
    audio_clips_dir.mkdir(parents=True, exist_ok=True)

    # Export audio clips
    audio_file = audio_dir / f"{file_stem}.mp3"
    if not audio_file.exists():
        print(f"\nWARNING: Audio file not found: {audio_file}")
        print("Skipping audio export. Samples metadata saved only.")
    else:
        samples_df = export_audio_samples(audio_file, samples_df, audio_clips_dir)

    # Save samples metadata
    samples_csv = samples_output_dir / f"{file_stem}_samples.csv"
    samples_df.to_csv(samples_csv, index=False)
    print(f"\n✓ Saved samples metadata: {samples_csv}")

    # Create labeling manifest for RAs
    manifest_path = samples_output_dir / f"{file_stem}_labeling_manifest.csv"
    labeling_df = create_labeling_manifest(samples_df, manifest_path)

    print("\n" + "=" * 80)
    print("SUCCESS!")
    print("=" * 80)
    print(f"Generated {len(samples_df)} samples for labeling")
    print(f"\nFiles for RAs:")
    print(f"  1. Labeling manifest: {manifest_path}")
    print(f"  2. Audio clips: {samples_output_dir / 'audio_clips'}")
    print(f"\nNext steps:")
    print("  1. Share manifest and audio clips with RAs")
    print("  2. RAs complete labeling")
    print("  3. Run: python 06_train_classifiers.py")


if __name__ == "__main__":
    main()

"""
Batch Process Multiple Meetings for RA Labeling
================================================

Processes multiple meetings through the full pipeline:
1. Speaker diarization (pyannote.audio)
2. Feature extraction (prosodic features)
3. Weighted sampling (~50 samples per meeting)
4. Create labeling manifests for 3 RAs

Usage:
    python 08_batch_process_meetings.py
"""

import os
import sys
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
import json
import warnings
warnings.filterwarnings('ignore')

# Check for HuggingFace token
HF_TOKEN = os.getenv('HF_TOKEN')
if not HF_TOKEN:
    print("=" * 80)
    print("ERROR: HuggingFace token not found!")
    print("=" * 80)
    print("\nSet environment variable: export HF_TOKEN='your_token_here'")
    sys.exit(1)

try:
    from pyannote.audio import Pipeline
except ImportError:
    print("ERROR: pyannote.audio not installed")
    print("Install with: pip install pyannote.audio")
    sys.exit(1)


def extract_prosodic_features(audio_segment, sr):
    """
    Extract prosodic features from an audio segment.
    """
    features = {}

    # Pitch
    pitches, magnitudes = librosa.piptrack(y=audio_segment, sr=sr)
    pitch_values = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if pitch > 0:
            pitch_values.append(pitch)

    if len(pitch_values) > 0:
        features['pitch_mean'] = np.mean(pitch_values)
        features['pitch_std'] = np.std(pitch_values)
        features['pitch_range'] = np.max(pitch_values) - np.min(pitch_values)
    else:
        features['pitch_mean'] = 0
        features['pitch_std'] = 0
        features['pitch_range'] = 0

    # Energy
    rms = librosa.feature.rms(y=audio_segment)[0]
    features['energy_mean'] = np.mean(rms)
    features['energy_std'] = np.std(rms)

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(audio_segment)[0]
    features['zcr_mean'] = np.mean(zcr)
    features['zcr_std'] = np.std(zcr)

    # Spectral features
    spectral_centroids = librosa.feature.spectral_centroid(y=audio_segment, sr=sr)[0]
    features['spectral_centroid_mean'] = np.mean(spectral_centroids)
    features['spectral_centroid_std'] = np.std(spectral_centroids)

    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_segment, sr=sr)[0]
    features['spectral_rolloff_mean'] = np.mean(spectral_rolloff)

    # MFCCs (limited to 3 for speed)
    mfccs = librosa.feature.mfcc(y=audio_segment, sr=sr, n_mfcc=3)
    for i in range(3):
        features[f'mfcc_{i}_mean'] = np.mean(mfccs[i])

    return features


def process_single_meeting(audio_file, output_dir, diarization_pipeline):
    """
    Process one meeting through the full pipeline.
    """
    meeting_name = audio_file.stem
    print("\n" + "=" * 80)
    print(f"PROCESSING: {meeting_name}")
    print("=" * 80)

    # Create output directories
    pyannote_dir = output_dir / "pyannote"
    pyannote_dir.mkdir(parents=True, exist_ok=True)

    features_file = pyannote_dir / f"{meeting_name}_pyannote_features.csv"

    # Check if already processed
    if features_file.exists():
        print(f"✓ Already processed: {features_file.name}")
        df = pd.read_csv(features_file)
        return df, meeting_name

    # Step 1: Load audio
    print("\n[1/3] Loading audio...")
    print(f"  File: {audio_file.name}")
    print(f"  Size: {audio_file.stat().st_size / 1e6:.1f} MB")

    audio, sr = librosa.load(str(audio_file), sr=16000)
    duration_minutes = len(audio) / sr / 60
    print(f"  Duration: {duration_minutes:.1f} minutes")
    print(f"  Sample rate: {sr} Hz")

    # Step 2: Speaker diarization
    print("\n[2/3] Running speaker diarization...")
    print("  Model: pyannote/speaker-diarization-3.1")
    print("  This may take 15-30 minutes...")

    diarization = diarization_pipeline(str(audio_file))

    # Extract segments
    segments = []
    segment_id = 0

    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append({
            'segment_id': segment_id,
            'speaker_id': speaker,
            'start_time': turn.start,
            'end_time': turn.end,
            'duration_seconds': turn.end - turn.start
        })
        segment_id += 1

    print(f"✓ Identified {len(segments)} segments from {len(set(s['speaker_id'] for s in segments))} speakers")

    # Step 3: Extract features
    print("\n[3/3] Extracting prosodic features...")

    features_list = []

    for seg in tqdm(segments, desc="  Processing segments"):
        start_sample = int(seg['start_time'] * sr)
        end_sample = int(seg['end_time'] * sr)

        audio_segment = audio[start_sample:end_sample]

        if len(audio_segment) < sr * 0.5:  # Skip very short segments
            continue

        # Extract features
        features = extract_prosodic_features(audio_segment, sr)

        # Combine with metadata
        row = {**seg, **features}
        row['audio_file'] = audio_file.name

        features_list.append(row)

    # Save features
    df_features = pd.DataFrame(features_list)
    df_features.to_csv(features_file, index=False)

    print(f"✓ Saved features: {features_file.name}")
    print(f"  Total segments: {len(df_features)}")

    # Free memory
    del audio
    import gc
    gc.collect()

    return df_features, meeting_name


def weighted_sampling_multi(df, meeting_name, max_seconds_per_speaker=30, target_samples=50):
    """
    Weighted sampling for one meeting.
    """
    print(f"\n{'='*80}")
    print(f"WEIGHTED SAMPLING: {meeting_name}")
    print(f"{'='*80}")

    # Filter to segments ≥ 2 seconds
    df_filtered = df[df['duration_seconds'] >= 2.0].copy()
    print(f"Segments ≥2s: {len(df_filtered)}")

    sampled_segments = []

    # Sample per speaker
    for speaker in df_filtered['speaker_id'].unique():
        speaker_segments = df_filtered[df_filtered['speaker_id'] == speaker].copy()
        total_time = speaker_segments['duration_seconds'].sum()

        if total_time <= max_seconds_per_speaker:
            # Take all segments
            selected = speaker_segments
        else:
            # Randomly sample up to max_seconds
            selected = []
            remaining_time = max_seconds_per_speaker
            shuffled = speaker_segments.sample(frac=1, random_state=42)

            for _, seg in shuffled.iterrows():
                if remaining_time <= 0:
                    break
                selected.append(seg)
                remaining_time -= seg['duration_seconds']

            selected = pd.DataFrame(selected)

        sampled_segments.append(selected)

    df_sampled = pd.concat(sampled_segments, ignore_index=True)

    # If we have more than target, randomly subsample
    if len(df_sampled) > target_samples:
        df_sampled = df_sampled.sample(n=target_samples, random_state=42)

    print(f"Sampled: {len(df_sampled)} segments")
    print(f"Speakers: {df_sampled['speaker_id'].nunique()}")

    return df_sampled


def export_audio_clips(df, meeting_name, audio_file, output_dir):
    """
    Export audio clips for sampled segments.
    """
    print(f"\n{'='*80}")
    print(f"EXPORTING AUDIO CLIPS: {meeting_name}")
    print(f"{'='*80}")

    # Create audio clips directory
    clips_dir = output_dir / "samples_for_labeling" / "audio_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    # Load audio
    print("Loading audio...")
    audio, sr = librosa.load(str(audio_file), sr=16000)

    # Export each clip
    exported = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Exporting clips"):
        segment_id = int(row['segment_id'])
        speaker_id = row['speaker_id']
        start_time = row['start_time']
        end_time = row['end_time']

        # Extract audio segment
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        audio_segment = audio[start_sample:end_sample]

        # Save clip
        clip_filename = f"{meeting_name}_sample_{segment_id:04d}_{speaker_id}.wav"
        clip_path = clips_dir / clip_filename

        sf.write(str(clip_path), audio_segment, sr)

        exported.append({
            'segment_id': segment_id,
            'speaker_id': speaker_id,
            'start_time': start_time,
            'end_time': end_time,
            'duration_seconds': end_time - start_time,
            'audio_file': clip_filename,
            'meeting': meeting_name
        })

    print(f"✓ Exported {len(exported)} audio clips")

    # Free memory
    del audio
    import gc
    gc.collect()

    return pd.DataFrame(exported)


def main():
    """
    Main batch processing pipeline.
    """
    print("\n" + "=" * 80)
    print("BATCH PROCESSING: 3 MEETINGS FOR RA LABELING")
    print("=" * 80)

    # Setup paths
    base_dir = Path("/Users/menglinliu/Documents/AI4SocSci/audio_participation")
    audio_dir = Path("/Users/menglinliu/Library/CloudStorage/Dropbox/Local_Audio")
    output_dir = base_dir / "output"

    # Define meetings to process
    meetings = [
        "City Council Meeting Work Session - Jan 14, 2020.mp3",
        "City of Chino Council Meeting - September 15, 2020.mp3",
        "HD Calaveras Board of Supervisors meeting of 11⧸10⧸2020.mp3"
    ]

    print(f"\nMeetings to process: {len(meetings)}")
    for i, m in enumerate(meetings, 1):
        print(f"  {i}. {m}")

    print(f"\nEstimated time: 2-3 hours")
    print(f"Output directory: {output_dir}")

    print("\n🚀 Starting processing...")

    # Initialize diarization pipeline
    print("\n" + "=" * 80)
    print("INITIALIZING PYANNOTE PIPELINE")
    print("=" * 80)
    print("Loading speaker-diarization-3.1 model...")

    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=HF_TOKEN
    )

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    diarization_pipeline.to(device)

    print("✓ Pipeline ready")

    # Process each meeting
    all_samples = []

    for meeting_file in meetings:
        audio_file = audio_dir / meeting_file

        if not audio_file.exists():
            print(f"\n⚠ WARNING: File not found: {meeting_file}")
            continue

        try:
            # Process meeting
            df_features, meeting_name = process_single_meeting(
                audio_file, output_dir, diarization_pipeline
            )

            # Weighted sampling
            df_sampled = weighted_sampling_multi(
                df_features, meeting_name, max_seconds_per_speaker=30, target_samples=50
            )

            # Export audio clips
            df_clips = export_audio_clips(
                df_sampled, meeting_name, audio_file, output_dir
            )

            all_samples.append(df_clips)

            # Free memory between meetings
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"\n✓ Meeting {len(all_samples)}/{len(meetings)} complete")

        except Exception as e:
            print(f"\n❌ ERROR processing {meeting_file}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Combine all samples
    if not all_samples:
        print("\n❌ No samples were successfully processed!")
        return

    df_all = pd.concat(all_samples, ignore_index=True)

    print("\n" + "=" * 80)
    print("CREATING LABELING MANIFESTS FOR 3 RAs")
    print("=" * 80)

    print(f"\nTotal samples: {len(df_all)}")
    print(f"From {df_all['meeting'].nunique()} meetings")
    print("\nDistribution by meeting:")
    print(df_all['meeting'].value_counts().to_string())

    # Create manifest directory
    manifest_dir = output_dir / "samples_for_labeling"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # Create 3 identical manifests (one per RA)
    ra_names = ['RA1', 'RA2', 'RA3']

    for ra_name in ra_names:
        manifest_file = manifest_dir / f"labeling_manifest_{ra_name}.xlsx"

        # Add columns for labeling
        df_manifest = df_all.copy()
        df_manifest['label'] = ''
        df_manifest['confidence'] = ''
        df_manifest['notes'] = ''

        # Reorder columns
        cols = ['segment_id', 'meeting', 'speaker_id', 'start_time', 'duration_seconds',
                'audio_file', 'label', 'confidence', 'notes']
        df_manifest = df_manifest[cols]

        # Save
        df_manifest.to_excel(manifest_file, index=False)
        print(f"✓ Created: {manifest_file.name}")

    # Also save a master CSV
    master_file = manifest_dir / "labeling_manifest_MASTER.csv"
    df_all.to_csv(master_file, index=False)
    print(f"✓ Created: {master_file.name}")

    # Summary
    print("\n" + "=" * 80)
    print("✓ BATCH PROCESSING COMPLETE!")
    print("=" * 80)

    print(f"\n📊 Summary:")
    print(f"  Total samples: {len(df_all)}")
    print(f"  Meetings processed: {df_all['meeting'].nunique()}")
    print(f"  Unique speakers: {df_all['speaker_id'].nunique()}")
    print(f"  Total duration: {df_all['duration_seconds'].sum()/60:.1f} minutes")

    print(f"\n📁 Output files:")
    print(f"  Features: {output_dir}/pyannote/*_features.csv")
    print(f"  Audio clips: {manifest_dir}/audio_clips/")
    print(f"  RA manifests: {manifest_dir}/labeling_manifest_RA[1-3].xlsx")

    print(f"\n👥 Next steps:")
    print(f"  1. Send labeling_manifest_RA1.xlsx to RA #1")
    print(f"  2. Send labeling_manifest_RA2.xlsx to RA #2")
    print(f"  3. Send labeling_manifest_RA3.xlsx to RA #3")
    print(f"  4. Each RA labels ALL {len(df_all)} samples independently")
    print(f"  5. Run inter-coder reliability analysis when done")


if __name__ == "__main__":
    main()

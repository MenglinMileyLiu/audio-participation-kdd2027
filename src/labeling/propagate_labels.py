"""
Script to propagate speaker-level labels to ALL segments from Chino meetings
This creates a much larger labeled dataset by applying labels to all segments from each speaker
"""

import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def main():
    print("=" * 80)
    print("STEP 2: PROPAGATE SPEAKER-LEVEL LABELS TO ALL SEGMENTS")
    print("=" * 80)

    # Load ground truth from Step 1
    base_dir = Path("output/samples_for_labeling/round2_chino_3meetings_IN_PROGRESS")
    ground_truth_file = base_dir / "GROUND_TRUTH_chino_round2.csv"

    if not ground_truth_file.exists():
        print(f"\n❌ Error: Ground truth file not found: {ground_truth_file}")
        print("Please run 02_merge_labels_calculate_irr.py first!")
        return

    print(f"\nLoading ground truth labels...")
    ground_truth = pd.read_csv(ground_truth_file)
    print(f"  Ground truth segments: {len(ground_truth)}")

    # Extract speaker-level labels
    print("\nExtracting speaker-level labels...")

    # For each speaker, determine their label based on majority vote from ground truth
    speaker_labels = ground_truth.groupby(['meeting', 'speaker_id']).agg({
        'final_label': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],
        'segment_id': 'count'
    }).reset_index()

    speaker_labels.columns = ['meeting', 'speaker_id', 'speaker_label', 'num_labeled_segments']

    print(f"  Unique speakers with labels: {len(speaker_labels)}")
    print(f"\n  Speaker label distribution:")
    print(speaker_labels['speaker_label'].value_counts())

    # Load full diarization outputs for all 3 Chino meetings
    print("\n" + "=" * 80)
    print("LOADING FULL DIARIZATION OUTPUTS")
    print("=" * 80)

    pyannote_dir = Path("output/pyannote")

    meetings = [
        ("City of Chino - Sept 15, 2020", "City of Chino Council Meeting - September 15, 2020_pyannote_features.csv"),
        ("City of Chino - Oct 20, 2020", "City of Chino Council Meeting - October 20, 2020_pyannote_features.csv"),
        ("City of Chino - Nov 17, 2020", "City of Chino Council Meeting - November 17, 2020_pyannote_features.csv"),
    ]

    all_segments = []

    for meeting_name, features_file in meetings:
        features_path = pyannote_dir / features_file

        if not features_path.exists():
            print(f"\n⚠️  Warning: Features file not found: {features_path}")
            print(f"   Skipping {meeting_name}")
            continue

        print(f"\nLoading: {meeting_name}")
        df = pd.read_csv(features_path)
        df['meeting'] = meeting_name

        print(f"  Total segments: {len(df)}")
        print(f"  Speakers: {df['speaker_id'].nunique()}")

        all_segments.append(df)

    # Combine all segments
    if not all_segments:
        print("\n❌ Error: No diarization features found!")
        return

    all_segments_df = pd.concat(all_segments, ignore_index=True)
    print(f"\n✅ Combined segments from all meetings:")
    print(f"  Total segments: {len(all_segments_df)}")
    print(f"  Total speakers: {all_segments_df.groupby('meeting')['speaker_id'].nunique().sum()}")

    # Propagate speaker labels to all segments
    print("\n" + "=" * 80)
    print("PROPAGATING SPEAKER LABELS")
    print("=" * 80)

    labeled_segments = all_segments_df.merge(
        speaker_labels[['meeting', 'speaker_id', 'speaker_label']],
        on=['meeting', 'speaker_id'],
        how='left'
    )

    # Count labeled vs unlabeled
    labeled_count = labeled_segments['speaker_label'].notna().sum()
    unlabeled_count = labeled_segments['speaker_label'].isna().sum()

    print(f"\nLabeled segments: {labeled_count} ({labeled_count/len(labeled_segments)*100:.1f}%)")
    print(f"Unlabeled segments: {unlabeled_count} ({unlabeled_count/len(labeled_segments)*100:.1f}%)")

    # Show statistics by meeting
    print("\n" + "=" * 80)
    print("LABELED SEGMENTS BY MEETING")
    print("=" * 80)

    meeting_stats = labeled_segments.groupby('meeting').agg({
        'speaker_label': lambda x: x.notna().sum(),
        'segment_id': 'count',
        'speaker_id': 'nunique'
    })
    meeting_stats.columns = ['labeled_segments', 'total_segments', 'total_speakers']
    meeting_stats['coverage_%'] = (meeting_stats['labeled_segments'] / meeting_stats['total_segments'] * 100).round(1)

    print(meeting_stats)

    # Show label distribution
    print("\n" + "=" * 80)
    print("LABEL DISTRIBUTION (ALL PROPAGATED SEGMENTS)")
    print("=" * 80)

    label_dist = labeled_segments[labeled_segments['speaker_label'].notna()]['speaker_label'].value_counts()
    print(label_dist)
    print(f"\nOfficial: {label_dist.get('official', 0)} ({label_dist.get('official', 0)/label_dist.sum()*100:.1f}%)")
    print(f"Citizen: {label_dist.get('citizen', 0)} ({label_dist.get('citizen', 0)/label_dist.sum()*100:.1f}%)")

    # Save labeled segments dataset
    output_file = base_dir / "LABELED_SEGMENTS_chino_all_propagated.csv"

    # Only keep labeled segments
    labeled_only = labeled_segments[labeled_segments['speaker_label'].notna()].copy()

    # Select relevant columns
    output_cols = [
        'meeting', 'speaker_id', 'segment_id', 'start_time', 'end_time', 'duration_seconds',
        'speaker_label', 'pitch', 'energy', 'zcr', 'spectral_centroid', 'spectral_bandwidth',
        'spectral_rolloff', 'mfcc1', 'mfcc2', 'mfcc3', 'mfcc4', 'mfcc5'
    ]

    # Check which columns exist
    available_cols = [col for col in output_cols if col in labeled_only.columns]
    labeled_only_output = labeled_only[available_cols]

    labeled_only_output.to_csv(output_file, index=False)

    print(f"\n✅ Propagated labeled segments saved: {output_file}")
    print(f"   Total labeled segments: {len(labeled_only_output)}")

    # Create summary report
    print("\n" + "=" * 80)
    print("PROPAGATION SUMMARY")
    print("=" * 80)

    report_file = base_dir / "PROPAGATION_REPORT.txt"
    with open(report_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("SPEAKER-LEVEL LABEL PROPAGATION REPORT\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Ground Truth Samples: {len(ground_truth)} segments\n")
        f.write(f"Unique Speakers Labeled: {len(speaker_labels)}\n\n")
        f.write(f"Total Segments in Full Diarization: {len(all_segments_df)}\n")
        f.write(f"Labeled After Propagation: {len(labeled_only_output)} ({len(labeled_only_output)/len(all_segments_df)*100:.1f}%)\n\n")
        f.write("Label Distribution:\n")
        f.write(label_dist.to_string())
        f.write("\n\n")
        f.write("Coverage by Meeting:\n")
        f.write(meeting_stats.to_string())
        f.write("\n\n")
        f.write(f"Data Expansion Factor: {len(labeled_only_output) / len(ground_truth):.1f}x\n")
        f.write(f"  Started with {len(ground_truth)} labeled samples\n")
        f.write(f"  Propagated to {len(labeled_only_output)} labeled segments\n")

    print(f"✅ Propagation report saved: {report_file}")

    print("\n" + "=" * 80)
    print("STEP 2 COMPLETE!")
    print("=" * 80)
    print(f"\nYou now have {len(labeled_only_output)} labeled segments ready for model training!")
    print(f"This is a {len(labeled_only_output) / len(ground_truth):.1f}x increase from the original {len(ground_truth)} samples.")

    return labeled_only_output

if __name__ == "__main__":
    labeled_segments = main()

"""
Merge Final Labels for Training
================================

Combines:
1. Agreed labels (where both RAs agreed) - 35 samples
2. Adjudicated labels (researcher's final decisions) - 11 samples

Creates final training CSV with all 46 labeled samples.

Usage:
    python merge_final_labels.py
"""

import pandas as pd
import numpy as np
from pathlib import Path


def main():
    """
    Merge all labels into final training dataset.
    """
    print("\n" + "=" * 80)
    print("MERGING FINAL LABELS FOR TRAINING")
    print("=" * 80)

    # Setup paths
    base_dir = Path("/Users/menglinliu/Documents/AI4SocSci/audio_participation")
    output_dir = base_dir / "output"

    # Load IRR analysis (has all 46 samples with RA labels)
    irr_file = output_dir / "Albany_IRR_analysis.xlsx"
    df_irr = pd.read_excel(irr_file)
    print(f"\n✓ Loaded IRR data: {len(df_irr)} samples")

    # Load adjudication results
    adj_file = output_dir / "ADJUDICATION_RESULTS.xlsx"
    df_adj = pd.read_excel(adj_file)
    print(f"✓ Loaded adjudication results: {len(df_adj)} samples")

    # Create final label column
    df_irr['final_label'] = None
    df_irr['label_source'] = None

    # Strategy:
    # 1. Where RAs agreed -> use their agreed label
    # 2. Where RAs disagreed -> use adjudicated label

    agreed = df_irr['label_ym'] == df_irr['label_yf']

    # Fill in agreed labels
    df_irr.loc[agreed, 'final_label'] = df_irr.loc[agreed, 'label_ym']
    df_irr.loc[agreed, 'label_source'] = 'RA_agreement'

    print(f"\n✓ {agreed.sum()} samples where RAs agreed")
    print(f"✓ {(~agreed).sum()} samples with disagreements")

    # Fill in adjudicated labels
    for _, adj_row in df_adj.iterrows():
        segment_id = adj_row['segment_id']
        adjudicated_label = adj_row['adjudicated_label']

        # Skip if marked as SKIP
        if adjudicated_label == 'SKIP':
            continue

        # Update the label
        mask = df_irr['segment_id'] == segment_id
        df_irr.loc[mask, 'final_label'] = adjudicated_label
        df_irr.loc[mask, 'label_source'] = 'adjudicated'

    # Check for any missing labels
    missing = df_irr['final_label'].isna().sum()
    if missing > 0:
        print(f"\n⚠ Warning: {missing} samples still missing labels (skipped during adjudication)")

    # Create final training dataset
    final_df = df_irr[df_irr['final_label'].notna()].copy()

    print(f"\n{'='*80}")
    print("FINAL TRAINING DATASET")
    print(f"{'='*80}")
    print(f"Total samples: {len(final_df)}")
    print(f"\nLabel distribution:")
    print(final_df['final_label'].value_counts().to_string())
    print(f"\nLabel sources:")
    print(final_df['label_source'].value_counts().to_string())

    # Prepare columns for training script
    # The training script expects: segment_id, label, (and will merge with features)
    training_df = final_df[['segment_id', 'speaker_id', 'start_time', 'final_label']].copy()
    training_df = training_df.rename(columns={'final_label': 'label'})

    # Save to the location the training script expects
    manifest_dir = output_dir / "samples_for_labeling"
    manifest_file = manifest_dir / "Albany City Council - Feb. 3, 2020_labeling_manifest.csv"

    # Backup existing manifest if it exists
    if manifest_file.exists():
        backup_file = manifest_dir / "Albany City Council - Feb. 3, 2020_labeling_manifest_BACKUP.csv"
        manifest_file.rename(backup_file)
        print(f"\n✓ Backed up old manifest to: {backup_file.name}")

    # Save new manifest
    training_df.to_csv(manifest_file, index=False)
    print(f"✓ Saved final training manifest: {manifest_file}")

    # Also save a detailed version with all info
    detailed_file = output_dir / "Albany_FINAL_LABELED_DATASET.xlsx"
    final_df.to_excel(detailed_file, index=False)
    print(f"✓ Saved detailed dataset: {detailed_file}")

    # Summary statistics
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")

    officials = (final_df['final_label'] == 'official').sum()
    residents = (final_df['final_label'] == 'resident').sum()

    print(f"\nFinal training data:")
    print(f"  Official:  {officials} samples ({officials/len(final_df)*100:.1f}%)")
    print(f"  Resident:  {residents} samples ({residents/len(final_df)*100:.1f}%)")
    print(f"  Total:     {len(final_df)} samples")

    # Check class balance
    if min(officials, residents) / len(final_df) < 0.2:
        print(f"\n⚠ WARNING: Class imbalance detected!")
        print(f"  One class has < 20% of samples. Model may perform poorly.")
        print(f"  Consider labeling more samples from the minority class.")
    else:
        print(f"\n✓ Class balance is reasonable (both classes > 20%)")

    print("\n" + "=" * 80)
    print("✓ MERGE COMPLETE - READY FOR TRAINING")
    print("=" * 80)
    print("\nNext step: Train classifier")
    print("  Run: python 06_train_classifiers.py")


if __name__ == "__main__":
    main()

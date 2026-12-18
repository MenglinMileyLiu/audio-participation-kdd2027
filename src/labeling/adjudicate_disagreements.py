"""
Adjudication Interface for Disagreement Resolution
===================================================

Reviews the 11 samples where RAs disagreed and allows researcher
to make final adjudication decisions.

Usage:
    python adjudicate_disagreements.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import subprocess
import sys

def play_audio(audio_path):
    """
    Play audio file using system default player.
    """
    try:
        if sys.platform == 'darwin':  # macOS
            subprocess.run(['afplay', audio_path], check=True)
        elif sys.platform == 'linux':
            subprocess.run(['aplay', audio_path], check=True)
        elif sys.platform == 'win32':
            subprocess.run(['start', audio_path], shell=True, check=True)
    except Exception as e:
        print(f"  ⚠ Could not play audio automatically: {e}")
        print(f"  Please play manually: {audio_path}")


def show_sample_details(row, idx, total):
    """
    Display details about the disagreement sample.
    """
    print("\n" + "=" * 80)
    print(f"SAMPLE {idx}/{total}")
    print("=" * 80)

    print(f"\nSegment ID: {row['segment_id']}")
    print(f"Speaker ID: {row['speaker_id']}")
    print(f"Start time: {row['start_time']:.2f}s")

    print("\n" + "-" * 80)
    print("RA LABELS:")
    print("-" * 80)

    print(f"\n👤 RA YM:")
    print(f"   Label:      {row['label_ym']}")
    print(f"   Confidence: {row['confidence_ym']}")
    if pd.notna(row.get('notes_ym')):
        print(f"   Notes:      {row['notes_ym']}")

    print(f"\n👤 RA YF:")
    print(f"   Label:      {row['label_yf']}")
    print(f"   Confidence: {row['confidence_yf']}")
    if pd.notna(row.get('notes_yf')):
        print(f"   Notes:      {row['notes_yf']}")


def get_adjudication_decision():
    """
    Prompt researcher for final decision.
    """
    print("\n" + "-" * 80)
    print("YOUR ADJUDICATION:")
    print("-" * 80)

    while True:
        print("\nOptions:")
        print("  o = official (council member, mayor, official)")
        print("  r = resident (citizen, community member)")
        print("  s = skip (decide later)")
        print("  p = play audio again")
        print("  q = quit and save progress")

        choice = input("\nYour decision [o/r/s/p/q]: ").strip().lower()

        if choice == 'o':
            return 'official', None
        elif choice == 'r':
            return 'resident', None
        elif choice == 's':
            return 'skip', None
        elif choice == 'p':
            return 'play', None
        elif choice == 'q':
            return 'quit', None
        else:
            print("  ⚠ Invalid choice. Please enter o, r, s, p, or q.")


def main():
    """
    Main adjudication workflow.
    """
    print("\n" + "=" * 80)
    print("ADJUDICATION INTERFACE - DISAGREEMENT RESOLUTION")
    print("=" * 80)

    # Setup paths
    base_dir = Path("/Users/menglinliu/Documents/AI4SocSci/audio_participation")
    output_dir = base_dir / "output"

    # Load IRR analysis (has the disagreements)
    irr_file = output_dir / "Albany_IRR_analysis.xlsx"
    df = pd.read_excel(irr_file)

    # Filter to disagreements only
    disagreements = df[df['label_ym'] != df['label_yf']].copy()

    print(f"\nTotal disagreements to adjudicate: {len(disagreements)}")
    print("\nThis will take approximately 15-30 minutes.")
    print("You can quit anytime (progress will be saved).")

    input("\nPress Enter to begin...")

    # Add adjudication columns if they don't exist
    if 'adjudicated_label' not in disagreements.columns:
        disagreements['adjudicated_label'] = None
    if 'adjudication_notes' not in disagreements.columns:
        disagreements['adjudication_notes'] = None

    # Find audio directory
    audio_dir = output_dir / "samples_for_labeling" / "audio_clips"

    if not audio_dir.exists():
        print(f"\n⚠ WARNING: Audio directory not found: {audio_dir}")
        print("You'll need to manually locate and play audio files.")
        input("\nPress Enter to continue anyway...")

    # Process each disagreement
    for idx, (_, row) in enumerate(disagreements.iterrows(), 1):
        # Show details
        show_sample_details(row, idx, len(disagreements))

        # Find audio file (format: sample_XXXX_SPEAKER_XX.wav)
        segment_id = int(row['segment_id'])
        speaker_id = row['speaker_id']
        audio_file = audio_dir / f"sample_{segment_id:04d}_{speaker_id}.wav"

        if audio_file.exists():
            print(f"\n🔊 Playing audio: {audio_file.name}")
            play_audio(str(audio_file))
        else:
            print(f"\n⚠ Audio file not found: {audio_file}")
            print("Please locate and play the audio manually.")

        # Get decision
        while True:
            decision, notes = get_adjudication_decision()

            if decision == 'play':
                if audio_file.exists():
                    play_audio(str(audio_file))
                else:
                    print("  ⚠ Audio file not found")
                continue

            if decision == 'quit':
                print("\n💾 Saving progress...")
                save_adjudications(disagreements, output_dir)
                print("✓ Progress saved. Run this script again to continue.")
                return

            if decision == 'skip':
                disagreements.loc[disagreements['segment_id'] == segment_id, 'adjudicated_label'] = 'SKIP'
                print("  ⏭ Skipped")
                break

            # Valid label chosen
            disagreements.loc[disagreements['segment_id'] == segment_id, 'adjudicated_label'] = decision

            # Optional: add notes
            add_notes = input("  Add notes? (Enter to skip): ").strip()
            if add_notes:
                disagreements.loc[disagreements['segment_id'] == segment_id, 'adjudication_notes'] = add_notes

            print(f"  ✓ Labeled as: {decision}")
            break

    # All done - save final results
    print("\n" + "=" * 80)
    print("ADJUDICATION COMPLETE!")
    print("=" * 80)

    save_adjudications(disagreements, output_dir)

    # Summary
    summary = disagreements['adjudicated_label'].value_counts()
    print("\nAdjudication summary:")
    print(summary.to_string())

    skipped = (disagreements['adjudicated_label'] == 'SKIP').sum()
    if skipped > 0:
        print(f"\n⚠ {skipped} samples skipped - you may want to revisit these")

    print("\n✓ Results saved!")
    print(f"   File: {output_dir / 'ADJUDICATION_RESULTS.xlsx'}")
    print("\nNext step: Run merge script to combine all labels for training")


def save_adjudications(disagreements_df, output_dir):
    """
    Save adjudication results.
    """
    output_file = output_dir / "ADJUDICATION_RESULTS.xlsx"
    disagreements_df.to_excel(output_file, index=False)
    print(f"💾 Saved to: {output_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Interrupted by user")
        print("Progress has been saved. Run again to continue.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

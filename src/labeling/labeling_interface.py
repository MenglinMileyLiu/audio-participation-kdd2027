"""
Interactive Labeling Interface for RAs
=======================================

Simple command-line interface for RAs to label audio samples.

Features:
- Play audio samples directly from terminal
- Easy keyboard shortcuts for labeling
- Progress tracking
- Resume capability

Usage:
    python 05_labeling_interface.py [manifest_file]

Controls:
    1 = Official (council member, mayor, etc.)
    2 = Citizen (public comment)
    3 = Staff (city clerk, city manager, etc.)
    4 = Other

    h = High confidence
    m = Medium confidence
    l = Low confidence

    p = Play audio again
    s = Skip (come back later)
    q = Quit and save progress
"""

import pandas as pd
import sys
from pathlib import Path
import subprocess
import platform
from datetime import datetime


class LabelingInterface:
    def __init__(self, manifest_path):
        """
        Initialize labeling interface.
        """
        self.manifest_path = Path(manifest_path)

        if not self.manifest_path.exists():
            print(f"ERROR: Manifest file not found: {manifest_path}")
            sys.exit(1)

        # Load manifest
        self.df = pd.read_csv(manifest_path)
        print(f"Loaded {len(self.df)} samples from manifest")

        # Track progress
        self.current_idx = 0
        self.find_next_unlabeled()

    def find_next_unlabeled(self):
        """
        Find the next unlabeled sample.
        """
        for idx in range(self.current_idx, len(self.df)):
            if pd.isna(self.df.at[idx, 'label']) or self.df.at[idx, 'label'] == '':
                self.current_idx = idx
                return

        # No more unlabeled samples
        self.current_idx = len(self.df)

    def play_audio(self, audio_path):
        """
        Play audio file using system default player.
        """
        audio_path = Path(audio_path)

        if not audio_path.exists():
            print(f"  WARNING: Audio file not found: {audio_path}")
            return

        try:
            system = platform.system()

            if system == "Darwin":  # macOS
                subprocess.run(["afplay", str(audio_path)])
            elif system == "Linux":
                subprocess.run(["aplay", str(audio_path)])
            elif system == "Windows":
                subprocess.run(["start", str(audio_path)], shell=True)
            else:
                print("  Cannot play audio on this system")

        except Exception as e:
            print(f"  Error playing audio: {e}")

    def display_sample(self, idx):
        """
        Display information about current sample.
        """
        row = self.df.iloc[idx]

        print("\n" + "=" * 80)
        print(f"SAMPLE {idx + 1} / {len(self.df)}")
        print("=" * 80)
        print(f"Speaker ID:    {row['speaker_id']}")
        print(f"Duration:      {row['duration_seconds']:.1f} seconds")
        print(f"Time in meeting: {row['start_time']/60:.1f} - {row['end_time']/60:.1f} minutes")
        print(f"Likely role:   {row['likely_role']}")
        print(f"\nAudio file:    {row['audio_sample_path']}")
        print("\nPlaying audio...")
        print("-" * 80)

        # Play audio
        self.play_audio(row['audio_sample_path'])

    def get_label(self):
        """
        Get label from user input.
        """
        print("\n" + "=" * 80)
        print("What is this speaker?")
        print("  1 = Official (council member, mayor, etc.)")
        print("  2 = Citizen (public comment)")
        print("  3 = Staff (city clerk, city manager, etc.)")
        print("  4 = Other")
        print("\n  p = Play again")
        print("  s = Skip this sample")
        print("  q = Quit and save")
        print("=" * 80)

        while True:
            choice = input("\nYour choice: ").strip().lower()

            if choice == '1':
                return 'official'
            elif choice == '2':
                return 'citizen'
            elif choice == '3':
                return 'staff'
            elif choice == '4':
                return 'other'
            elif choice == 'p':
                return 'play'
            elif choice == 's':
                return 'skip'
            elif choice == 'q':
                return 'quit'
            else:
                print("Invalid choice. Try again.")

    def get_confidence(self):
        """
        Get confidence level from user.
        """
        print("\nConfidence level:")
        print("  h = High confidence")
        print("  m = Medium confidence")
        print("  l = Low confidence")

        while True:
            choice = input("\nYour choice: ").strip().lower()

            if choice == 'h':
                return 'high'
            elif choice == 'm':
                return 'medium'
            elif choice == 'l':
                return 'low'
            else:
                print("Invalid choice. Try again.")

    def get_notes(self):
        """
        Get optional notes from user.
        """
        notes = input("\nAny notes? (press Enter to skip): ").strip()
        return notes if notes else ''

    def get_initials(self):
        """
        Get RA initials.
        """
        if 'ra_initials' in self.df.columns and idx > 0:
            prev_initials = self.df.at[idx - 1, 'ra_initials']
            if prev_initials and prev_initials != '':
                use_prev = input(f"\nUse previous initials ({prev_initials})? (y/n): ").strip().lower()
                if use_prev == 'y':
                    return prev_initials

        initials = input("\nYour initials: ").strip().upper()
        return initials

    def save_label(self, idx, label, confidence, notes, initials):
        """
        Save label to dataframe.
        """
        self.df.at[idx, 'label'] = label
        self.df.at[idx, 'confidence'] = confidence
        self.df.at[idx, 'notes'] = notes
        self.df.at[idx, 'ra_initials'] = initials
        self.df.at[idx, 'labeled_date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def save_progress(self):
        """
        Save progress to manifest file.
        """
        self.df.to_csv(self.manifest_path, index=False)
        print(f"\n✓ Progress saved to: {self.manifest_path}")

    def show_progress(self):
        """
        Show labeling progress statistics.
        """
        total = len(self.df)
        labeled = self.df['label'].notna().sum()

        if total > 0:
            progress_pct = (labeled / total) * 100
        else:
            progress_pct = 0

        print("\n" + "=" * 80)
        print("PROGRESS")
        print("=" * 80)
        print(f"Total samples:    {total}")
        print(f"Labeled:          {labeled} ({progress_pct:.1f}%)")
        print(f"Remaining:        {total - labeled}")

        if labeled > 0:
            # Show label distribution
            print("\nLabel distribution:")
            label_counts = self.df['label'].value_counts()
            for label, count in label_counts.items():
                if label != '':
                    print(f"  {label}: {count}")

    def run(self):
        """
        Main labeling loop.
        """
        print("\n" + "=" * 80)
        print("AUDIO LABELING INTERFACE")
        print("=" * 80)
        print("Label audio samples as: official, citizen, staff, or other")
        print("Progress will be saved automatically.")

        # Show current progress
        self.show_progress()

        # Start labeling
        while self.current_idx < len(self.df):
            # Display current sample
            self.display_sample(self.current_idx)

            # Get label
            while True:
                label = self.get_label()

                if label == 'play':
                    self.play_audio(self.df.iloc[self.current_idx]['audio_sample_path'])
                    continue
                elif label == 'skip':
                    print("\nSkipped. Moving to next sample.")
                    self.current_idx += 1
                    self.find_next_unlabeled()
                    break
                elif label == 'quit':
                    print("\nQuitting...")
                    self.save_progress()
                    self.show_progress()
                    print("\nYou can resume later by running this script again.")
                    return
                else:
                    # Valid label - get confidence and notes
                    confidence = self.get_confidence()
                    notes = self.get_notes()
                    initials = self.get_initials()

                    # Save
                    self.save_label(self.current_idx, label, confidence, notes, initials)

                    print(f"\n✓ Saved: {label} ({confidence} confidence)")

                    # Auto-save every 10 samples
                    if (self.current_idx + 1) % 10 == 0:
                        self.save_progress()
                        print("  (Auto-saved)")

                    # Move to next
                    self.current_idx += 1
                    self.find_next_unlabeled()
                    break

        # Finished all samples
        print("\n" + "=" * 80)
        print("ALL SAMPLES LABELED!")
        print("=" * 80)
        self.save_progress()
        self.show_progress()
        print("\nThank you for labeling!")
        print("Next step: Run python 06_train_classifiers.py")


def main():
    """
    Main entry point.
    """
    # Get manifest file from command line or use default
    if len(sys.argv) > 1:
        manifest_path = sys.argv[1]
    else:
        # Use default path
        manifest_path = Path("/Users/menglinliu/Documents/AI4SocSci/audio_participation/output/samples_for_labeling")

        # Find manifest file
        manifest_files = list(manifest_path.glob("*_labeling_manifest.csv"))

        if not manifest_files:
            print("ERROR: No labeling manifest found")
            print("\nUsage:")
            print("  python 05_labeling_interface.py [manifest_file]")
            print("\nOr run 04_weighted_sampling.py first to generate samples")
            return

        manifest_path = manifest_files[0]
        print(f"Using manifest: {manifest_path}")

    # Create and run interface
    interface = LabelingInterface(manifest_path)
    interface.run()


if __name__ == "__main__":
    main()

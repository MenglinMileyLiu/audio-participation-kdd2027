"""
Quick test to verify audio processing works
"""

import sys

print("Testing audio processing setup...")
print("=" * 60)

# Test imports
print("\n1. Testing library imports...")
try:
    import librosa
    print("   ✓ librosa")
except ImportError as e:
    print(f"   ✗ librosa not installed: {e}")
    print("   Run: pip3 install librosa")
    sys.exit(1)

try:
    import soundfile as sf
    print("   ✓ soundfile")
except ImportError:
    print("   ✗ soundfile not installed")
    print("   Run: pip3 install soundfile")
    sys.exit(1)

try:
    import numpy as np
    print("   ✓ numpy")
except ImportError:
    print("   ✗ numpy not installed")
    sys.exit(1)

try:
    import pandas as pd
    print("   ✓ pandas")
except ImportError:
    print("   ✗ pandas not installed")
    sys.exit(1)

try:
    import matplotlib.pyplot as plt
    print("   ✓ matplotlib")
except ImportError:
    print("   ✗ matplotlib not installed")
    sys.exit(1)

# Test audio file access
print("\n2. Testing audio file access...")
test_file = "/Users/menglinliu/Library/CloudStorage/Dropbox/Local_Audio/Albany City Council - Feb. 3, 2020.mp3"

try:
    # Load just first 30 seconds for testing
    print(f"   Loading first 30 seconds of audio...")
    audio, sr = librosa.load(test_file, duration=30, sr=16000)
    print(f"   ✓ Loaded {len(audio)/sr:.1f} seconds at {sr} Hz")
    print(f"   Audio shape: {audio.shape}")

    # Extract a simple feature
    print("\n3. Testing feature extraction...")
    rms = librosa.feature.rms(y=audio)
    print(f"   ✓ Extracted RMS energy: {rms.shape}")

    pitch, mag = librosa.piptrack(y=audio, sr=sr)
    print(f"   ✓ Extracted pitch: {pitch.shape}")

    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=3)
    print(f"   ✓ Extracted MFCCs: {mfcc.shape}")

except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ All tests passed!")
print("\nYou're ready to run the full pipeline:")
print("  python3 01_audio_diarization_starter.py")
print("=" * 60)

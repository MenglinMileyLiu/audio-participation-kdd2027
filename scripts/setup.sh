#!/bin/bash

echo "Setting up Audio Participation Analysis Environment"
echo "===================================================="

# Navigate to project directory
cd /Users/menglinliu/Documents/AI4SocSci/audio_participation

# Create output directory
mkdir -p output

echo ""
echo "Installing Python packages..."
echo "This may take a few minutes..."

# Install basic packages first
pip3 install --quiet librosa soundfile numpy pandas matplotlib seaborn tqdm scikit-learn

echo ""
echo "✓ Basic packages installed"
echo ""
echo "Ready to run! Execute:"
echo "  python3 01_audio_diarization_starter.py"
echo ""
echo "Note: For advanced speaker diarization, you'll need to install pyannote.audio separately"

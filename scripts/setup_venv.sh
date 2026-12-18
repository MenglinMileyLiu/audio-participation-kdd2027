#!/bin/bash

echo "Creating virtual environment for audio participation project..."
echo "================================================================"

cd /Users/menglinliu/Documents/AI4SocSci/audio_participation

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv

# Activate it
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install packages
echo "Installing required packages..."
echo "This may take a few minutes..."
pip install librosa soundfile numpy pandas matplotlib seaborn tqdm scikit-learn

echo ""
echo "================================================================"
echo "✓ Setup complete!"
echo ""
echo "To use this environment in the future:"
echo "  cd /Users/menglinliu/Documents/AI4SocSci/audio_participation"
echo "  source venv/bin/activate"
echo ""
echo "Now run:"
echo "  python 00_quick_test.py"
echo "================================================================"

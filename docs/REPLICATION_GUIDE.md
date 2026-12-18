# Replication Guide

## Overview

This repository contains code and data for analyzing citizen participation in local government meetings using audio diarization and machine learning classification.

## Project Structure

```
audio-participation/
├── src/                       # Production code
│   ├── diarization/           # Speaker diarization (pyannote.audio)
│   ├── classification/        # MLLM + prosodic classifiers
│   ├── sampling/              # Weighted sampling for labeling
│   ├── labeling/              # Human labeling, IRR, label propagation
│   ├── batch/                 # Batch processing & scraping
│   └── utils/                 # Quick tests
├── experiments/               # MLLM experiment variants (0-shot to 5-shot)
├── scripts/                   # Shell scripts & RA utilities
├── data/                      # Input data (see data/README.md)
├── docs/                      # Documentation
├── output/                    # All analysis outputs (gitignored)
└── venv/                      # Python virtual environment
```

## Prerequisites

### System Requirements
- Python 3.10 or higher
- ffmpeg (for audio processing)
- At least 8GB RAM
- GPU recommended (but not required) for diarization

### Software Dependencies
All Python dependencies are listed in `requirements.txt`:
- pyannote.audio (speaker diarization)
- pandas, numpy (data processing)
- scikit-learn (machine learning)
- google-generativeai (MLLM evaluation)
- Additional dependencies listed in requirements.txt

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/MenglinMileyLiu/audio-participation-kdd2027.git
cd audio-participation
```

### 2. Set Up Virtual Environment
```bash
python3 -m venv venv
source venv/bin/activate  # On Unix/MacOS
# venv\Scripts\activate   # On Windows

pip install -r requirements.txt
```

### 3. Install System Dependencies
```bash
# On MacOS (using Homebrew)
brew install ffmpeg

# On Ubuntu/Debian
sudo apt-get install ffmpeg
```

### 4. Set Up API Keys
```bash
# HuggingFace token (for pyannote diarization model)
export HF_TOKEN='hf_your_token_here'

# Google API key (for Gemini classification)
export GOOGLE_API_KEY='your_key_here'
```

## Replication Steps

### Step 1: Audio Diarization

Perform speaker diarization on meeting audio files:

```bash
# Single meeting diarization
python src/diarization/run_diarization.py \
    --audio-dir /path/to/audio \
    --output-dir output/diarization \
    --single "Meeting Name.mp3"

# Batch processing multiple meetings
python src/diarization/run_diarization.py \
    --audio-dir /path/to/audio \
    --output-dir output/diarization \
    --batch-all
```

**Input**: Raw audio files (MP3, WAV)
**Output**: `output/diarization/{meeting}_pyannote_features.csv`, `{meeting}_pyannote_speaker_summary.csv`
**Duration**: ~5-10 minutes per hour of audio (with GPU)

### Step 2: Weighted Sampling

Generate stratified samples for human labeling:

```bash
python src/sampling/weighted_sampling.py
```

**Input**: Diarization results from Step 1
**Output**: `output/samples_for_labeling/{meeting}_weighted_samples.csv` + audio clips

### Step 3: Human Labeling

Label audio segments as "official" or "citizen":

```bash
python src/labeling/labeling_interface.py
```

**Process**:
1. Research assistants independently label segments
2. Manual adjudication of disagreements
3. Calculate inter-rater reliability (IRR)

### Step 4: Merge Labels and Calculate IRR

```bash
python src/labeling/merge_labels_irr.py
```

**Output**:
- `output/ground_truth/GROUND_TRUTH_*.csv`
- IRR report with Cohen's Kappa

### Step 5: Propagate Speaker Labels

Expand labels to all segments from labeled speakers:

```bash
python src/labeling/propagate_labels.py
```

**Output**: `LABELED_SEGMENTS_*_all_propagated.csv`
**Expansion**: Typically 7-10x increase in labeled data

### Step 6: MLLM Classification

Automated labeling with Google Gemini:

```bash
python src/classification/mllm_labeling_gemini.py
```

**Output**:
- `output/classification/classification_results.csv`
- `output/classification/classification_report.txt`

For experiment variants (0-shot, 4-shot, 5-shot), see `experiments/`.

### Step 7: Train Prosodic Classifiers

Train audio-feature-based classifiers:

```bash
python src/classification/train_prosodic_classifier.py
```

**Output**:
- Trained models in `output/trained_models/`
- Performance metrics and confusion matrices

## Expected Results

### Inter-Rater Reliability
- Agreement: 75-85%
- Cohen's Kappa: 0.4-0.6 (Moderate agreement)

### MLLM Performance (Gemini)
- Expected accuracy: 70-80%
- High confidence predictions: >85%

### Classifier Performance
- Random Forest: 75-85% accuracy
- SVM: 70-80% accuracy
- Logistic Regression: 65-75% accuracy

## Data Privacy Notes

Audio files from city council meetings are public records. However, to protect privacy:
- Full audio files are NOT included in this repository
- Only short audio segments (5-15 seconds) used for validation are included
- All analysis is conducted on de-identified speaker IDs

See `data/README.md` for full data documentation.

## Troubleshooting

### Diarization Errors
```bash
# If pyannote.audio fails to load model:
export HF_TOKEN='your_token_here'
# Make sure you accepted terms at https://huggingface.co/pyannote/speaker-diarization-3.1
```

### Memory Issues
- Reduce batch size in diarization scripts
- Process meetings one at a time instead of batch mode
- Increase swap space if system runs out of RAM

### MLLM API Errors
- Check API key is set correctly (`echo $GOOGLE_API_KEY`)
- Verify internet connection
- Check API rate limits and quotas

## Citation

```bibtex
@article{liu2025audio,
  title={Measuring Citizen Participation in Local Government Using Audio Analysis},
  author={Liu, Menglin},
  year={2025}
}
```

## Contact

For questions or issues, please open a GitHub issue or contact Prof. Menglin Liu.

# MLLM Classification Pipeline - Usage Guide

## Overview

This unified pipeline classifies audio segments from city council meetings using Multimodal Large Language Models (MLLMs) with PoliPrompt principles.

**Key Features:**
- ✅ Single consolidated dataset (`GROUND_TRUTH_CONSOLIDATED.csv`)
- ✅ One classification script for all data
- ✅ Easy to extend with new meetings
- ✅ Automatic checkpoint/resume
- ✅ Cross-city validation built-in

---

## Quick Start

### 1. Classify ALL labeled segments

```bash
source venv/bin/activate
python code/unified_mllm_classification.py
```

This will:
- Load all 402 labeled segments (Chino + Albany)
- Classify using MLLM with 4-shot exemplars
- Save results to `output/mllm_results/`
- Generate performance report

**Expected time:** ~15 minutes (402 segments × 2 sec/segment)

### 2. Classify specific subsets

**By city:**
```bash
# Chino only (356 segments)
python code/unified_mllm_classification.py --city Chino

# Albany only (46 segments)
python code/unified_mllm_classification.py --city Albany
```

**By labeling round:**
```bash
# Round 1 only
python code/unified_mllm_classification.py --round "Round 1"

# Round 2 only
python code/unified_mllm_classification.py --round "Round 2"
```

**By specific meeting:**
```bash
python code/unified_mllm_classification.py --meeting "Albany City Council - Feb. 3, 2020"
```

---

## Data Structure

### Consolidated Ground Truth

**File:** `output/GROUND_TRUTH_CONSOLIDATED.csv`

**Columns:**
- `segment_id`: Unique segment identifier
- `city`: City name (Chino, Albany, etc.)
- `meeting`: Full meeting name/date
- `labeling_round`: Which labeling round (Round 1, Round 2, etc.)
- `speaker_id`: Speaker identifier from diarization
- `final_label`: Human-coded label (`official` or `citizen`)
- `audio_file`: Audio filename
- `audio_path`: Full path to audio file

**Current Data (as of 2025-12-01):**
- Total: 402 segments
- Chino: 356 segments (300 officials, 56 citizens)
- Albany: 46 segments (34 officials, 12 citizens)

---

## Adding New Labeled Data

When you label more meetings, just add rows to `GROUND_TRUTH_CONSOLIDATED.csv`:

### Example workflow:

1. **Diarize new meeting** (e.g., Albany Oct 19, 2020)
2. **Extract and label audio segments**
3. **Add to consolidated CSV:**

```python
import pandas as pd
from pathlib import Path

# Load existing data
consolidated = pd.read_csv("output/GROUND_TRUTH_CONSOLIDATED.csv")

# Load your new labeled data
new_data = pd.read_csv("output/samples_for_labeling/round3_albany_oct19/GROUND_TRUTH_albany_oct19.csv")

# Add metadata
new_data['city'] = 'Albany'
new_data['labeling_round'] = 'Round 3'
new_data['audio_path'] = new_data['audio_file'].apply(
    lambda x: f"output/samples_for_labeling/round3_albany_oct19/audio_clips/{x}"
)

# Combine
updated = pd.concat([consolidated, new_data], ignore_index=True)
updated.to_csv("output/GROUND_TRUTH_CONSOLIDATED.csv", index=False)
```

4. **Re-run classification:**
```bash
python code/unified_mllm_classification.py
```

The script will automatically:
- Skip already-classified segments (checkpoint)
- Only classify the new segments
- Update results with expanded dataset

---

## Output Files

After running classification:

```
output/mllm_results/
├── classification_checkpoint.csv   # Incremental progress (auto-saved)
├── classification_results.csv      # Full results with predictions
└── classification_report.txt       # Performance metrics
```

### Results CSV Columns:
- All ground truth columns +
- `predicted_label`: MLLM prediction
- `confidence`: Confidence level
- `response`: Raw MLLM response
- `agreement`: Boolean (prediction == true label)
- `n_exemplars`: Number of exemplars used

### Report Contents:
- Overall accuracy & Cohen's Kappa
- Confusion matrix
- Per-class precision/recall/F1
- Breakdown by city (if multiple cities)

---

## For Reviewers: Reproducing Results

### Step 1: Setup environment
```bash
# Install dependencies
pip install -r requirements.txt

# Set up Gemini API key (in code/unified_mllm_classification.py)
# Or pass as environment variable
```

### Step 2: Verify data
```bash
# Check consolidated ground truth
python -c "
import pandas as pd
df = pd.read_csv('output/GROUND_TRUTH_CONSOLIDATED.csv')
print(df.groupby('city')['final_label'].value_counts().unstack(fill_value=0))
"
```

Expected output:
```
final_label  citizen  official
city
Albany            12        34
Chino             56       300
```

### Step 3: Run classification
```bash
source venv/bin/activate
python code/unified_mllm_classification.py
```

### Step 4: View results
```bash
cat output/mllm_results/classification_report.txt
```

---

## Checkpoint & Resume

The script automatically saves progress after EVERY segment.

**If interrupted:**
```bash
# Just re-run - it will skip already-done segments
python code/unified_mllm_classification.py
```

**To start fresh:**
```bash
# Delete checkpoint to re-classify everything
rm output/mllm_results/classification_checkpoint.csv
python code/unified_mllm_classification.py
```

---

## Technical Details

### MLLM Configuration
- **Model:** gemini-2.5-flash (multimodal audio understanding)
- **Few-shot learning:** 4 exemplars (2 officials, 2 citizens)
- **Exemplar selection:** Leave-one-out (test segment excluded from pool)
- **Rate limiting:** 2 seconds between API calls

### PoliPrompt Principles Applied
1. **Prompt optimization:** Linguistic markers for officials vs citizens
2. **Dynamic exemplar selection:** Balanced few-shot examples
3. **Domain adaptation:** City council-specific cues

### Performance Metrics
- **Overall accuracy:** % of correct predictions
- **Cohen's Kappa:** Inter-rater agreement (accounts for chance)
- **Per-class F1:** Balanced precision & recall for each class
- **Cross-city validation:** Albany performance tests generalizability

---

## Comparison with Baselines

The unified pipeline makes it easy to compare:

**Text-only baseline:**
- Run: `python code/07_asr_text_baseline.py`
- Uses ASR transcripts + text-only LLM
- Expected: ~79% accuracy, 61% API failure rate

**MLLM approach:**
- Run: `python code/unified_mllm_classification.py`
- Uses direct audio + multimodal LLM
- Expected: ~84% accuracy, <6% failure rate

---

## Citation

If you use this pipeline, please cite:

```bibtex
@article{yourpaper2025,
  title={Measuring Citizen Participation in Local Government Using Multimodal LLMs},
  author={Your Name},
  journal={Journal Name},
  year={2025}
}
```

---

## Support

For questions or issues:
1. Check this README
2. Review code comments in `code/unified_mllm_classification.py`
3. Contact: [your email]

**Last updated:** 2025-12-01

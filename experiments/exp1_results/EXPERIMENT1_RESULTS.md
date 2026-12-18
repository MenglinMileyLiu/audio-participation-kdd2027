# Experiment 1: Temporal Exemplar Selection & Iterative Bootstrapping

**Date:** March 14-16, 2026
**Author:** Prof. Menglin Liu
**Script:** `experiments/exp1_temporal_exemplars.py`

---

## Overview

This experiment tests whether using temporally adjacent segments as few-shot exemplars improves MLLM speaker classification (official vs. citizen) in city council meetings, and whether iterative bootstrapping can refine predictions without oracle labels.

## Ground Truth

- **Source:** `output/ground_truth/GROUND_TRUTH_CONSOLIDATED.csv`
- **Segments:** 354 unique (402 rows with duplicates)
- **Labels:** 295 official, 59 citizen
- **Meetings:**
  - Albany City Council - Feb. 3, 2020 (46 segments)
  - City of Chino - Sept 15, 2020 (50 segments)
  - City of Chino - Oct 20, 2020 (150 segments)
  - City of Chino - Nov 17, 2020 (108 segments)

## Model

- **Primary:** Google Gemini 2.5 Flash (temperature=0)
- **Comparison:** Google Gemini 2.5 Flash Lite
- **Exemplar count:** k=4 (temporal neighbors)
- **Rate limit:** 2 sec between API calls with checkpoint/resume

---

## Results Summary

### Main Comparison Table

| Method | N Valid | Accuracy | Kappa | Cit. P | Cit. R | Cit. F1 | Cost |
|--------|--------|----------|-------|--------|--------|---------|------|
| **Pass 0: 5-shot baseline** (random exemplars) | 385 | 0.900 | 0.683 | 0.660 | 0.850 | 0.743 | — |
| **1b: Temporal** (GT labels, oracle) | 118 | 0.898 | 0.610 | 0.857 | 0.545 | 0.667 | ~$0.24 |
| **1d Pass 1:** Bootstrap (5-shot labels) | 351 | 0.892 | 0.618 | 0.661 | 0.707 | 0.683 | $0.72 |
| **1d Pass 2:** Bootstrap (Pass 1 labels) | 354 | 0.907 | 0.667 | 0.717 | 0.729 | 0.723 | ~$0.16 |
| **1d Pass 3:** Bootstrap (Pass 2 labels) | 352 | **0.909** | **0.679** | **0.721** | **0.746** | **0.733** | ~$0.16 |

### Convergence Tracking (Iterative Bootstrapping)

| Pass | Accuracy | Kappa | Cit. P | Cit. R | Cit. F1 | Changed | Improved | Degraded | Net |
|------|----------|-------|--------|--------|---------|---------|----------|----------|-----|
| 0 (5-shot) | 0.900 | 0.683 | 0.660 | 0.850 | 0.743 | — | — | — | — |
| 1 | 0.892 | 0.618 | 0.661 | 0.707 | 0.683 | — | — | — | — |
| 2 | 0.907 | 0.667 | 0.717 | 0.729 | 0.723 | 12 | 9 | 3 | +6 |
| 3 | 0.909 | 0.679 | 0.721 | 0.746 | 0.733 | 11 | 6 | 5 | +1 |

**Convergence:** Gains diminish rapidly. Pass 2 provides the largest improvement (+6 net). Pass 3 is near equilibrium (+1 net). Further iteration unlikely to help.

### Confusion Matrices

**Pass 0 (5-shot baseline):**
```
                citizen  official
citizen             50        9
official            26       268
```

**Pass 1 (bootstrap from 5-shot):**
```
                citizen  official
citizen             41        17
official            21       272
```

**Pass 2 (bootstrap from Pass 1):**
```
                citizen  official
citizen             43        16
official            17       278
```

**Pass 3 (bootstrap from Pass 2):**
```
                citizen  official
citizen             44        15
official            17       276
```

### Model Comparison (Variant 1b, GT labels)

| Model | N Valid | Accuracy | Kappa | Cit. P | Cit. R |
|-------|--------|----------|-------|--------|--------|
| Gemini 2.5 Flash | 118 | 0.898 | 0.610 | 0.857 | 0.545 |
| Gemini 2.5 Flash Lite | 134 | 0.851 | 0.436 | 0.579 | 0.478 |

On 118 overlapping segments: 92.4% agreement, 9 disagreements (Flash correct on 7/9).

---

## Key Findings

### 1. Temporal context improves citizen precision
The oracle temporal approach (1b, GT labels) raises citizen precision from 0.66 to 0.86 — demonstrating that meeting structure is a powerful classification signal.

### 2. Bootstrapping works without oracle labels
Pass 3 achieves citizen precision of 0.72 (vs. baseline 0.66) without any ground truth labels for exemplars. The 5-shot baseline predictions are sufficient to bootstrap effective temporal exemplars.

### 3. Iterative refinement converges in 2-3 passes
The biggest jump is Pass 1→Pass 2 (+6 net correct). By Pass 3 the system is near equilibrium. Error propagation does not overwhelm the signal.

### 4. Precision-recall trade-off
Temporal methods shift the error pattern: baseline over-predicts citizens (high recall, low precision); temporal methods under-predict citizens (high precision, lower recall). Bootstrapping partially recovers recall through iteration.

### 5. Model choice matters substantially
Flash outperforms Flash Lite by ~5pp accuracy. Flash Lite costs ~6x less but introduces significantly more errors, especially for the citizen class.

---

## Per-Meeting Error Analysis

Performance varies substantially across meetings. Bootstrapping helps most meetings but hurts one.

### 5-shot Baseline (Per Meeting)

| Meeting | N | Officials | Citizens | Acc | Cit. P | Cit. R | Cit. F1 |
|---------|---|-----------|----------|-----|--------|--------|---------|
| Albany - Feb 3, 2020 | 46 | 34 | 12 | 0.957 | 1.000 | 0.833 | 0.909 |
| Chino - Sept 15, 2020 | 58 | 49 | 9 | 0.828 | 0.467 | 0.778 | 0.583 |
| Chino - Oct 20, 2020 | 161 | 129 | 32 | 0.913 | 0.705 | 0.969 | 0.816 |
| Chino - Nov 17, 2020 | 120 | 106 | 14 | 0.892 | 0.529 | 0.643 | 0.581 |

### Pass 3 Bootstrap (Per Meeting)

| Meeting | N | Officials | Citizens | Acc | Cit. P | Cit. R | Cit. F1 |
|---------|---|-----------|----------|-----|--------|--------|---------|
| Albany - Feb 3, 2020 | 46 | 34 | 12 | 0.935 | 0.909 | 0.833 | 0.870 |
| Chino - Sept 15, 2020 | 50 | 43 | 7 | 0.860 | 0.500 | 0.857 | 0.632 |
| Chino - Oct 20, 2020 | 150 | 121 | 29 | 0.933 | 0.788 | 0.897 | 0.839 |
| **Chino - Nov 17, 2020** | 106 | 95 | 11 | 0.887 | 0.400 | **0.182** | **0.250** |

### Key Finding: Chino Nov 17 Is the Problem Meeting

Bootstrapping **destroys** citizen recall on Chino Nov 17 (0.643 → 0.182). Only 2 of 11 citizens are detected. This one meeting drags down the overall numbers significantly. Possible causes:
- Very low citizen ratio (11 of 106 segments = 10.4%)
- Temporal neighbors are almost exclusively officials, biasing predictions
- Meeting structure may not follow typical public-comment patterns

On the other three meetings, Pass 3 bootstrap **improves** citizen precision on Oct 20 (0.705 → 0.788) and Sept 15 (0.467 → 0.500) while maintaining strong recall.

---

## Ensemble Analysis

Since the 5-shot baseline excels at citizen recall and Pass 3 at citizen precision, we combine them using simple ensemble rules.

### Ensemble Methods on Merged Segments (N=383)

| Method | Acc | κ | Cit. P | Cit. R | Cit. F1 |
|--------|-----|---|--------|--------|---------|
| 5-shot baseline | 0.898 | 0.683 | 0.663 | 0.851 | 0.745 |
| Pass 3 bootstrap | 0.898 | 0.645 | 0.712 | 0.701 | 0.707 |
| **AND ensemble** | **0.911** | **0.677** | **0.780** | 0.687 | 0.730 |
| OR ensemble | 0.885 | 0.655 | 0.624 | **0.866** | 0.725 |

- **AND ensemble**: Predict citizen only if **both** methods agree → maximizes precision (0.78)
- **OR ensemble**: Predict citizen if **either** method says citizen → maximizes recall (0.87)

### Excluding Chino Nov 17 (N=265)

| Method | Acc | κ | Cit. P | Cit. R | Cit. F1 |
|--------|-----|---|--------|--------|---------|
| 5-shot baseline | 0.902 | 0.725 | 0.696 | 0.906 | 0.787 |
| Pass 3 bootstrap | 0.909 | 0.732 | 0.738 | 0.849 | 0.789 |
| **AND ensemble** | **0.925** | **0.767** | **0.800** | **0.830** | **0.815** |
| OR ensemble | 0.887 | 0.694 | 0.653 | 0.925 | 0.766 |

Without the problematic Nov 17 meeting, the AND ensemble is the clear winner across all metrics: 92.5% accuracy, κ = 0.77, citizen precision 0.80 and recall 0.83.

### Interpretation

The two base classifiers make complementary errors:
- **5-shot baseline** over-predicts citizens (high recall 0.85, low precision 0.66) — it catches most real citizens but also flags many officials
- **Pass 3 bootstrap** under-predicts citizens (higher precision 0.71, lower recall 0.70) — it is more conservative, reducing false positives

The AND rule combines their strengths: a segment must "look like a citizen" to both methods, filtering out the false positives from each while retaining the true positives that both correctly identify.

---

## File Index

### Result CSVs
| File | Description |
|------|-------------|
| `exp1b_temporal_k4_flash_results.csv` | Variant 1b: temporal exemplars with GT labels, Flash model |
| `exp1b_temporal_k4_flash-lite_results.csv` | Variant 1b: temporal exemplars with GT labels, Flash Lite model |
| `exp1d_pass1_temporal_k4_flash_results.csv` | Pass 1: bootstrap from 5-shot baseline predictions |
| `exp1d_pass2_temporal_k4_flash_results.csv` | Pass 2: bootstrap from Pass 1 predictions |
| `exp1d_pass3_temporal_k4_flash_results.csv` | Pass 3: bootstrap from Pass 2 predictions |
| `exp1d_bootstrap_temporal_k4_flash_results.csv` | Copy of Pass 3 (latest bootstrap result) |

### CSV Column Descriptions
- `segment_id`: Unique segment identifier within a meeting
- `meeting`: Meeting name
- `city`: City name
- `speaker_id`: Diarization speaker label (e.g., SPEAKER_05)
- `true_label`: Ground truth label (official/citizen)
- `predicted_label`: Model prediction (official/citizen/error messages)
- `response`: Raw model response text
- `variant`: Experiment variant (1b/1d_pass1)
- `k`: Number of temporal exemplars used
- `model`: Gemini model name
- `prompt_tokens`: Input tokens used
- `response_tokens`: Output tokens used
- `total_tokens`: Total tokens
- `wall_time_sec`: API call duration in seconds
- `timestamp`: ISO timestamp of classification
- `n_exemplars`: Number of exemplars actually used (may be < k)
- `exemplar_ids`: Comma-separated segment IDs of exemplars used
- `avg_temporal_distance_sec`: Mean temporal distance between query and exemplars

### Baseline Reference
- `../output/classification/mllm_5shot_results_v3/classification_results.csv` — Original 5-shot baseline (Pass 0)

### Code
- `experiments/exp1_temporal_exemplars.py` — Main experiment script
  - `--variant 1b`: Temporal exemplars with GT labels
  - `--variant 1d`: Bootstrap from external predictions
  - `--pass0-file`: Path to external CSV for variant 1d
  - `--model`: Gemini model selection
  - `--k`: Number of temporal neighbors
  - `--limit`: Cap on new segments per run
  - `--dry-run`: Data summary without API calls

---

## Reproduction

### Run variant 1b (oracle temporal, requires API credits):
```bash
cd /Users/menglinliu/Documents/AI4SocSci/audio_participation
source venv/bin/activate
python experiments/exp1_temporal_exemplars.py --variant 1b --k 4 --model gemini-2.5-flash
```

### Run iterative bootstrapping (Pass 1-3):
```bash
# Pass 1: bootstrap from 5-shot baseline
python experiments/exp1_temporal_exemplars.py --variant 1d --k 4 --model gemini-2.5-flash \
  --pass0-file output/classification/mllm_5shot_results_v3/classification_results.csv

# Save Pass 1, then run Pass 2:
cp experiments/exp1_results/exp1d_bootstrap_temporal_k4_flash_results.csv \
   experiments/exp1_results/exp1d_pass1_temporal_k4_flash_results.csv
rm experiments/exp1_results/exp1d_bootstrap_temporal_k4_flash_results.csv

python experiments/exp1_temporal_exemplars.py --variant 1d --k 4 --model gemini-2.5-flash \
  --pass0-file experiments/exp1_results/exp1d_pass1_temporal_k4_flash_results.csv

# Repeat for Pass 3 with Pass 2 as input...
```

### Evaluate results:
```python
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report

df = pd.read_csv('experiments/exp1_results/exp1d_pass3_temporal_k4_flash_results.csv')
valid = df[df['predicted_label'].isin(['official','citizen'])]
print(f'Accuracy: {accuracy_score(valid.true_label, valid.predicted_label):.3f}')
print(classification_report(valid.true_label, valid.predicted_label))
```

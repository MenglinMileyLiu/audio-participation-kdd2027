"""
Unified MLLM Classification Pipeline - 5-Shot Version 3

Changes from v2:
- 4 officials + 1 citizen (matches ~80/20 test set ratio)
- Minimal prompt (same as 0-shot)
- Temperature = 0 (deterministic)

Author: Research Team
Date: 2025-12-07
"""

import pandas as pd
import numpy as np
from pathlib import Path
import google.generativeai as genai
from tqdm import tqdm
import time
from datetime import datetime
import random
import argparse
from sklearn.metrics import cohen_kappa_score, classification_report, confusion_matrix

# ============================================================================
# CONFIGURATION
# ============================================================================

# API Configuration
# Read the key from the environment; never hardcode secrets in source.
#   export GOOGLE_API_KEY=...   (or GEMINI_API_KEY)
import os
GEMINI_API_KEY = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("Set GOOGLE_API_KEY (or GEMINI_API_KEY) in your environment.")
GEMINI_MODEL = "gemini-2.5-flash"

# Paths
GROUND_TRUTH_FILE = Path("output/GROUND_TRUTH_CONSOLIDATED.csv")
OUTPUT_DIR = Path("output/mllm_5shot_results_v3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Checkpoint and results files
CHECKPOINT_FILE = OUTPUT_DIR / "classification_checkpoint.csv"
RESULTS_FILE = OUTPUT_DIR / "classification_results.csv"
REPORT_FILE = OUTPUT_DIR / "classification_report.txt"
EXEMPLAR_LOG_FILE = OUTPUT_DIR / "exemplar_selection_log.csv"

# Experiment parameters
N_OFFICIALS = 4  # 4 official exemplars
N_CITIZENS = 1   # 1 citizen exemplar

# ============================================================================
# MINIMAL PROMPT (same as 0-shot)
# ============================================================================

MINIMAL_PROMPT = """Listen to this audio clip from a city council meeting.

Classify the speaker as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Respond with ONLY ONE WORD: either "official" or "citizen"

Response (one word only):"""

# ============================================================================
# EXEMPLAR SELECTION - FIXED PER CITY (4 officials + 1 citizen)
# ============================================================================

def select_fixed_exemplars_per_city(ground_truth_df: pd.DataFrame):
    """
    Pre-select FIXED exemplars for each city.
    4 officials + 1 citizen per city to match ~80/20 test ratio.

    Args:
        ground_truth_df: DataFrame with all labeled segments

    Returns:
        dict: {city_name: [exemplar_list]}
        pd.DataFrame: Log of which exemplars were selected for each city
    """
    city_exemplars = {}
    exemplar_log = []

    # Get unique cities
    cities = ground_truth_df['city'].unique()

    for city in cities:
        # Get all segments from this city
        city_df = ground_truth_df[ground_truth_df['city'] == city]

        # Separate by label
        officials = city_df[city_df['final_label'] == 'official']
        citizens = city_df[city_df['final_label'] == 'citizen']

        # Select exemplars - interleave for balanced presentation
        selected = []

        # Select 4 officials
        if len(officials) >= N_OFFICIALS:
            selected_officials = officials.sample(n=N_OFFICIALS, random_state=42)
            for _, row in selected_officials.iterrows():
                audio_path = Path(row['audio_path'])
                if audio_path.exists():
                    exemplar = {
                        'audio_path': audio_path,
                        'label': row['final_label'],
                        'segment_id': row['segment_id'],
                        'speaker_id': row['speaker_id'],
                        'city': row['city'],
                        'meeting': row['meeting']
                    }
                    selected.append(exemplar)

                    # Log this exemplar
                    exemplar_log.append({
                        'city': city,
                        'exemplar_type': 'official',
                        'segment_id': row['segment_id'],
                        'speaker_id': row['speaker_id'],
                        'meeting': row['meeting'],
                        'audio_file': row['audio_file']
                    })

        # Select 1 citizen
        if len(citizens) >= N_CITIZENS:
            selected_citizens = citizens.sample(n=N_CITIZENS, random_state=42)
            for _, row in selected_citizens.iterrows():
                audio_path = Path(row['audio_path'])
                if audio_path.exists():
                    exemplar = {
                        'audio_path': audio_path,
                        'label': row['final_label'],
                        'segment_id': row['segment_id'],
                        'speaker_id': row['speaker_id'],
                        'city': row['city'],
                        'meeting': row['meeting']
                    }
                    selected.append(exemplar)

                    # Log this exemplar
                    exemplar_log.append({
                        'city': city,
                        'exemplar_type': 'citizen',
                        'segment_id': row['segment_id'],
                        'speaker_id': row['speaker_id'],
                        'meeting': row['meeting'],
                        'audio_file': row['audio_file']
                    })

        # Interleave: put citizen in the middle of officials
        # Order: official, official, citizen, official, official
        if len(selected) == 5:
            interleaved = [selected[0], selected[1], selected[4], selected[2], selected[3]]
            selected = interleaved

        city_exemplars[city] = selected
        print(f"  {city}: {len([e for e in selected if e['label'] == 'official'])} officials, "
              f"{len([e for e in selected if e['label'] == 'citizen'])} citizens")

    # Convert log to DataFrame
    exemplar_log_df = pd.DataFrame(exemplar_log)

    return city_exemplars, exemplar_log_df

def get_exemplars_for_segment(segment_city: str, segment_id: str, city_exemplars: dict):
    """
    Get the fixed exemplars for a segment's city, excluding the segment itself if it's an exemplar.

    Args:
        segment_city: The city of the test segment
        segment_id: The ID of the test segment
        city_exemplars: Dictionary of pre-selected exemplars per city

    Returns:
        list: Exemplars to use for this segment
    """
    if segment_city not in city_exemplars:
        return []

    # Get the city's exemplars
    exemplars = city_exemplars[segment_city]

    # Exclude the current segment if it happens to be an exemplar (leave-one-out)
    filtered = [e for e in exemplars if e['segment_id'] != segment_id]

    return filtered

# ============================================================================
# GEMINI API
# ============================================================================

def classify_audio_with_exemplars(
    audio_path: Path,
    exemplars: list,
    prompt: str = MINIMAL_PROMPT,
    model_name: str = GEMINI_MODEL,
    api_key: str = GEMINI_API_KEY
):
    """
    Classify audio with few-shot exemplars.
    Temperature = 0 for deterministic output.
    """
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    try:
        # Upload the test audio
        test_audio = genai.upload_file(path=str(audio_path))
        while test_audio.state.name == "PROCESSING":
            time.sleep(0.5)
            test_audio = genai.get_file(test_audio.name)

        # Upload exemplar audios
        exemplar_files = []
        for ex in exemplars:
            ex_audio = genai.upload_file(path=str(ex['audio_path']))
            while ex_audio.state.name == "PROCESSING":
                time.sleep(0.5)
                ex_audio = genai.get_file(ex_audio.name)
            exemplar_files.append((ex_audio, ex['label']))

        # Build content with exemplars
        content = []

        # Add exemplar examples first
        for i, (ex_file, ex_label) in enumerate(exemplar_files):
            content.append(f"Example {i+1} - This speaker is: {ex_label}")
            content.append(ex_file)

        # Add the test segment
        content.append("\nNow classify this audio segment:")
        content.append(test_audio)
        content.append(prompt)

        # Generate response with temperature=0 for deterministic output
        generation_config = genai.types.GenerationConfig(
            temperature=0.0,
        )
        response = model.generate_content(content, generation_config=generation_config)
        response_text = response.text.strip().lower()

        # Extract label
        if 'citizen' in response_text:
            label = 'citizen'
        elif 'official' in response_text:
            label = 'official'
        else:
            label = 'unknown'

        confidence = 'high'

        # Clean up files
        genai.delete_file(test_audio.name)
        for ex_file, _ in exemplar_files:
            genai.delete_file(ex_file.name)

        return label, confidence, response_text

    except Exception as e:
        print(f"\nError processing {audio_path}: {e}")
        return 'error', 'low', str(e)

# ============================================================================
# MAIN EVALUATION
# ============================================================================

def run_unified_classification(city_filter=None, meeting_filter=None, round_filter=None):
    """
    Run classification on consolidated dataset.
    Can filter by city, meeting, or labeling round.
    """
    print("="*80)
    print("UNIFIED MLLM CLASSIFICATION PIPELINE - 5-SHOT V3")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Model: {GEMINI_MODEL}")
    print(f"  Temperature: 0.0 (deterministic)")
    print(f"  Exemplars: {N_OFFICIALS} officials + {N_CITIZENS} citizen (ratio-matched)")
    print(f"  Prompt: Minimal (same as 0-shot)")
    print(f"  Ground truth file: {GROUND_TRUTH_FILE}")

    if city_filter:
        print(f"  City filter: {city_filter}")
    if meeting_filter:
        print(f"  Meeting filter: {meeting_filter}")
    if round_filter:
        print(f"  Round filter: {round_filter}")
    print()

    # Load consolidated ground truth
    ground_truth = pd.read_csv(GROUND_TRUTH_FILE)
    print(f"Loaded {len(ground_truth)} total labeled segments")
    print(f"  By City:")
    print(ground_truth.groupby('city')['final_label'].value_counts().unstack(fill_value=0))
    print()

    # Pre-select fixed exemplars for each city BEFORE filtering
    print("Selecting fixed exemplars per city (4 officials + 1 citizen):")
    city_exemplars, exemplar_log = select_fixed_exemplars_per_city(ground_truth)

    # Save exemplar log
    exemplar_log.to_csv(EXEMPLAR_LOG_FILE, index=False)
    print(f"\nExemplar selection saved to: {EXEMPLAR_LOG_FILE}")
    print()

    # Apply filters if specified
    if city_filter:
        ground_truth = ground_truth[ground_truth['city'] == city_filter]
    if meeting_filter:
        ground_truth = ground_truth[ground_truth['meeting'] == meeting_filter]
    if round_filter:
        ground_truth = ground_truth[ground_truth['labeling_round'] == round_filter]

    print(f"Test set after filters: {len(ground_truth)} segments")
    print(f"  Officials: {(ground_truth['final_label'] == 'official').sum()}")
    print(f"  Citizens: {(ground_truth['final_label'] == 'citizen').sum()}")
    print()

    # Check for existing checkpoint
    if CHECKPOINT_FILE.exists():
        results_df = pd.read_csv(CHECKPOINT_FILE)
        print(f"Resuming from checkpoint: {len(results_df)} segments already processed")
        processed_ids = set(zip(results_df['segment_id'], results_df['city'], results_df['meeting']))
    else:
        results_df = pd.DataFrame()
        processed_ids = set()

    # Process test set
    print(f"\nTotal segments to classify (after skipping existing): {len(ground_truth) - len(processed_ids)}")
    print("Starting classification...")
    print()

    for idx, row in tqdm(ground_truth.iterrows(), total=len(ground_truth), desc="Classifying"):
        # Skip if already processed (check combination of segment_id, city, meeting)
        segment_key = (row['segment_id'], row['city'], row['meeting'])
        if segment_key in processed_ids:
            continue

        audio_path = Path(row['audio_path'])
        if not audio_path.exists():
            print(f"\nWarning: Audio file not found: {audio_path}")
            continue

        # Get exemplars for this segment
        exemplars = get_exemplars_for_segment(row['city'], row['segment_id'], city_exemplars)

        # Classify with exemplars
        pred_label, confidence, response = classify_audio_with_exemplars(
            audio_path,
            exemplars,
            MINIMAL_PROMPT
        )

        # Store result
        result = {
            'segment_id': row['segment_id'],
            'city': row['city'],
            'meeting': row['meeting'],
            'labeling_round': row['labeling_round'],
            'speaker_id': row['speaker_id'],
            'true_label': row['final_label'],
            'predicted_label': pred_label,
            'confidence': confidence,
            'response': response,
            'agreement': pred_label == row['final_label'],
            'audio_file': row['audio_file'],
            'n_exemplars': len(exemplars)
        }

        # Append to results
        results_df = pd.concat([results_df, pd.DataFrame([result])], ignore_index=True)

        # Save checkpoint after each segment
        results_df.to_csv(CHECKPOINT_FILE, index=False)

        # Rate limiting
        time.sleep(2)

    # Save final results
    results_df.to_csv(RESULTS_FILE, index=False)

    # Calculate metrics
    valid_results = results_df[results_df['predicted_label'].isin(['official', 'citizen'])]

    print("\n" + "="*80)
    print("RESULTS")
    print("="*80)
    print(f"\nTest Sample Size: {len(ground_truth)}")
    print(f"Valid Predictions: {len(valid_results)} ({len(valid_results)/len(ground_truth):.1%})")
    print()

    accuracy = valid_results['agreement'].mean()
    kappa = cohen_kappa_score(valid_results['true_label'], valid_results['predicted_label'])

    print(f"Overall Agreement: {accuracy:.1%}")
    print(f"Cohen's Kappa: {kappa:.3f}")
    print()

    print("Confusion Matrix:")
    cm = confusion_matrix(valid_results['true_label'], valid_results['predicted_label'],
                         labels=['official', 'citizen'])
    print("                Predicted")
    print("                Official  Citizen")
    print(f"True Official   {cm[0][0]:8d}  {cm[0][1]:7d}")
    print(f"     Citizen    {cm[1][0]:8d}  {cm[1][1]:7d}")
    print()

    print("Classification Report:")
    report = classification_report(valid_results['true_label'], valid_results['predicted_label'])
    print(report)

    # Breakdown by city if multiple cities
    if len(valid_results['city'].unique()) > 1:
        print("\n" + "="*80)
        print("RESULTS BY CITY")
        print("="*80)
        for city in valid_results['city'].unique():
            city_results = valid_results[valid_results['city'] == city]
            city_accuracy = city_results['agreement'].mean()
            print(f"\n{city}:")
            print(f"  Segments: {len(city_results)}")
            print(f"  Accuracy: {city_accuracy:.1%}")

    # Save report
    with open(REPORT_FILE, 'w') as f:
        f.write("="*80 + "\n")
        f.write("UNIFIED MLLM CLASSIFICATION REPORT - 5-SHOT V3\n")
        f.write("="*80 + "\n\n")
        f.write("Configuration:\n")
        f.write(f"  Model: {GEMINI_MODEL}\n")
        f.write(f"  Temperature: 0.0\n")
        f.write(f"  Exemplars: {N_OFFICIALS} officials + {N_CITIZENS} citizen\n")
        f.write(f"  Prompt: Minimal (same as 0-shot)\n\n")
        f.write(f"Test Sample Size: {len(ground_truth)}\n")
        f.write(f"Valid Predictions: {len(valid_results)} ({len(valid_results)/len(ground_truth):.1%})\n\n")
        f.write(f"Overall Agreement: {accuracy:.1%}\n")
        f.write(f"Cohen's Kappa: {kappa:.3f}\n\n")
        f.write("Confusion Matrix:\n")
        f.write("                Predicted\n")
        f.write("                Official  Citizen\n")
        f.write(f"True Official   {cm[0][0]:8d}  {cm[0][1]:7d}\n")
        f.write(f"     Citizen    {cm[1][0]:8d}  {cm[1][1]:7d}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    print(f"\nResults saved to: {RESULTS_FILE}")
    print(f"Report saved to: {REPORT_FILE}")

    return results_df

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Unified MLLM Classification Pipeline - 5-Shot V3')
    parser.add_argument('--city', type=str, help='Filter by city (e.g., "Chino", "Albany")')
    parser.add_argument('--meeting', type=str, help='Filter by meeting name')
    parser.add_argument('--round', type=str, help='Filter by labeling round (e.g., "Round 1", "Round 2")')

    args = parser.parse_args()

    random.seed(42)
    results = run_unified_classification(
        city_filter=args.city,
        meeting_filter=args.meeting,
        round_filter=args.round
    )
    print("\n Done! Classification complete!")

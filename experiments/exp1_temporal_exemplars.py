#!/usr/bin/env python3
"""
Experiment 1: Temporal Exemplar Selection for MLLM Classification

Tests whether temporally adjacent exemplars from the same meeting improve
classification of city council meeting speakers (official vs citizen).

Variants:
  1a: Random exemplars from same meeting (GT labels) — baseline
  1b: Temporal neighbors with ground truth labels — oracle upper bound
  1c: Two-pass bootstrapped — Pass 0 zero-shot, Pass 1 temporal with Pass 0 labels

Usage:
  python exp1_temporal_exemplars.py --variant all --k 4
  python exp1_temporal_exemplars.py --variant 1b --k 4 --dry-run
  python exp1_temporal_exemplars.py --variant 1c --k 2
"""

import os
import sys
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
# SECTION 1: CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEFAULT_MODEL = "gemini-2.5-flash"

# Pricing per 1M tokens (USD) — used for cost estimation in reports
MODEL_PRICING = {
    "gemini-2.5-flash": {"audio_input": 1.00, "text_input": 0.15, "output": 2.50},
    "gemini-2.5-flash-lite": {"audio_input": 0.30, "text_input": 0.075, "output": 0.40},
}

GROUND_TRUTH_FILE = (
    PROJECT_ROOT / "output" / "ground_truth" / "GROUND_TRUTH_CONSOLIDATED.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "exp1_results"

# GT meeting name → diarization features file
DIARIZATION_MAP = {
    "City of Chino - Sept 15, 2020": (
        PROJECT_ROOT
        / "output"
        / "diarization"
        / "pyannote"
        / "City of Chino Council Meeting - September 15, 2020_pyannote_features.csv"
    ),
    "City of Chino - Oct 20, 2020": (
        PROJECT_ROOT
        / "output"
        / "diarization"
        / "City of Chino Council Meeting - October 20, 2020_pyannote_features.csv"
    ),
    "City of Chino - Nov 17, 2020": (
        PROJECT_ROOT
        / "output"
        / "diarization"
        / "City of Chino Council Meeting - November 17, 2020_pyannote_features.csv"
    ),
    "Albany City Council - Feb. 3, 2020": (
        PROJECT_ROOT
        / "output"
        / "diarization"
        / "pyannote"
        / "Albany City Council - Feb. 3, 2020_pyannote_features.csv"
    ),
}

PROMPT = """Listen to this audio clip from a city council meeting.

Classify the speaker as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Respond with ONLY ONE WORD: either "official" or "citizen"

Response (one word only):"""


# ============================================================================
# SECTION 2: DATA LOADING
# ============================================================================


def load_ground_truth():
    """Load GT CSV, deduplicate on (segment_id, meeting), verify audio paths."""
    df = pd.read_csv(GROUND_TRUTH_FILE)
    n_raw = len(df)
    df = df.drop_duplicates(subset=["segment_id", "meeting"]).reset_index(drop=True)
    print(f"Ground truth: {n_raw} rows -> {len(df)} unique segments")

    # Resolve audio paths relative to project root
    df["audio_path_full"] = df["audio_path"].apply(lambda p: str(PROJECT_ROOT / p))
    n_missing = sum(1 for p in df["audio_path_full"] if not Path(p).exists())
    if n_missing:
        print(f"  Warning: {n_missing} audio files not found")

    print(f"  Labels: {dict(df['final_label'].value_counts())}")
    print(f"  Meetings: {sorted(df['meeting'].unique())}")
    return df


def load_temporal_data():
    """Load diarization CSVs to get segment_id -> (start_time, end_time) per meeting."""
    temporal = {}
    for meeting, path in DIARIZATION_MAP.items():
        if not path.exists():
            print(f"  Warning: diarization file not found for '{meeting}'")
            continue
        diar_df = pd.read_csv(path, usecols=["segment_id", "start_time", "end_time"])
        temporal[meeting] = diar_df
        print(f"  {meeting}: {len(diar_df)} diarization segments")
    return temporal


def merge_temporal_data(gt_df, temporal_data):
    """Join GT with temporal data on (segment_id, meeting). Sort by time within meetings."""
    temporal_rows = []
    for meeting, tdf in temporal_data.items():
        tdf = tdf.copy()
        tdf["meeting"] = meeting
        temporal_rows.append(tdf[["segment_id", "meeting", "start_time", "end_time"]])

    if temporal_rows:
        temporal_combined = pd.concat(temporal_rows, ignore_index=True)
        gt_df["segment_id"] = gt_df["segment_id"].astype(int)
        temporal_combined["segment_id"] = temporal_combined["segment_id"].astype(int)
        gt_df = gt_df.merge(
            temporal_combined, on=["segment_id", "meeting"], how="left"
        )
    else:
        gt_df["start_time"] = np.nan
        gt_df["end_time"] = np.nan

    n_with_time = gt_df["start_time"].notna().sum()
    print(f"Temporal merge: {n_with_time}/{len(gt_df)} segments have start_time")

    gt_df = gt_df.sort_values(["meeting", "start_time"]).reset_index(drop=True)
    return gt_df


# ============================================================================
# SECTION 3: EXEMPLAR SELECTION
# ============================================================================


def select_random_exemplars(query_idx, data, k, seed_offset=42):
    """Select k random exemplars from same meeting, excluding same speaker and self."""
    query = data.iloc[query_idx]
    pool = data[
        (data["meeting"] == query["meeting"])
        & (data.index != query_idx)
        & (data["speaker_id"] != query["speaker_id"])
    ]

    if len(pool) == 0:
        return pd.DataFrame()

    k_actual = min(k, len(pool))
    return pool.sample(n=k_actual, random_state=seed_offset + query_idx)


def select_temporal_exemplars(query_idx, data, k):
    """Select k nearest temporal neighbors from same meeting, excluding same speaker."""
    query = data.iloc[query_idx]
    query_time = query["start_time"]

    if pd.isna(query_time):
        return pd.DataFrame()

    pool = data[
        (data["meeting"] == query["meeting"])
        & (data.index != query_idx)
        & (data["speaker_id"] != query["speaker_id"])
        & (data["start_time"].notna())
    ]

    if len(pool) == 0:
        return pd.DataFrame()

    pool = pool.copy()
    pool["_time_dist"] = (pool["start_time"] - query_time).abs()
    pool = pool.sort_values("_time_dist")
    result = pool.head(min(k, len(pool)))
    return result.drop(columns=["_time_dist"])


# ============================================================================
# SECTION 4: CLASSIFICATION (Gemini API)
# ============================================================================


def _extract_usage(response):
    """Extract token usage from Gemini response. Returns dict with token counts."""
    usage = {"prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0}
    try:
        meta = response.usage_metadata
        usage["prompt_tokens"] = getattr(meta, "prompt_token_count", 0) or 0
        usage["response_tokens"] = getattr(meta, "candidates_token_count", 0) or 0
        usage["total_tokens"] = usage["prompt_tokens"] + usage["response_tokens"]
    except Exception:
        pass
    return usage


def classify_with_exemplars(query_audio_path, exemplars_with_labels, model_name=DEFAULT_MODEL):
    """
    Classify audio with few-shot exemplars using Gemini.
    exemplars_with_labels: list of (audio_path_str, label_str) tuples.
    Returns (predicted_label, response_text, usage_dict, wall_time_sec).
    """
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name)

    t0 = time.time()
    try:
        # Upload query audio
        test_audio = genai.upload_file(path=query_audio_path)
        while test_audio.state.name == "PROCESSING":
            time.sleep(0.5)
            test_audio = genai.get_file(test_audio.name)

        # Upload exemplar audios
        exemplar_files = []
        for ex_path, ex_label in exemplars_with_labels:
            ex_audio = genai.upload_file(path=ex_path)
            while ex_audio.state.name == "PROCESSING":
                time.sleep(0.5)
                ex_audio = genai.get_file(ex_audio.name)
            exemplar_files.append((ex_audio, ex_label))

        # Build content: exemplars then query
        content = []
        for i, (ex_file, ex_label) in enumerate(exemplar_files):
            content.append(f"Example {i+1} - This speaker is: {ex_label}")
            content.append(ex_file)
        content.append("\nNow classify this audio segment:")
        content.append(test_audio)
        content.append(PROMPT)

        config = genai.types.GenerationConfig(temperature=0.0)
        response = model.generate_content(content, generation_config=config)
        wall_time = time.time() - t0
        response_text = response.text.strip().lower()
        usage = _extract_usage(response)

        # Parse label
        if "citizen" in response_text:
            label = "citizen"
        elif "official" in response_text:
            label = "official"
        else:
            label = "unknown"

        # Cleanup uploaded files
        genai.delete_file(test_audio.name)
        for ex_file, _ in exemplar_files:
            genai.delete_file(ex_file.name)

        return label, response_text, usage, wall_time

    except Exception as e:
        wall_time = time.time() - t0
        print(f"\n  Error: {e}")
        return "error", str(e), {"prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0}, wall_time


def classify_zero_shot(query_audio_path, model_name=DEFAULT_MODEL):
    """Classify audio with zero-shot (no exemplars).
    Returns (label, response_text, usage_dict, wall_time_sec)."""
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name)

    t0 = time.time()
    try:
        test_audio = genai.upload_file(path=query_audio_path)
        while test_audio.state.name == "PROCESSING":
            time.sleep(0.5)
            test_audio = genai.get_file(test_audio.name)

        content = [test_audio, PROMPT]
        config = genai.types.GenerationConfig(temperature=0.0)
        response = model.generate_content(content, generation_config=config)
        wall_time = time.time() - t0
        response_text = response.text.strip().lower()
        usage = _extract_usage(response)

        if "citizen" in response_text:
            label = "citizen"
        elif "official" in response_text:
            label = "official"
        else:
            label = "unknown"

        genai.delete_file(test_audio.name)
        return label, response_text, usage, wall_time

    except Exception as e:
        wall_time = time.time() - t0
        print(f"\n  Error: {e}")
        return "error", str(e), {"prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0}, wall_time


# ============================================================================
# SECTION 5: EXPERIMENT RUNNER
# ============================================================================


def get_result_file(variant, k, model_name=DEFAULT_MODEL):
    """Get the result CSV path for a given variant, k, and model."""
    # Short model suffix: "gemini-2.5-flash" -> "flash", "gemini-2.5-flash-lite" -> "flash-lite"
    model_suffix = model_name.replace("gemini-2.5-", "")
    filenames = {
        "1a": f"exp1a_random_k{k}_{model_suffix}_results.csv",
        "1b": f"exp1b_temporal_k{k}_{model_suffix}_results.csv",
        "1c_pass0": f"exp1c_pass0_zeroshot_{model_suffix}_results.csv",
        "1c_pass1": f"exp1c_pass1_temporal_k{k}_{model_suffix}_results.csv",
        "1d_pass1": f"exp1d_bootstrap_temporal_k{k}_{model_suffix}_results.csv",
    }
    return OUTPUT_DIR / filenames[variant]


def load_checkpoint(result_file):
    """Load existing results for checkpoint/resume. Filters out error rows so they get retried."""
    if result_file.exists():
        df = pd.read_csv(result_file)
        # Only keep successfully classified rows — errors will be retried
        df = df[df["predicted_label"].isin(["official", "citizen", "unknown"])].copy()
        processed = set(
            zip(df["segment_id"].astype(int), df["meeting"])
        )
        return df, processed
    return pd.DataFrame(), set()


def save_checkpoint(results_list, result_file):
    """Save results list to CSV."""
    pd.DataFrame(results_list).to_csv(result_file, index=False)


def _build_result_row(row, pred_label, response, variant, k,
                      exemplars=None, extra=None,
                      usage=None, wall_time=None, model_name=None):
    """Build a result dict for one classified segment."""
    result = {
        "segment_id": int(row["segment_id"]),
        "meeting": row["meeting"],
        "city": row["city"],
        "speaker_id": row["speaker_id"],
        "true_label": row["final_label"],
        "predicted_label": pred_label,
        "response": response,
        "variant": variant,
        "k": k,
        "model": model_name or DEFAULT_MODEL,
        "prompt_tokens": usage["prompt_tokens"] if usage else 0,
        "response_tokens": usage["response_tokens"] if usage else 0,
        "total_tokens": usage["total_tokens"] if usage else 0,
        "wall_time_sec": round(wall_time, 2) if wall_time else 0,
        "timestamp": datetime.now().isoformat(),
    }
    if exemplars is not None and len(exemplars) > 0:
        result["n_exemplars"] = len(exemplars)
        result["exemplar_ids"] = ",".join(
            str(int(e["segment_id"])) for _, e in exemplars.iterrows()
        )
        if "start_time" in exemplars.columns and pd.notna(row.get("start_time")):
            avg_dist = (
                (exemplars["start_time"] - row["start_time"]).abs().mean()
            )
            result["avg_temporal_distance_sec"] = round(avg_dist, 1)
    if extra:
        result.update(extra)
    return result


def _prepare_exemplar_list(exemplars, label_column="final_label"):
    """Convert exemplar DataFrame rows to [(audio_path, label), ...] list."""
    ex_list = []
    for _, ex_row in exemplars.iterrows():
        ex_path = ex_row["audio_path_full"]
        if Path(ex_path).exists():
            ex_list.append((ex_path, ex_row[label_column]))
    return ex_list


def run_variant_1a(data, k, model_name=DEFAULT_MODEL, limit=0):
    """Variant 1a: Random exemplars from same meeting, GT labels."""
    print(f"\n{'='*70}")
    print(f"VARIANT 1a: Random exemplars from same meeting (k={k}, model={model_name})")
    if limit:
        print(f"  Limit: {limit} new segments")
    print(f"{'='*70}")

    result_file = get_result_file("1a", k, model_name)
    existing_df, processed = load_checkpoint(result_file)
    results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming: {len(processed)} already processed")

    new_count = 0
    for idx in tqdm(range(len(data)), desc="1a"):
        if limit and new_count >= limit:
            print(f"\n  Reached limit of {limit} new segments")
            break

        row = data.iloc[idx]
        key = (int(row["segment_id"]), row["meeting"])
        if key in processed:
            continue

        audio_path = row["audio_path_full"]
        if not Path(audio_path).exists():
            continue

        exemplars = select_random_exemplars(idx, data, k)
        if len(exemplars) == 0:
            continue

        ex_list = _prepare_exemplar_list(exemplars)
        if not ex_list:
            continue

        pred_label, response, usage, wall_time = classify_with_exemplars(
            audio_path, ex_list, model_name=model_name
        )
        results.append(
            _build_result_row(row, pred_label, response, "1a", k, exemplars,
                              usage=usage, wall_time=wall_time, model_name=model_name)
        )
        new_count += 1

        save_checkpoint(results, result_file)
        time.sleep(2)

    print(f"Variant 1a: {len(results)} results ({new_count} new) -> {result_file}")
    return pd.DataFrame(results)


def run_variant_1b(data, k, model_name=DEFAULT_MODEL, limit=0):
    """Variant 1b: Temporal neighbors with GT labels (oracle)."""
    print(f"\n{'='*70}")
    print(f"VARIANT 1b: Temporal neighbors with GT labels (k={k}, model={model_name})")
    if limit:
        print(f"  Limit: {limit} new segments")
    print(f"{'='*70}")

    result_file = get_result_file("1b", k, model_name)
    existing_df, processed = load_checkpoint(result_file)
    results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming: {len(processed)} already processed")

    new_count = 0
    for idx in tqdm(range(len(data)), desc="1b"):
        if limit and new_count >= limit:
            print(f"\n  Reached limit of {limit} new segments")
            break

        row = data.iloc[idx]
        key = (int(row["segment_id"]), row["meeting"])
        if key in processed:
            continue

        audio_path = row["audio_path_full"]
        if not Path(audio_path).exists():
            continue

        exemplars = select_temporal_exemplars(idx, data, k)
        if len(exemplars) == 0:
            continue

        ex_list = _prepare_exemplar_list(exemplars)
        if not ex_list:
            continue

        pred_label, response, usage, wall_time = classify_with_exemplars(
            audio_path, ex_list, model_name=model_name
        )
        results.append(
            _build_result_row(row, pred_label, response, "1b", k, exemplars,
                              usage=usage, wall_time=wall_time, model_name=model_name)
        )
        new_count += 1

        save_checkpoint(results, result_file)
        time.sleep(2)

    print(f"Variant 1b: {len(results)} results ({new_count} new) -> {result_file}")
    return pd.DataFrame(results)


def run_variant_1c(data, k, model_name=DEFAULT_MODEL, limit=0):
    """Variant 1c: Two-pass. Pass 0 = zero-shot, Pass 1 = temporal + Pass 0 labels."""

    # --- Pass 0: Zero-shot ---
    print(f"\n{'='*70}")
    print(f"VARIANT 1c PASS 0: Zero-shot classification (model={model_name})")
    if limit:
        print(f"  Limit: {limit} new segments per pass")
    print(f"{'='*70}")

    pass0_file = get_result_file("1c_pass0", k, model_name)
    existing_df, processed = load_checkpoint(pass0_file)
    pass0_results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming Pass 0: {len(processed)} already processed")

    new_count = 0
    for idx in tqdm(range(len(data)), desc="1c-P0"):
        if limit and new_count >= limit:
            print(f"\n  Reached limit of {limit} new segments")
            break

        row = data.iloc[idx]
        key = (int(row["segment_id"]), row["meeting"])
        if key in processed:
            continue

        audio_path = row["audio_path_full"]
        if not Path(audio_path).exists():
            continue

        pred_label, response, usage, wall_time = classify_zero_shot(
            audio_path, model_name=model_name
        )
        pass0_results.append(
            _build_result_row(row, pred_label, response, "1c_pass0", k,
                              usage=usage, wall_time=wall_time, model_name=model_name)
        )
        new_count += 1

        save_checkpoint(pass0_results, pass0_file)
        time.sleep(2)

    pass0_df = pd.DataFrame(pass0_results)
    print(f"Pass 0: {len(pass0_df)} results")

    # --- Build Pass 0 label lookup ---
    pass0_labels = {}
    for _, r in pass0_df.iterrows():
        pass0_labels[(int(r["segment_id"]), r["meeting"])] = r["predicted_label"]

    # --- Pass 1: Temporal neighbors with Pass 0 predicted labels ---
    print(f"\n{'='*70}")
    print(f"VARIANT 1c PASS 1: Temporal neighbors with Pass 0 labels (k={k}, model={model_name})")
    print(f"{'='*70}")

    pass1_file = get_result_file("1c_pass1", k, model_name)
    existing_df, processed = load_checkpoint(pass1_file)
    pass1_results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming Pass 1: {len(processed)} already processed")

    # Augment data with pass0 predicted labels for exemplar use
    data_with_p0 = data.copy()
    data_with_p0["pass0_label"] = data_with_p0.apply(
        lambda r: pass0_labels.get(
            (int(r["segment_id"]), r["meeting"]), "official"
        ),
        axis=1,
    )

    new_count = 0
    for idx in tqdm(range(len(data_with_p0)), desc="1c-P1"):
        if limit and new_count >= limit:
            print(f"\n  Reached limit of {limit} new segments")
            break

        row = data_with_p0.iloc[idx]
        key = (int(row["segment_id"]), row["meeting"])
        if key in processed:
            continue

        audio_path = row["audio_path_full"]
        if not Path(audio_path).exists():
            continue

        exemplars = select_temporal_exemplars(idx, data_with_p0, k)
        if len(exemplars) == 0:
            continue

        # Use Pass 0 predicted labels instead of GT
        ex_list = []
        for _, ex_row in exemplars.iterrows():
            ex_path = ex_row["audio_path_full"]
            ex_label = ex_row["pass0_label"]
            if Path(ex_path).exists() and ex_label in ("official", "citizen"):
                ex_list.append((ex_path, ex_label))

        if not ex_list:
            continue

        pred_label, response, usage, wall_time = classify_with_exemplars(
            audio_path, ex_list, model_name=model_name
        )
        results_row = _build_result_row(
            row, pred_label, response, "1c_pass1", k, exemplars,
            usage=usage, wall_time=wall_time, model_name=model_name
        )
        pass1_results.append(results_row)
        new_count += 1

        save_checkpoint(pass1_results, pass1_file)
        time.sleep(2)

    pass1_df = pd.DataFrame(pass1_results)
    print(f"Pass 1: {len(pass1_df)} results")

    return pass0_df, pass1_df


def run_variant_1d(data, k, pass0_csv, model_name=DEFAULT_MODEL, limit=0):
    """Variant 1d: Bootstrap from external predictions (e.g. 5-shot baseline).
    Uses an external CSV's predicted_label as exemplar labels for temporal neighbors.
    """
    print(f"\n{'='*70}")
    print(f"VARIANT 1d: Temporal neighbors with external Pass 0 labels (k={k}, model={model_name})")
    print(f"  External Pass 0: {pass0_csv}")
    if limit:
        print(f"  Limit: {limit} new segments")
    print(f"{'='*70}")

    # Load external predictions
    ext_df = pd.read_csv(pass0_csv)
    ext_df = ext_df.drop_duplicates(subset=["segment_id", "meeting"])
    pass0_labels = {}
    for _, r in ext_df.iterrows():
        pred = r.get("predicted_label", "official")
        if pred in ("official", "citizen"):
            pass0_labels[(int(r["segment_id"]), r["meeting"])] = pred

    valid_ext = sum(1 for v in pass0_labels.values() if v in ("official", "citizen"))
    print(f"  Loaded {valid_ext} valid external predictions")

    # Output file
    result_file = get_result_file("1d_pass1", k, model_name)
    existing_df, processed = load_checkpoint(result_file)
    results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming: {len(processed)} already processed")

    # Augment data with external predicted labels
    data_ext = data.copy()
    data_ext["pass0_label"] = data_ext.apply(
        lambda r: pass0_labels.get(
            (int(r["segment_id"]), r["meeting"]), "official"
        ),
        axis=1,
    )

    new_count = 0
    for idx in tqdm(range(len(data_ext)), desc="1d"):
        if limit and new_count >= limit:
            print(f"\n  Reached limit of {limit} new segments")
            break

        row = data_ext.iloc[idx]
        key = (int(row["segment_id"]), row["meeting"])
        if key in processed:
            continue

        audio_path = row["audio_path_full"]
        if not Path(audio_path).exists():
            continue

        exemplars = select_temporal_exemplars(idx, data_ext, k)
        if len(exemplars) == 0:
            continue

        # Use external Pass 0 predicted labels
        ex_list = []
        for _, ex_row in exemplars.iterrows():
            ex_path = ex_row["audio_path_full"]
            ex_label = ex_row["pass0_label"]
            if Path(ex_path).exists() and ex_label in ("official", "citizen"):
                ex_list.append((ex_path, ex_label))

        if not ex_list:
            continue

        pred_label, response, usage, wall_time = classify_with_exemplars(
            audio_path, ex_list, model_name=model_name
        )
        results.append(
            _build_result_row(row, pred_label, response, "1d_pass1", k, exemplars,
                              usage=usage, wall_time=wall_time, model_name=model_name)
        )
        new_count += 1

        save_checkpoint(results, result_file)
        time.sleep(2)

    print(f"Variant 1d: {len(results)} results ({new_count} new) -> {result_file}")
    return pd.DataFrame(results)


# ============================================================================
# SECTION 6: EVALUATION
# ============================================================================


def estimate_cost(total_input_tokens, total_output_tokens, model_name=DEFAULT_MODEL):
    """Estimate USD cost from token counts. Uses audio_input rate as conservative estimate."""
    pricing = MODEL_PRICING.get(model_name, MODEL_PRICING[DEFAULT_MODEL])
    cost = (
        total_input_tokens / 1_000_000 * pricing["audio_input"]
        + total_output_tokens / 1_000_000 * pricing["output"]
    )
    return round(cost, 4)


def evaluate_results(results_df, label):
    """Compute and print metrics for one variant. Returns metrics dict."""
    if results_df is None or len(results_df) == 0:
        print(f"  {label}: No results")
        return {}

    valid = results_df[
        results_df["predicted_label"].isin(["official", "citizen"])
    ].copy()

    if len(valid) == 0:
        print(f"  {label}: No valid predictions")
        return {}

    accuracy = (valid["true_label"] == valid["predicted_label"]).mean()
    kappa = cohen_kappa_score(valid["true_label"], valid["predicted_label"])
    cm = confusion_matrix(
        valid["true_label"], valid["predicted_label"],
        labels=["official", "citizen"],
    )
    report = classification_report(
        valid["true_label"], valid["predicted_label"],
        labels=["official", "citizen"], output_dict=True,
    )

    # Cost and time metrics
    total_input = int(valid["prompt_tokens"].sum()) if "prompt_tokens" in valid.columns else 0
    total_output = int(valid["response_tokens"].sum()) if "response_tokens" in valid.columns else 0
    total_wall = valid["wall_time_sec"].sum() if "wall_time_sec" in valid.columns else 0
    model_used = valid["model"].iloc[0] if "model" in valid.columns else DEFAULT_MODEL
    cost_usd = estimate_cost(total_input, total_output, model_used)

    print(f"\n--- {label} ---")
    print(f"  Valid predictions: {len(valid)}/{len(results_df)}")
    print(f"  Accuracy:  {accuracy:.3f}")
    print(f"  Cohen's k: {kappa:.3f}")
    print(f"  Confusion matrix:")
    print(f"                  Predicted")
    print(f"                  Official  Citizen")
    print(f"  True Official   {cm[0][0]:8d}  {cm[0][1]:7d}")
    print(f"       Citizen    {cm[1][0]:8d}  {cm[1][1]:7d}")
    print(
        f"  Official  - P: {report['official']['precision']:.3f}"
        f"  R: {report['official']['recall']:.3f}"
        f"  F1: {report['official']['f1-score']:.3f}"
    )
    print(
        f"  Citizen   - P: {report['citizen']['precision']:.3f}"
        f"  R: {report['citizen']['recall']:.3f}"
        f"  F1: {report['citizen']['f1-score']:.3f}"
    )
    print(f"  Model: {model_used}")
    print(f"  Wall time: {total_wall/60:.1f} min ({total_wall/len(valid):.1f} sec/segment)")
    print(f"  Tokens: {total_input:,} input + {total_output:,} output = {total_input+total_output:,} total")
    print(f"  Estimated cost: ${cost_usd:.4f}")

    return {
        "variant": label,
        "n_segments": len(valid),
        "accuracy": round(accuracy, 4),
        "kappa": round(kappa, 4),
        "official_precision": round(report["official"]["precision"], 4),
        "official_recall": round(report["official"]["recall"], 4),
        "citizen_precision": round(report["citizen"]["precision"], 4),
        "citizen_recall": round(report["citizen"]["recall"], 4),
        "citizen_f1": round(report["citizen"]["f1-score"], 4),
        "model": model_used,
        "wall_time_min": round(total_wall / 60, 2),
        "sec_per_segment": round(total_wall / len(valid), 2),
        "total_input_tokens": total_input,
        "total_output_tokens": total_output,
        "cost_usd": cost_usd,
    }


def compare_variants(all_metrics):
    """Print and save side-by-side comparison of all variants."""
    if not all_metrics:
        return None

    comp_df = pd.DataFrame(all_metrics)

    print(f"\n{'='*70}")
    print("EXPERIMENT 1 - COMPARISON")
    print(f"{'='*70}")
    print(comp_df.to_string(index=False))

    comp_file = OUTPUT_DIR / "experiment1_comparison.csv"
    comp_df.to_csv(comp_file, index=False)
    print(f"\nComparison saved to: {comp_file}")
    return comp_df


def write_report(all_metrics, data, k, model_name=DEFAULT_MODEL):
    """Write full experiment report to text file."""
    report_file = OUTPUT_DIR / "experiment1_report.txt"

    with open(report_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("EXPERIMENT 1: TEMPORAL EXEMPLAR SELECTION\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Temperature: 0.0\n")
        f.write(f"k (exemplars): {k}\n")
        f.write(f"Total segments: {len(data)}\n")
        pricing = MODEL_PRICING.get(model_name, MODEL_PRICING[DEFAULT_MODEL])
        f.write(f"Pricing: ${pricing['audio_input']}/M audio input, "
                f"${pricing['output']}/M output tokens\n\n")

        f.write("Segments per meeting:\n")
        for meeting in sorted(data["meeting"].unique()):
            m_data = data[data["meeting"] == meeting]
            n_time = m_data["start_time"].notna().sum()
            f.write(f"  {meeting}: {len(m_data)} segments ({n_time} with temporal data)\n")
        f.write("\n")

        f.write("Label distribution:\n")
        for label in ["official", "citizen"]:
            n = (data["final_label"] == label).sum()
            f.write(f"  {label}: {n} ({n/len(data):.1%})\n")
        f.write("\n")

        if all_metrics:
            comp_df = pd.DataFrame(all_metrics)

            # Classification metrics table
            class_cols = ["variant", "n_segments", "accuracy", "kappa",
                          "citizen_precision", "citizen_recall", "citizen_f1"]
            f.write("Classification metrics:\n")
            f.write(comp_df[[c for c in class_cols if c in comp_df.columns]].to_string(index=False))
            f.write("\n\n")

            # Cost & time table
            cost_cols = ["variant", "model", "wall_time_min", "sec_per_segment",
                         "total_input_tokens", "total_output_tokens", "cost_usd"]
            available_cost_cols = [c for c in cost_cols if c in comp_df.columns]
            if len(available_cost_cols) > 1:
                f.write("Cost & computation:\n")
                f.write(comp_df[available_cost_cols].to_string(index=False))
                f.write("\n\n")

                total_cost = sum(m.get("cost_usd", 0) for m in all_metrics)
                total_time = sum(m.get("wall_time_min", 0) for m in all_metrics)
                f.write(f"Total cost (all variants): ${total_cost:.4f}\n")
                f.write(f"Total wall time (all variants): {total_time:.1f} min\n\n")

            # Highlight citizen precision improvements
            metrics_by_variant = {m["variant"]: m for m in all_metrics}
            baseline_key = next(
                (vk for vk in metrics_by_variant if "1a" in vk), None
            )
            if baseline_key:
                baseline_cp = metrics_by_variant[baseline_key]["citizen_precision"]
                for vk, m in metrics_by_variant.items():
                    if vk != baseline_key:
                        delta = m["citizen_precision"] - baseline_cp
                        f.write(
                            f"Citizen precision delta ({vk} vs {baseline_key}): "
                            f"{delta:+.4f}\n"
                        )

        f.write("\n" + "=" * 70 + "\n")

    print(f"Report saved to: {report_file}")


# ============================================================================
# SECTION 7: DRY RUN
# ============================================================================


def dry_run(data, k):
    """Print data summary and example exemplar selections without API calls."""
    print(f"\n{'='*70}")
    print(f"DRY RUN - Data Summary (k={k})")
    print(f"{'='*70}")

    print(f"\nTotal segments: {len(data)}")
    print(f"Segments with start_time: {data['start_time'].notna().sum()}")

    print(f"\nSegments per meeting:")
    for meeting in sorted(data["meeting"].unique()):
        m_data = data[data["meeting"] == meeting]
        n_time = m_data["start_time"].notna().sum()
        print(f"  {meeting}: {len(m_data)} total, {n_time} with temporal data")
        print(f"    Labels: {dict(m_data['final_label'].value_counts())}")
        if n_time > 0:
            t_min = m_data["start_time"].min()
            t_max = m_data["start_time"].max()
            print(
                f"    Time range: {t_min:.1f}s - {t_max:.1f}s "
                f"({(t_max - t_min) / 60:.1f} min)"
            )

    # Example exemplar selections: 3 segments per meeting
    print(f"\nExample exemplar selections (k={k}):")
    for meeting in sorted(data["meeting"].unique()):
        m_indices = data[data["meeting"] == meeting].index.tolist()
        if not m_indices:
            continue

        # Pick early, middle, late
        if len(m_indices) >= 3:
            samples = [
                m_indices[0],
                m_indices[len(m_indices) // 2],
                m_indices[-1],
            ]
        else:
            samples = m_indices

        print(f"\n  Meeting: {meeting}")
        for idx in samples:
            row = data.iloc[idx]
            st = row.get("start_time")
            st_str = f"{st:.1f}s" if pd.notna(st) else "N/A"
            print(
                f"\n    Query: seg={int(row['segment_id'])}, "
                f"speaker={row['speaker_id']}, "
                f"label={row['final_label']}, time={st_str}"
            )

            # Random exemplars
            rand_ex = select_random_exemplars(idx, data, k)
            if len(rand_ex) > 0:
                rl = dict(rand_ex["final_label"].value_counts())
                print(f"    Random ({len(rand_ex)}): {rl}")
            else:
                print(f"    Random: none available")

            # Temporal exemplars
            temp_ex = select_temporal_exemplars(idx, data, k)
            if len(temp_ex) > 0:
                tl = dict(temp_ex["final_label"].value_counts())
                avg_d = (temp_ex["start_time"] - row["start_time"]).abs().mean()
                print(f"    Temporal ({len(temp_ex)}): {tl}, avg dist={avg_d:.1f}s")
            else:
                print(f"    Temporal: none available")

    # Summary statistics for temporal distances
    print(f"\nTemporal distance statistics (k={k}):")
    for meeting in sorted(data["meeting"].unique()):
        m_data = data[data["meeting"] == meeting]
        m_indices = m_data[m_data["start_time"].notna()].index.tolist()
        dists = []
        for idx in m_indices:
            temp_ex = select_temporal_exemplars(idx, data, k)
            if len(temp_ex) > 0:
                row = data.iloc[idx]
                avg_d = (temp_ex["start_time"] - row["start_time"]).abs().mean()
                dists.append(avg_d)
        if dists:
            print(
                f"  {meeting}: "
                f"mean={np.mean(dists):.1f}s, "
                f"median={np.median(dists):.1f}s, "
                f"max={np.max(dists):.1f}s"
            )


# ============================================================================
# SECTION 8: MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 1: Temporal Exemplar Selection for MLLM Classification"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="all",
        choices=["1a", "1b", "1c", "1d", "all"],
        help="Which variant to run (default: all)",
    )
    parser.add_argument(
        "--pass0-file",
        type=str,
        default=None,
        help="External CSV with Pass 0 predictions for variant 1d (must have segment_id, meeting, predicted_label)",
    )
    parser.add_argument(
        "--k", type=int, default=4, help="Number of exemplars (default: 4)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        choices=list(MODEL_PRICING.keys()),
        help=f"Gemini model to use (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Max segments to classify (0 = all, default: 0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print data summary without making API calls",
    )
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load and prepare data
    print("Loading ground truth...")
    gt = load_ground_truth()

    print("\nLoading temporal data...")
    temporal = load_temporal_data()

    print("\nMerging temporal data...")
    data = merge_temporal_data(gt, temporal)

    if args.dry_run:
        dry_run(data, args.k)
        return

    # Verify API key
    if not GEMINI_API_KEY:
        print(
            "Error: GEMINI_API_KEY not set. "
            "Export it as an environment variable before running."
        )
        sys.exit(1)

    # Run experiments
    model_name = args.model
    print(f"\nUsing model: {model_name}")
    pricing = MODEL_PRICING[model_name]
    print(f"Pricing: ${pricing['audio_input']}/M audio input, ${pricing['output']}/M output")

    all_metrics = []
    variants = ["1a", "1b", "1c"] if args.variant == "all" else [args.variant]

    seg_limit = args.limit

    for variant in variants:
        if variant == "1a":
            results = run_variant_1a(data, args.k, model_name=model_name, limit=seg_limit)
            m = evaluate_results(results, f"1a_random_k{args.k}")
            if m:
                all_metrics.append(m)

        elif variant == "1b":
            results = run_variant_1b(data, args.k, model_name=model_name, limit=seg_limit)
            m = evaluate_results(results, f"1b_temporal_k{args.k}")
            if m:
                all_metrics.append(m)

        elif variant == "1d":
            pass0_csv = args.pass0_file
            if not pass0_csv:
                print("Error: --pass0-file is required for variant 1d")
                sys.exit(1)
            results = run_variant_1d(data, args.k, pass0_csv,
                                     model_name=model_name, limit=seg_limit)
            m = evaluate_results(results, f"1d_bootstrap_k{args.k}")
            if m:
                all_metrics.append(m)

        elif variant == "1c":
            pass0_df, pass1_df = run_variant_1c(data, args.k, model_name=model_name, limit=seg_limit)
            m0 = evaluate_results(pass0_df, "1c_pass0_zeroshot")
            m1 = evaluate_results(pass1_df, f"1c_pass1_temporal_k{args.k}")
            if m0:
                all_metrics.append(m0)
            if m1:
                all_metrics.append(m1)

    if len(all_metrics) > 1:
        compare_variants(all_metrics)

    write_report(all_metrics, data, args.k, model_name=model_name)
    print("\nExperiment 1 complete!")


if __name__ == "__main__":
    main()

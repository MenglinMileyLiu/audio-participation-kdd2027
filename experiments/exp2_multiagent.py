#!/usr/bin/env python3
"""
Experiment 2: Multi-Agent Deliberation (Minimal Version) — Layer 1 Window Classification

Tests whether sending neighbor *audio* (not just labels) in a single prompt
yields better classification than the bootstrapping approach from Experiment 1.

Variants:
  2a: Window-3 classification (no labels) — send 3 consecutive audio clips,
      classify the middle speaker
  2b: Window-3 with neighbor labels (hybrid) — same as 2a but also provide
      Pass 3 bootstrap labels for neighbor segments

Usage:
  python exp2_multiagent.py --variant all --dry-run
  python exp2_multiagent.py --variant 2a --limit 10
  python exp2_multiagent.py --variant 2b --pass3-file experiments/exp1_results/exp1d_pass3_temporal_k4_flash_results.csv
  python exp2_multiagent.py --variant all --window 5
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

# Pricing per 1M tokens (USD)
MODEL_PRICING = {
    "gemini-2.5-flash": {"audio_input": 1.00, "text_input": 0.15, "output": 2.50},
    "gemini-2.5-flash-lite": {"audio_input": 0.30, "text_input": 0.075, "output": 0.40},
}

GROUND_TRUTH_FILE = (
    PROJECT_ROOT / "output" / "ground_truth" / "GROUND_TRUTH_CONSOLIDATED.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "exp2_results"

WINDOW_SIZE = 3  # Default: 1 before + query + 1 after

# GT meeting name -> diarization features file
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

# ============================================================================
# SECTION 2: DATA LOADING (reused from exp1)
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
# SECTION 3: WINDOW SELECTION
# ============================================================================


def select_window(query_idx, data, window_size=3):
    """
    Select a chronological window of segments around the query.

    For window_size=3: find the 1 closest segment before and 1 after the query
    (by start_time, same meeting, different speaker_id).

    Returns: list of (row, position_str) tuples in chronological order,
             where position_str is "before", "query", or "after".
             The query segment is always included.
    """
    query = data.iloc[query_idx]
    query_time = query["start_time"]
    query_meeting = query["meeting"]
    query_speaker = query["speaker_id"]

    if pd.isna(query_time):
        return [(query, "query")]

    # Get all segments from same meeting with temporal data, excluding self
    pool = data[
        (data["meeting"] == query_meeting)
        & (data.index != query_idx)
        & (data["speaker_id"] != query_speaker)
        & (data["start_time"].notna())
    ].copy()

    if len(pool) == 0:
        return [(query, "query")]

    n_neighbors = window_size - 1  # e.g., 2 for window_size=3
    n_before = n_neighbors // 2
    n_after = n_neighbors - n_before

    # Split into before and after the query
    before = pool[pool["start_time"] < query_time].sort_values(
        "start_time", ascending=False
    )
    after = pool[pool["start_time"] > query_time].sort_values(
        "start_time", ascending=True
    )

    # Select closest neighbors
    selected_before = before.head(n_before)
    selected_after = after.head(n_after)

    # Handle edge cases: if not enough before, take more after (and vice versa)
    shortfall_before = n_before - len(selected_before)
    shortfall_after = n_after - len(selected_after)

    if shortfall_before > 0 and len(after) > n_after:
        extra_after = after.iloc[n_after : n_after + shortfall_before]
        selected_after = pd.concat([selected_after, extra_after])

    if shortfall_after > 0 and len(before) > n_before:
        extra_before = before.iloc[n_before : n_before + shortfall_after]
        selected_before = pd.concat([selected_before, extra_before])

    # Build chronological window
    window = []
    for _, row in selected_before.sort_values("start_time").iterrows():
        window.append((row, "before"))
    window.append((query, "query"))
    for _, row in selected_after.sort_values("start_time").iterrows():
        window.append((row, "after"))

    return window


# ============================================================================
# SECTION 4: CLASSIFICATION (Gemini API)
# ============================================================================

PROMPT_2A = """You are listening to {n} consecutive audio clips from a city council meeting, in chronological order.

{audio_descriptions}

Based on the meeting context and audio characteristics, classify the TARGET speaker ({target_label}) as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Respond with ONLY ONE WORD: either "official" or "citizen"

Response (one word only):"""

PROMPT_2B = """You are listening to {n} consecutive audio clips from a city council meeting, in chronological order.

{audio_descriptions}

Based on the meeting context, the neighboring classifications, and audio characteristics, classify the TARGET speaker ({target_label}) as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Respond with ONLY ONE WORD: either "official" or "citizen"

Response (one word only):"""


def _extract_usage(response):
    """Extract token usage from Gemini response."""
    usage = {"prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0}
    try:
        meta = response.usage_metadata
        usage["prompt_tokens"] = getattr(meta, "prompt_token_count", 0) or 0
        usage["response_tokens"] = getattr(meta, "candidates_token_count", 0) or 0
        usage["total_tokens"] = usage["prompt_tokens"] + usage["response_tokens"]
    except Exception:
        pass
    return usage


def _parse_label(response_text):
    """Parse official/citizen/unknown from response text."""
    text = response_text.strip().lower()
    if "citizen" in text:
        return "citizen"
    elif "official" in text:
        return "official"
    return "unknown"


def classify_window_no_labels(window, model_name=DEFAULT_MODEL):
    """
    Variant 2a: Classify the query segment using neighbor audio context only.

    window: list of (row, position_str) tuples in chronological order.
    Returns (predicted_label, response_text, usage_dict, wall_time_sec).
    """
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name)

    t0 = time.time()
    uploaded_files = []
    try:
        # Upload all audio files in chronological order
        audio_files = []
        for row, position in window:
            audio_path = row["audio_path_full"]
            if not Path(audio_path).exists():
                continue
            f = genai.upload_file(path=audio_path)
            while f.state.name == "PROCESSING":
                time.sleep(0.5)
                f = genai.get_file(f.name)
            uploaded_files.append(f)
            audio_files.append((f, position))

        if not audio_files:
            return "error", "no audio files available", {
                "prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0
            }, time.time() - t0

        # Build content: interleave audio files with text descriptions
        content = []
        descriptions = []
        target_label = None
        for i, (audio_file, position) in enumerate(audio_files):
            audio_num = f"Audio {i + 1}"
            if position == "query":
                desc = f"{audio_num}: [TARGET - classify this speaker]"
                target_label = audio_num
            elif position == "before":
                desc = f"{audio_num}: [before the target speaker]"
            else:
                desc = f"{audio_num}: [after the target speaker]"
            descriptions.append(desc)
            content.append(desc)
            content.append(audio_file)

        prompt = PROMPT_2A.format(
            n=len(audio_files),
            audio_descriptions="\n".join(descriptions),
            target_label=target_label or "Audio 2",
        )
        content.append(prompt)

        config = genai.types.GenerationConfig(temperature=0.0)
        response = model.generate_content(content, generation_config=config)
        wall_time = time.time() - t0
        response_text = response.text.strip().lower()
        usage = _extract_usage(response)
        label = _parse_label(response_text)

        # Cleanup
        for f in uploaded_files:
            try:
                genai.delete_file(f.name)
            except Exception:
                pass

        return label, response_text, usage, wall_time

    except Exception as e:
        wall_time = time.time() - t0
        print(f"\n  Error: {e}")
        for f in uploaded_files:
            try:
                genai.delete_file(f.name)
            except Exception:
                pass
        return "error", str(e), {
            "prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0
        }, wall_time


def classify_window_with_labels(window, neighbor_labels, model_name=DEFAULT_MODEL):
    """
    Variant 2b: Classify the query segment using neighbor audio + their Pass 3 labels.

    window: list of (row, position_str) tuples in chronological order.
    neighbor_labels: dict mapping (segment_id, meeting) -> predicted_label from Pass 3.
    Returns (predicted_label, response_text, usage_dict, wall_time_sec).
    """
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(model_name)

    t0 = time.time()
    uploaded_files = []
    try:
        # Upload all audio files
        audio_files = []
        for row, position in window:
            audio_path = row["audio_path_full"]
            if not Path(audio_path).exists():
                continue
            f = genai.upload_file(path=audio_path)
            while f.state.name == "PROCESSING":
                time.sleep(0.5)
                f = genai.get_file(f.name)
            uploaded_files.append(f)
            audio_files.append((f, row, position))

        if not audio_files:
            return "error", "no audio files available", {
                "prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0
            }, time.time() - t0

        # Build content with labels for neighbors
        content = []
        descriptions = []
        labels_provided = []
        target_label = None
        for i, (audio_file, row, position) in enumerate(audio_files):
            audio_num = f"Audio {i + 1}"
            if position == "query":
                desc = f"{audio_num}: [TARGET - classify this speaker]"
                target_label = audio_num
            else:
                key = (int(row["segment_id"]), row["meeting"])
                p3_label = neighbor_labels.get(key, "unknown")
                labels_provided.append(p3_label)
                direction = "before" if position == "before" else "after"
                desc = f"{audio_num}: [This speaker was classified as: {p3_label}] ({direction} the target)"
            descriptions.append(desc)
            content.append(desc)
            content.append(audio_file)

        prompt = PROMPT_2B.format(
            n=len(audio_files),
            audio_descriptions="\n".join(descriptions),
            target_label=target_label or "Audio 2",
        )
        content.append(prompt)

        config = genai.types.GenerationConfig(temperature=0.0)
        response = model.generate_content(content, generation_config=config)
        wall_time = time.time() - t0
        response_text = response.text.strip().lower()
        usage = _extract_usage(response)
        label = _parse_label(response_text)

        # Cleanup
        for f in uploaded_files:
            try:
                genai.delete_file(f.name)
            except Exception:
                pass

        return label, response_text, usage, wall_time, labels_provided

    except Exception as e:
        wall_time = time.time() - t0
        print(f"\n  Error: {e}")
        for f in uploaded_files:
            try:
                genai.delete_file(f.name)
            except Exception:
                pass
        return "error", str(e), {
            "prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0
        }, wall_time, []


# ============================================================================
# SECTION 5: EXPERIMENT RUNNER
# ============================================================================


def get_result_file(variant, window_size, model_name=DEFAULT_MODEL):
    """Get the result CSV path for a given variant, window size, and model."""
    model_suffix = model_name.replace("gemini-2.5-", "")
    filenames = {
        "2a": f"exp2a_window{window_size}_{model_suffix}_results.csv",
        "2b": f"exp2b_window{window_size}_{model_suffix}_results.csv",
    }
    return OUTPUT_DIR / filenames[variant]


def load_checkpoint(result_file):
    """Load existing results for checkpoint/resume. Filters out error rows for retry."""
    if result_file.exists():
        df = pd.read_csv(result_file)
        df = df[df["predicted_label"].isin(["official", "citizen", "unknown"])].copy()
        processed = set(
            zip(df["segment_id"].astype(int), df["meeting"])
        )
        return df, processed
    return pd.DataFrame(), set()


def save_checkpoint(results_list, result_file):
    """Save results list to CSV."""
    pd.DataFrame(results_list).to_csv(result_file, index=False)


def _build_result_row(row, pred_label, response, variant, window_size,
                      window=None, neighbor_labels_provided=None,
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
        "window_size": window_size,
        "model": model_name or DEFAULT_MODEL,
        "prompt_tokens": usage["prompt_tokens"] if usage else 0,
        "response_tokens": usage["response_tokens"] if usage else 0,
        "total_tokens": usage["total_tokens"] if usage else 0,
        "wall_time_sec": round(wall_time, 2) if wall_time else 0,
        "timestamp": datetime.now().isoformat(),
    }

    if window is not None:
        # Record neighbor info
        neighbor_ids = []
        positions = []
        for w_row, pos in window:
            positions.append(pos)
            if pos != "query":
                neighbor_ids.append(str(int(w_row["segment_id"])))
        result["neighbor_ids"] = ",".join(neighbor_ids)
        result["window_positions"] = ",".join(positions)

        # Compute avg temporal distance for neighbors
        if pd.notna(row.get("start_time")):
            dists = []
            for w_row, pos in window:
                if pos != "query" and pd.notna(w_row.get("start_time")):
                    dists.append(abs(w_row["start_time"] - row["start_time"]))
            if dists:
                result["avg_temporal_distance_sec"] = round(np.mean(dists), 1)

    if neighbor_labels_provided is not None:
        result["neighbor_labels"] = ",".join(neighbor_labels_provided)
    else:
        result["neighbor_labels"] = ""

    return result


def run_variant_2a(data, window_size, model_name=DEFAULT_MODEL, limit=0):
    """Variant 2a: Window classification with neighbor audio only (no labels)."""
    print(f"\n{'='*70}")
    print(f"VARIANT 2a: Window-{window_size} classification, no labels (model={model_name})")
    if limit:
        print(f"  Limit: {limit} new segments")
    print(f"{'='*70}")

    result_file = get_result_file("2a", window_size, model_name)
    existing_df, processed = load_checkpoint(result_file)
    results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming: {len(processed)} already processed")

    new_count = 0
    for idx in tqdm(range(len(data)), desc="2a"):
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

        window = select_window(idx, data, window_size)

        pred_label, response, usage, wall_time = classify_window_no_labels(
            window, model_name=model_name
        )
        results.append(
            _build_result_row(
                row, pred_label, response, "2a", window_size, window=window,
                usage=usage, wall_time=wall_time, model_name=model_name,
            )
        )
        new_count += 1

        save_checkpoint(results, result_file)
        time.sleep(2)

    print(f"Variant 2a: {len(results)} results ({new_count} new) -> {result_file}")
    return pd.DataFrame(results)


def run_variant_2b(data, window_size, pass3_labels, model_name=DEFAULT_MODEL, limit=0):
    """Variant 2b: Window classification with neighbor audio + Pass 3 labels."""
    print(f"\n{'='*70}")
    print(f"VARIANT 2b: Window-{window_size} + Pass 3 labels (model={model_name})")
    if limit:
        print(f"  Limit: {limit} new segments")
    print(f"{'='*70}")

    result_file = get_result_file("2b", window_size, model_name)
    existing_df, processed = load_checkpoint(result_file)
    results = existing_df.to_dict("records") if len(existing_df) > 0 else []
    if processed:
        print(f"Resuming: {len(processed)} already processed")

    new_count = 0
    for idx in tqdm(range(len(data)), desc="2b"):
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

        window = select_window(idx, data, window_size)

        result = classify_window_with_labels(
            window, pass3_labels, model_name=model_name
        )
        pred_label, response, usage, wall_time, labels_provided = result

        results.append(
            _build_result_row(
                row, pred_label, response, "2b", window_size, window=window,
                neighbor_labels_provided=labels_provided,
                usage=usage, wall_time=wall_time, model_name=model_name,
            )
        )
        new_count += 1

        save_checkpoint(results, result_file)
        time.sleep(2)

    print(f"Variant 2b: {len(results)} results ({new_count} new) -> {result_file}")
    return pd.DataFrame(results)


# ============================================================================
# SECTION 6: EVALUATION (reused from exp1)
# ============================================================================


def estimate_cost(total_input_tokens, total_output_tokens, model_name=DEFAULT_MODEL):
    """Estimate USD cost from token counts."""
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

    # Per-meeting breakdown
    print(f"\n  Per-meeting breakdown:")
    for meeting in sorted(valid["meeting"].unique()):
        m = valid[valid["meeting"] == meeting]
        m_acc = (m["true_label"] == m["predicted_label"]).mean()
        m_report = classification_report(
            m["true_label"], m["predicted_label"],
            labels=["official", "citizen"], output_dict=True, zero_division=0,
        )
        n_off = (m["true_label"] == "official").sum()
        n_cit = (m["true_label"] == "citizen").sum()
        print(
            f"    {meeting}: N={len(m)} (off={n_off}, cit={n_cit}), "
            f"Acc={m_acc:.3f}, "
            f"Cit.P={m_report['citizen']['precision']:.3f}, "
            f"Cit.R={m_report['citizen']['recall']:.3f}, "
            f"Cit.F1={m_report['citizen']['f1-score']:.3f}"
        )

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


def compare_variants(all_metrics, exp1_results_dir=None):
    """Print and save side-by-side comparison of all variants, including exp1 baselines."""
    if not all_metrics:
        return None

    # Try to load exp1 results for comparison
    exp1_dir = exp1_results_dir or (PROJECT_ROOT / "experiments" / "exp1_results")
    baseline_files = {
        "5-shot baseline": PROJECT_ROOT / "output" / "classification" / "mllm_5shot_results_v3" / "classification_results.csv",
        "Pass 3 bootstrap": exp1_dir / "exp1d_pass3_temporal_k4_flash_results.csv",
    }

    exp1_metrics = []
    for label, fpath in baseline_files.items():
        if fpath.exists():
            df = pd.read_csv(fpath)
            valid = df[df["predicted_label"].isin(["official", "citizen"])].copy()
            if len(valid) > 0:
                acc = (valid["true_label"] == valid["predicted_label"]).mean()
                kap = cohen_kappa_score(valid["true_label"], valid["predicted_label"])
                rep = classification_report(
                    valid["true_label"], valid["predicted_label"],
                    labels=["official", "citizen"], output_dict=True,
                )
                exp1_metrics.append({
                    "variant": label,
                    "n_segments": len(valid),
                    "accuracy": round(acc, 4),
                    "kappa": round(kap, 4),
                    "citizen_precision": round(rep["citizen"]["precision"], 4),
                    "citizen_recall": round(rep["citizen"]["recall"], 4),
                    "citizen_f1": round(rep["citizen"]["f1-score"], 4),
                })

    combined = exp1_metrics + all_metrics
    comp_df = pd.DataFrame(combined)

    print(f"\n{'='*70}")
    print("EXPERIMENT 2 - COMPARISON (with Exp 1 baselines)")
    print(f"{'='*70}")
    display_cols = ["variant", "n_segments", "accuracy", "kappa",
                    "citizen_precision", "citizen_recall", "citizen_f1"]
    available = [c for c in display_cols if c in comp_df.columns]
    print(comp_df[available].to_string(index=False))

    comp_file = OUTPUT_DIR / "experiment2_comparison.csv"
    comp_df.to_csv(comp_file, index=False)
    print(f"\nComparison saved to: {comp_file}")
    return comp_df


def write_report(all_metrics, data, window_size, model_name=DEFAULT_MODEL):
    """Write experiment report to text file."""
    report_file = OUTPUT_DIR / "experiment2_report.txt"

    with open(report_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("EXPERIMENT 2: MULTI-AGENT DELIBERATION (LAYER 1)\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Temperature: 0.0\n")
        f.write(f"Window size: {window_size}\n")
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

        f.write("Design:\n")
        f.write("  2a: Send window audio only (no neighbor labels)\n")
        f.write("  2b: Send window audio + Pass 3 bootstrap labels for neighbors\n\n")

        if all_metrics:
            comp_df = pd.DataFrame(all_metrics)
            class_cols = ["variant", "n_segments", "accuracy", "kappa",
                          "citizen_precision", "citizen_recall", "citizen_f1"]
            f.write("Classification metrics:\n")
            f.write(comp_df[[c for c in class_cols if c in comp_df.columns]].to_string(index=False))
            f.write("\n\n")

            cost_cols = ["variant", "model", "wall_time_min", "sec_per_segment",
                         "total_input_tokens", "total_output_tokens", "cost_usd"]
            available = [c for c in cost_cols if c in comp_df.columns]
            if len(available) > 1:
                f.write("Cost & computation:\n")
                f.write(comp_df[available].to_string(index=False))
                f.write("\n\n")

                total_cost = sum(m.get("cost_usd", 0) for m in all_metrics)
                total_time = sum(m.get("wall_time_min", 0) for m in all_metrics)
                f.write(f"Total cost (all variants): ${total_cost:.4f}\n")
                f.write(f"Total wall time (all variants): {total_time:.1f} min\n")

        f.write("\n" + "=" * 70 + "\n")

    print(f"Report saved to: {report_file}")


# ============================================================================
# SECTION 7: DRY RUN & MAIN
# ============================================================================


def dry_run(data, window_size, pass3_labels=None):
    """Print data summary and example window compositions without API calls."""
    print(f"\n{'='*70}")
    print(f"DRY RUN - Data Summary (window_size={window_size})")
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
            print(f"    Time range: {t_min:.1f}s - {t_max:.1f}s ({(t_max - t_min) / 60:.1f} min)")

    # Example window compositions: 5 segments across meetings
    print(f"\nExample window compositions (window_size={window_size}):")
    examples_shown = 0
    for meeting in sorted(data["meeting"].unique()):
        m_data = data[data["meeting"] == meeting]
        m_indices = m_data[m_data["start_time"].notna()].index.tolist()
        if not m_indices:
            continue

        # Pick early, middle, late (up to ~5 total across meetings)
        if len(m_indices) >= 3:
            samples = [m_indices[0], m_indices[len(m_indices) // 2]]
            if examples_shown < 3:
                samples.append(m_indices[-1])
        else:
            samples = m_indices[:1]

        print(f"\n  Meeting: {meeting}")
        for idx in samples:
            if examples_shown >= 5:
                break
            row = data.iloc[idx]
            st = row.get("start_time")
            st_str = f"{st:.1f}s" if pd.notna(st) else "N/A"
            print(
                f"\n    Query: seg={int(row['segment_id'])}, "
                f"speaker={row['speaker_id']}, "
                f"label={row['final_label']}, time={st_str}"
            )

            window = select_window(idx, data, window_size)
            for w_row, pos in window:
                w_st = w_row.get("start_time")
                w_st_str = f"{w_st:.1f}s" if pd.notna(w_st) else "N/A"
                audio_exists = Path(w_row["audio_path_full"]).exists()
                p3_label = ""
                if pass3_labels and pos != "query":
                    key = (int(w_row["segment_id"]), w_row["meeting"])
                    p3_label = f", pass3={pass3_labels.get(key, 'N/A')}"
                marker = " <<<" if pos == "query" else ""
                print(
                    f"      [{pos:6s}] seg={int(w_row['segment_id'])}, "
                    f"speaker={w_row['speaker_id']}, "
                    f"label={w_row['final_label']}, "
                    f"time={w_st_str}, "
                    f"audio={'OK' if audio_exists else 'MISSING'}"
                    f"{p3_label}{marker}"
                )
            examples_shown += 1

    # Window statistics
    print(f"\nWindow statistics (window_size={window_size}):")
    for meeting in sorted(data["meeting"].unique()):
        m_data = data[data["meeting"] == meeting]
        m_indices = m_data[m_data["start_time"].notna()].index.tolist()
        sizes = []
        dists = []
        for idx in m_indices:
            window = select_window(idx, data, window_size)
            sizes.append(len(window))
            row = data.iloc[idx]
            for w_row, pos in window:
                if pos != "query" and pd.notna(w_row.get("start_time")):
                    dists.append(abs(w_row["start_time"] - row["start_time"]))
        if sizes:
            print(
                f"  {meeting}: "
                f"avg window={np.mean(sizes):.1f}, "
                f"min={min(sizes)}, max={max(sizes)}"
            )
            if dists:
                print(
                    f"    neighbor dist: mean={np.mean(dists):.1f}s, "
                    f"median={np.median(dists):.1f}s, "
                    f"max={np.max(dists):.1f}s"
                )


def load_pass3_labels(pass3_file):
    """Load Pass 3 bootstrap labels from CSV. Returns dict (segment_id, meeting) -> label."""
    if not Path(pass3_file).exists():
        print(f"Error: Pass 3 file not found: {pass3_file}")
        sys.exit(1)

    df = pd.read_csv(pass3_file)
    df = df.drop_duplicates(subset=["segment_id", "meeting"])
    labels = {}
    for _, r in df.iterrows():
        pred = r.get("predicted_label", "")
        if pred in ("official", "citizen"):
            labels[(int(r["segment_id"]), r["meeting"])] = pred

    print(f"Loaded {len(labels)} Pass 3 labels from {pass3_file}")
    return labels


def main():
    parser = argparse.ArgumentParser(
        description="Experiment 2: Multi-Agent Deliberation — Layer 1 Window Classification"
    )
    parser.add_argument(
        "--variant",
        type=str,
        default="all",
        choices=["2a", "2b", "all"],
        help="Which variant to run (default: all)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=WINDOW_SIZE,
        help=f"Window size: total segments including query (default: {WINDOW_SIZE})",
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
        help="Max new segments to classify (0 = all, default: 0)",
    )
    parser.add_argument(
        "--pass3-file",
        type=str,
        default=None,
        help="Path to Pass 3 results CSV for variant 2b neighbor labels",
    )
    parser.add_argument(
        "--skip-meeting",
        type=str,
        nargs="+",
        default=[],
        help="Meeting name(s) to skip (substring match). E.g. --skip-meeting 'Nov 17'",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print data summary and example windows without making API calls",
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

    # Filter out skipped meetings
    if args.skip_meeting:
        before = len(data)
        for skip in args.skip_meeting:
            data = data[~data["meeting"].str.contains(skip)].reset_index(drop=True)
        print(f"\nSkipped meetings matching {args.skip_meeting}: {before} -> {len(data)} segments")

    # Load Pass 3 labels if needed
    pass3_labels = None
    variants = ["2a", "2b"] if args.variant == "all" else [args.variant]
    default_pass3 = str(
        PROJECT_ROOT / "experiments" / "exp1_results"
        / "exp1d_pass3_temporal_k4_flash_results.csv"
    )
    if "2b" in variants:
        pass3_file = args.pass3_file or default_pass3
        pass3_labels = load_pass3_labels(pass3_file)

    if args.dry_run:
        dry_run(data, args.window, pass3_labels)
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
    window_size = args.window
    print(f"\nUsing model: {model_name}")
    pricing = MODEL_PRICING[model_name]
    print(f"Pricing: ${pricing['audio_input']}/M audio input, ${pricing['output']}/M output")
    print(f"Window size: {window_size}")

    all_metrics = []
    seg_limit = args.limit

    for variant in variants:
        if variant == "2a":
            results = run_variant_2a(data, window_size, model_name=model_name, limit=seg_limit)
            m = evaluate_results(results, f"2a_window{window_size}")
            if m:
                all_metrics.append(m)

        elif variant == "2b":
            results = run_variant_2b(
                data, window_size, pass3_labels, model_name=model_name, limit=seg_limit
            )
            m = evaluate_results(results, f"2b_window{window_size}_labels")
            if m:
                all_metrics.append(m)

    if all_metrics:
        compare_variants(all_metrics)

    write_report(all_metrics, data, window_size, model_name=model_name)
    print("\nExperiment 2 complete!")


if __name__ == "__main__":
    main()

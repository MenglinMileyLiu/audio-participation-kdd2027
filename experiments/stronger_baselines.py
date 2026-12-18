#!/usr/bin/env python3
"""
Stronger Baselines for KDD Submission.

Sections:
  5a. ECAPA-TDNN + Classifier (5-fold grouped CV)
  5b. Wav2Vec2 + Linear Probe (5-fold grouped CV)
  5c. ASR + Text-Based Gemini (Whisper transcription + Gemini text classification)

Outputs a unified comparison table of ALL methods.

Usage:
  python experiments/stronger_baselines.py                     # all sections
  python experiments/stronger_baselines.py --skip-asr          # skip Whisper+Gemini
  GEMINI_API_KEY=your-key python experiments/stronger_baselines.py
"""

import argparse
import logging
import os
import sys
import time
import threading
import warnings
warnings.filterwarnings('ignore')
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.utils import (
    PROJECT_ROOT, PROD_CITIES, MANIFEST, OUTPUT_DIR, DIAR_DIR, CITY_MAP,
    load_full_ground_truth, load_all_predictions, compute_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Prosodic feature columns (same as prosodic_classifier.py)
FEAT_COLS = ['pitch_mean', 'pitch_std', 'pitch_range', 'energy_mean', 'energy_std',
             'zcr_mean', 'zcr_std', 'spectral_centroid_mean', 'spectral_centroid_std',
             'spectral_rolloff_mean',
             'mfcc_0_mean', 'mfcc_0_std', 'mfcc_1_mean', 'mfcc_1_std',
             'mfcc_2_mean', 'mfcc_2_std', 'mfcc_3_mean', 'mfcc_3_std',
             'mfcc_4_mean', 'mfcc_4_std', 'mfcc_5_mean', 'mfcc_5_std',
             'mfcc_6_mean', 'mfcc_6_std', 'mfcc_7_mean', 'mfcc_7_std',
             'mfcc_8_mean', 'mfcc_8_std', 'mfcc_9_mean', 'mfcc_9_std',
             'mfcc_10_mean', 'mfcc_10_std', 'mfcc_11_mean', 'mfcc_11_std',
             'mfcc_12_mean', 'mfcc_12_std', 'duration_seconds']

# Rate limiting for Gemini API
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
MAX_RPM = 200
_rate_lock = threading.Lock()
_call_times = []


def _rate_limit(max_rpm):
    if max_rpm <= 0:
        return
    window = 60.0
    min_gap = window / max_rpm
    with _rate_lock:
        now = time.time()
        while _call_times and now - _call_times[0] > window:
            _call_times.pop(0)
        if len(_call_times) >= max_rpm:
            sleep_for = window - (now - _call_times[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
        if _call_times:
            gap = time.time() - _call_times[-1]
            if gap < min_gap:
                time.sleep(min_gap - gap)
        _call_times.append(time.time())


def load_embeddings(emb_path):
    """Load speaker embeddings from .npz file."""
    data = np.load(emb_path, allow_pickle=True)
    df = pd.DataFrame({
        'city': data['cities'],
        'meeting': data['meetings'],
        'speaker_id': data['speaker_ids'],
    })
    return df, data['embeddings']


def load_prosodic_features(gt):
    """Load and aggregate prosodic features to speaker level."""
    needed = set(zip(gt['city'], gt['meeting']))
    all_feats = []
    for root, dirs, files in os.walk(DIAR_DIR):
        for f in files:
            if not f.endswith('_pyannote_features.csv'):
                continue
            meeting_name = f.replace('_pyannote_features.csv', '')
            rel = os.path.relpath(root, DIAR_DIR)
            city = None
            for prefix, city_name in CITY_MAP.items():
                if rel.startswith(prefix):
                    city = city_name
                    break
            if city is None or (city, meeting_name) not in needed:
                continue
            try:
                seg_df = pd.read_csv(os.path.join(root, f))
                spk_agg = seg_df.groupby('speaker_id')[FEAT_COLS].agg(
                    ['mean', 'std']).reset_index()
                spk_agg.columns = ['speaker_id'] + [
                    f'{c[0]}_{c[1]}' for c in spk_agg.columns[1:]]
                seg_counts = seg_df.groupby('speaker_id').agg(
                    n_segments=('segment_id', 'count'),
                    total_duration=('duration_seconds', 'sum'),
                    first_appearance=('start_time', 'min'),
                    last_appearance=('end_time', 'max'),
                ).reset_index()
                meeting_end = seg_df['end_time'].max()
                seg_counts['rel_entry'] = (
                    seg_counts['first_appearance'] / meeting_end
                    if meeting_end > 0 else 0)
                spk_agg = spk_agg.merge(seg_counts, on='speaker_id')
                spk_agg['city'] = city
                spk_agg['meeting'] = meeting_name
                all_feats.append(spk_agg)
            except Exception:
                pass
    if not all_feats:
        return pd.DataFrame()
    return pd.concat(all_feats, ignore_index=True)


def run_grouped_cv(X, y, groups, model_cls, model_kwargs, model_name):
    """Run 5-fold grouped stratified CV. Returns (acc, kappa, cit_p, cit_r, cit_f1)."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    all_preds = np.zeros(len(y))
    all_true = np.zeros(len(y))

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups)):
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        model = model_cls(**model_kwargs)
        model.fit(X_train, y[train_idx])
        preds = model.predict(X_test)
        all_preds[test_idx] = preds
        all_true[test_idx] = y[test_idx]

    # Convert back to string labels for compute_metrics
    label_map = {0: 'official', 1: 'citizen'}
    y_true_str = [label_map[int(v)] for v in all_true]
    y_pred_str = [label_map[int(v)] for v in all_preds]
    return compute_metrics(y_true_str, y_pred_str)


def section_5a_ecapa_classifier(gt):
    """5a. ECAPA-TDNN embeddings + ML classifiers (grouped 5-fold CV)."""
    log.info("5a. ECAPA-TDNN + Classifier")

    ecapa_path = OUTPUT_DIR / "ecapa_embeddings.npz"
    if not ecapa_path.exists():
        log.warning(f"  Embeddings not found: {ecapa_path}")
        log.warning(f"  Run: python experiments/extract_embeddings.py")
        return []

    emb_df, embeddings = load_embeddings(ecapa_path)
    merged = emb_df.merge(gt, on=['city', 'meeting', 'speaker_id'], how='inner')
    idx = merged.index.values
    X = embeddings[idx]
    y = (merged['gt_label'] == 'citizen').astype(int).values
    groups = merged['meeting'].values

    log.info(f"  {len(merged)} speakers with ECAPA embeddings + GT")

    models = [
        ('ECAPA + LogReg', LogisticRegression,
         dict(max_iter=1000, class_weight='balanced', random_state=42)),
        ('ECAPA + RF', RandomForestClassifier,
         dict(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)),
        ('ECAPA + GBM', GradientBoostingClassifier,
         dict(n_estimators=200, max_depth=5, random_state=42)),
    ]

    results = []
    for name, cls, kwargs in models:
        acc, kappa, cit_p, cit_r, cit_f1 = run_grouped_cv(X, y, groups, cls, kwargs, name)
        results.append({
            'method': name, 'n': len(merged),
            'accuracy': acc, 'kappa': kappa,
            'cit_precision': cit_p, 'cit_recall': cit_r, 'cit_f1': cit_f1,
        })
        log.info(f"  {name}: Acc={acc:.3f} κ={kappa:.3f} CitF1={cit_f1:.3f}")

    return results


def section_5b_wav2vec2_probe(gt):
    """5b. Wav2Vec2 embeddings + linear probe (grouped 5-fold CV)."""
    log.info("5b. Wav2Vec2 + Linear Probe")

    w2v_path = OUTPUT_DIR / "wav2vec2_embeddings.npz"
    if not w2v_path.exists():
        log.warning(f"  Embeddings not found: {w2v_path}")
        log.warning(f"  Run: python experiments/extract_embeddings.py")
        return []

    emb_df, embeddings = load_embeddings(w2v_path)
    merged = emb_df.merge(gt, on=['city', 'meeting', 'speaker_id'], how='inner')
    idx = merged.index.values
    X = embeddings[idx]
    y = (merged['gt_label'] == 'citizen').astype(int).values
    groups = merged['meeting'].values

    log.info(f"  {len(merged)} speakers with Wav2Vec2 embeddings + GT")

    acc, kappa, cit_p, cit_r, cit_f1 = run_grouped_cv(
        X, y, groups, LogisticRegression,
        dict(max_iter=1000, class_weight='balanced', random_state=42),
        'Wav2Vec2 + LogReg')

    log.info(f"  Wav2Vec2 + LogReg: Acc={acc:.3f} κ={kappa:.3f} CitF1={cit_f1:.3f}")

    return [{
        'method': 'Wav2Vec2 + LogReg', 'n': len(merged),
        'accuracy': acc, 'kappa': kappa,
        'cit_precision': cit_p, 'cit_recall': cit_r, 'cit_f1': cit_f1,
    }]


def section_5c_asr_text_gemini(gt):
    """5c. ASR + text-based Gemini classification."""
    log.info("5c. ASR + Text Gemini")

    if not GEMINI_API_KEY:
        log.warning("  GEMINI_API_KEY not set. Skipping ASR + Text baseline.")
        return []

    try:
        import whisper
    except ImportError:
        log.warning("  openai-whisper not installed. Skipping ASR baseline.")
        return []

    try:
        from google import genai
        from google.genai import types as gentypes
    except ImportError:
        log.warning("  google-genai not installed. Skipping Gemini text classification.")
        return []

    # Paths for resumable intermediate files
    transcription_path = OUTPUT_DIR / "asr_transcriptions.csv"
    classification_path = OUTPUT_DIR / "asr_text_classifications.csv"

    manifest = pd.read_csv(MANIFEST)
    manifest['audio_path'] = manifest['audio_path'].fillna('')

    # --- Step 1: Whisper transcription ---
    log.info("  Step 1: Whisper transcription")

    # Load existing transcriptions for resume
    if transcription_path.exists():
        existing_trans = pd.read_csv(transcription_path)
        done_keys = set(zip(
            existing_trans['city'], existing_trans['meeting'],
            existing_trans['speaker_id']))
        trans_rows = existing_trans.to_dict('records')
        log.info(f"    Resuming: {len(done_keys)} speakers already transcribed")
    else:
        done_keys = set()
        trans_rows = []

    # Check if all GT speakers are transcribed
    gt_keys = set(zip(gt['city'], gt['meeting'], gt['speaker_id']))
    remaining = gt_keys - done_keys

    if remaining:
        log.info(f"    {len(remaining)} speakers to transcribe")
        whisper_model = whisper.load_model("base")

        for i, (_, row) in enumerate(gt.iterrows()):
            key = (row['city'], row['meeting'], row['speaker_id'])
            if key in done_keys:
                continue

            # Get clips for this speaker (first, middle, last)
            clips = manifest[
                (manifest['city'] == row['city']) &
                (manifest['meeting'] == row['meeting']) &
                (manifest['speaker_id'] == row['speaker_id'])
            ].sort_values('start_time')

            paths = []
            for _, c in clips.iterrows():
                p = PROJECT_ROOT / c['audio_path']
                if p.exists():
                    paths.append(str(p))

            if not paths:
                continue

            n = len(paths)
            idxs = sorted(set([0, n // 2, n - 1]))
            selected = [paths[j] for j in idxs]

            # Transcribe all clips and concatenate
            all_text = []
            for clip_path in selected:
                try:
                    result = whisper_model.transcribe(clip_path, language="en")
                    all_text.append(result['text'].strip())
                except Exception as e:
                    log.warning(f"    Whisper error {clip_path}: {e}")

            transcript = " ".join(all_text)
            trans_rows.append({
                'city': row['city'],
                'meeting': row['meeting'],
                'speaker_id': row['speaker_id'],
                'transcript': transcript,
                'n_clips': len(selected),
            })
            done_keys.add(key)

            # Save incrementally
            if (len(trans_rows) % 50 == 0) or (len(done_keys) == len(gt_keys)):
                pd.DataFrame(trans_rows).to_csv(transcription_path, index=False)

        # Final save
        pd.DataFrame(trans_rows).to_csv(transcription_path, index=False)
        log.info(f"    Saved: {transcription_path} ({len(trans_rows)} speakers)")
    else:
        log.info(f"    All {len(done_keys)} speakers already transcribed")

    # --- Step 2: Gemini text classification ---
    log.info("  Step 2: Gemini text classification")

    trans_df = pd.read_csv(transcription_path)

    if classification_path.exists():
        existing_cls = pd.read_csv(classification_path)
        cls_done = set(zip(
            existing_cls['city'], existing_cls['meeting'],
            existing_cls['speaker_id']))
        cls_rows = existing_cls.to_dict('records')
        log.info(f"    Resuming: {len(cls_done)} speakers already classified")
    else:
        cls_done = set()
        cls_rows = []

    remaining_cls = [
        r for _, r in trans_df.iterrows()
        if (r['city'], r['meeting'], r['speaker_id']) not in cls_done
    ]

    if remaining_cls:
        log.info(f"    {len(remaining_cls)} speakers to classify")

        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options={"timeout": 90_000},
        )

        TEXT_PROMPT = """Below is a transcript of a speaker from a city council meeting.

Classify the speaker as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Transcript:
{transcript}

Respond with ONLY ONE WORD: either "official" or "citizen"

Response (one word only):"""

        for i, row in enumerate(remaining_cls):
            key = (row['city'], row['meeting'], row['speaker_id'])
            transcript = str(row.get('transcript', ''))

            if not transcript.strip():
                cls_rows.append({
                    'city': row['city'], 'meeting': row['meeting'],
                    'speaker_id': row['speaker_id'],
                    'label': 'unknown', 'response_text': 'empty_transcript',
                })
                cls_done.add(key)
                continue

            label = "error"
            resp_text = ""
            for attempt in range(3):
                try:
                    _rate_limit(MAX_RPM)
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=TEXT_PROMPT.format(transcript=transcript[:3000]),
                        config=gentypes.GenerateContentConfig(temperature=0.0),
                    )
                    resp_text = response.text.strip()
                    t = resp_text.lower()
                    if "citizen" in t:
                        label = "citizen"
                    elif "official" in t:
                        label = "official"
                    else:
                        label = "unknown"
                    break
                except Exception as e:
                    log.warning(f"    Retry {attempt+1}/3: {str(e)[:100]}")
                    if attempt < 2:
                        time.sleep(10 * (3 ** attempt))

            cls_rows.append({
                'city': row['city'], 'meeting': row['meeting'],
                'speaker_id': row['speaker_id'],
                'label': label, 'response_text': resp_text[:200],
            })
            cls_done.add(key)

            if (len(cls_rows) % 50 == 0):
                pd.DataFrame(cls_rows).to_csv(classification_path, index=False)

            if (i + 1) % 100 == 0:
                log.info(f"    Classified {i+1}/{len(remaining_cls)} speakers")

        pd.DataFrame(cls_rows).to_csv(classification_path, index=False)
        log.info(f"    Saved: {classification_path} ({len(cls_rows)} speakers)")
    else:
        log.info(f"    All {len(cls_done)} speakers already classified")

    # Compute metrics
    cls_df = pd.read_csv(classification_path)
    cls_df = cls_df[cls_df['label'].isin(['official', 'citizen'])]
    merged = gt.merge(
        cls_df[['city', 'meeting', 'speaker_id', 'label']],
        on=['city', 'meeting', 'speaker_id'], how='inner')

    if len(merged) == 0:
        log.warning("  No valid ASR+Text predictions to evaluate.")
        return []

    acc, kappa, cit_p, cit_r, cit_f1 = compute_metrics(
        merged['gt_label'], merged['label'])
    log.info(f"  ASR + Text Gemini: Acc={acc:.3f} κ={kappa:.3f} CitF1={cit_f1:.3f}")

    return [{
        'method': 'ASR + Text Gemini', 'n': len(merged),
        'accuracy': acc, 'kappa': kappa,
        'cit_precision': cit_p, 'cit_recall': cit_r, 'cit_f1': cit_f1,
    }]


def section_prosodic_baseline(gt):
    """Prosodic feature baseline (same as prosodic_classifier.py but on full GT)."""
    log.info("Prosodic Feature Baseline")

    feats = load_prosodic_features(gt)
    if feats.empty:
        log.warning("  No prosodic features found.")
        return []

    merged = feats.merge(gt, on=['city', 'meeting', 'speaker_id'], how='inner')
    log.info(f"  {len(merged)} speakers with prosodic features + GT")

    meta_cols = ['city', 'meeting', 'speaker_id', 'gt_label']
    feat_cols = [c for c in merged.columns if c not in meta_cols]

    X = merged[feat_cols].replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median()).values
    y = (merged['gt_label'] == 'citizen').astype(int).values
    groups = merged['meeting'].values

    models = [
        ('Prosodic (LogReg)', LogisticRegression,
         dict(max_iter=1000, class_weight='balanced', random_state=42)),
        ('Prosodic (GBM)', GradientBoostingClassifier,
         dict(n_estimators=200, max_depth=5, random_state=42)),
    ]

    results = []
    for name, cls, kwargs in models:
        acc, kappa, cit_p, cit_r, cit_f1 = run_grouped_cv(X, y, groups, cls, kwargs, name)
        results.append({
            'method': name, 'n': len(merged),
            'accuracy': acc, 'kappa': kappa,
            'cit_precision': cit_p, 'cit_recall': cit_r, 'cit_f1': cit_f1,
        })
        log.info(f"  {name}: Acc={acc:.3f} κ={kappa:.3f} CitF1={cit_f1:.3f}")

    return results


def section_mllm_results(gt):
    """MLLM results from existing predictions."""
    log.info("MLLM Results (existing predictions)")

    preds = load_all_predictions()
    merged = gt.merge(preds, on=['city', 'meeting', 'speaker_id'], how='inner')

    methods = [
        ('MLLM 5-shot', 'label_5shot'),
        ('MLLM Pass3', 'label_pass3'),
        ('MLLM Window2b', 'label_w2b'),
        ('MLLM Majority', 'label_majority'),
    ]

    results = []
    for name, col in methods:
        valid = merged.dropna(subset=[col])
        if len(valid) == 0:
            continue
        acc, kappa, cit_p, cit_r, cit_f1 = compute_metrics(
            valid['gt_label'], valid[col])
        results.append({
            'method': name, 'n': len(valid),
            'accuracy': acc, 'kappa': kappa,
            'cit_precision': cit_p, 'cit_recall': cit_r, 'cit_f1': cit_f1,
        })
        log.info(f"  {name}: N={len(valid)} Acc={acc:.3f} κ={kappa:.3f} CitF1={cit_f1:.3f}")

    return results


def print_comparison_table(all_results):
    """Print a unified comparison table."""
    print(f"\n{'='*75}")
    print("  UNIFIED METHOD COMPARISON")
    print(f"{'='*75}\n")

    print(f"{'Method':<30} {'N':>5} {'Acc':>6} {'κ':>6} "
          f"{'CitP':>6} {'CitR':>6} {'CitF1':>6}")
    print(f"{'-'*75}")

    # Sort by accuracy
    for r in sorted(all_results, key=lambda x: x['accuracy']):
        print(f"  {r['method']:<28} {r['n']:>5} {r['accuracy']:>6.3f} "
              f"{r['kappa']:>6.3f} {r['cit_precision']:>6.3f} "
              f"{r['cit_recall']:>6.3f} {r['cit_f1']:>6.3f}")


def main():
    parser = argparse.ArgumentParser(description="Stronger baselines comparison")
    parser.add_argument("--skip-asr", action="store_true",
                        help="Skip ASR + Text Gemini baseline")
    args = parser.parse_args()

    print("=" * 70)
    print("  KDD STRONGER BASELINES")
    print("=" * 70)

    log.info("Loading ground truth (rounds 2, 4, 5, 6, 7)...")
    gt = load_full_ground_truth()
    log.info(f"  {len(gt)} speakers")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    # Prosodic baseline
    all_results.extend(section_prosodic_baseline(gt))

    # Embedding-based methods
    all_results.extend(section_5a_ecapa_classifier(gt))
    all_results.extend(section_5b_wav2vec2_probe(gt))

    # ASR + Text
    if not args.skip_asr:
        all_results.extend(section_5c_asr_text_gemini(gt))

    # MLLM methods (from existing predictions)
    all_results.extend(section_mllm_results(gt))

    # Print unified table
    print_comparison_table(all_results)

    # Save
    out_path = OUTPUT_DIR / "baseline_comparison.csv"
    df = pd.DataFrame(all_results)
    df.to_csv(out_path, index=False)
    log.info(f"\nSaved: {out_path}")
    log.info(f"  {len(df)} methods compared")


if __name__ == "__main__":
    main()

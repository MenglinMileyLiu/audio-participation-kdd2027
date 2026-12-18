#!/usr/bin/env python3
"""
Extract speaker-level embeddings for all GT speakers.

Models:
  1. ECAPA-TDNN (SpeechBrain) — 192-dim speaker embeddings
  2. Wav2Vec2 (HuggingFace)   — 768-dim mean-pooled hidden states

For each GT speaker, loads up to 3 clips (first, middle, last by start_time),
extracts per-clip embeddings, then averages to one embedding per speaker.

Output:
  output/experiment_results/ecapa_embeddings.npz
  output/experiment_results/wav2vec2_embeddings.npz

Usage:
  python experiments/extract_embeddings.py
  python experiments/extract_embeddings.py --model ecapa    # ECAPA-TDNN only
  python experiments/extract_embeddings.py --model wav2vec2  # Wav2Vec2 only
"""

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.utils import (
    PROJECT_ROOT, MANIFEST, OUTPUT_DIR,
    load_full_ground_truth,
)

MAX_CLIPS = 3
SAMPLE_RATE = 16000


def get_speaker_clips(manifest, gt):
    """For each GT speaker, select up to MAX_CLIPS clips (first, middle, last).

    Returns dict: (city, meeting, speaker_id) -> list of absolute audio paths.
    """
    speaker_clips = {}
    for _, row in gt.iterrows():
        key = (row['city'], row['meeting'], row['speaker_id'])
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
        selected = [paths[i] for i in idxs]
        speaker_clips[key] = selected

    return speaker_clips


def load_audio(path, target_sr=SAMPLE_RATE):
    """Load audio file and resample to target sample rate. Returns (1, T) tensor."""
    data, sr = librosa.load(path, sr=target_sr, mono=True)
    waveform = torch.from_numpy(data).float().unsqueeze(0)  # (1, T)
    return waveform


def extract_ecapa_embeddings(speaker_clips, device):
    """Extract ECAPA-TDNN speaker embeddings (192-dim) using SpeechBrain."""
    from speechbrain.inference.speaker import EncoderClassifier

    print("  Loading ECAPA-TDNN model...")
    model = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(PROJECT_ROOT / "output" / "trained_models" / "ecapa_tdnn"),
        run_opts={"device": str(device)},
    )

    keys = []
    embeddings = []
    n_total = len(speaker_clips)

    for i, (key, clips) in enumerate(speaker_clips.items()):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  ECAPA: {i+1}/{n_total} speakers...")

        clip_embs = []
        for clip_path in clips:
            try:
                waveform = load_audio(clip_path)
                with torch.no_grad():
                    emb = model.encode_batch(waveform.to(device))
                clip_embs.append(emb.squeeze().cpu().numpy())
            except Exception as e:
                print(f"    [WARN] Failed {clip_path}: {e}")
                continue

        if clip_embs:
            avg_emb = np.mean(clip_embs, axis=0)
            keys.append(key)
            embeddings.append(avg_emb)

    return keys, np.array(embeddings)


def extract_wav2vec2_embeddings(speaker_clips, device):
    """Extract Wav2Vec2 embeddings (768-dim) via mean-pooled hidden states."""
    from transformers import Wav2Vec2Model, Wav2Vec2Processor

    print("  Loading Wav2Vec2 model...")
    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base").to(device)
    model.eval()

    keys = []
    embeddings = []
    n_total = len(speaker_clips)

    for i, (key, clips) in enumerate(speaker_clips.items()):
        if (i + 1) % 100 == 0 or i == 0:
            print(f"  Wav2Vec2: {i+1}/{n_total} speakers...")

        clip_embs = []
        for clip_path in clips:
            try:
                waveform = load_audio(clip_path)
                # Wav2Vec2 expects 1D float array
                audio_np = waveform.squeeze().numpy()
                inputs = processor(
                    audio_np, sampling_rate=SAMPLE_RATE,
                    return_tensors="pt", padding=True)
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = model(**inputs)
                # Mean-pool over time dimension
                hidden = outputs.last_hidden_state  # (1, T, 768)
                emb = hidden.mean(dim=1).squeeze().cpu().numpy()
                clip_embs.append(emb)
            except Exception as e:
                print(f"    [WARN] Failed {clip_path}: {e}")
                continue

        if clip_embs:
            avg_emb = np.mean(clip_embs, axis=0)
            keys.append(key)
            embeddings.append(avg_emb)

    return keys, np.array(embeddings)


def save_embeddings(keys, embeddings, out_path):
    """Save embeddings as .npz with speaker metadata."""
    cities = [k[0] for k in keys]
    meetings = [k[1] for k in keys]
    speaker_ids = [k[2] for k in keys]
    np.savez(
        out_path,
        embeddings=embeddings,
        cities=np.array(cities),
        meetings=np.array(meetings),
        speaker_ids=np.array(speaker_ids),
    )
    print(f"  Saved: {out_path} ({embeddings.shape})")


def main():
    parser = argparse.ArgumentParser(description="Extract speaker embeddings")
    parser.add_argument("--model", type=str, default="both",
                        choices=["ecapa", "wav2vec2", "both"],
                        help="Which model to run (default: both)")
    args = parser.parse_args()

    # Device selection
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using device: MPS (Apple Silicon)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using device: CUDA")
    else:
        device = torch.device("cpu")
        print(f"Using device: CPU")

    print("\nLoading ground truth...")
    gt = load_full_ground_truth()
    print(f"  {len(gt)} GT speakers")

    print("Loading manifest...")
    manifest = pd.read_csv(MANIFEST)
    manifest['audio_path'] = manifest['audio_path'].fillna('')

    print("Selecting clips per speaker...")
    speaker_clips = get_speaker_clips(manifest, gt)
    print(f"  {len(speaker_clips)} speakers with valid clips")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.model in ("ecapa", "both"):
        print(f"\n{'='*50}")
        print("ECAPA-TDNN Embedding Extraction")
        print(f"{'='*50}")
        # SpeechBrain ECAPA may not work on MPS; fall back to CPU
        ecapa_device = torch.device("cpu") if device.type == "mps" else device
        if ecapa_device != device:
            print(f"  (Using CPU for ECAPA-TDNN — SpeechBrain MPS compatibility)")
        keys, embs = extract_ecapa_embeddings(speaker_clips, ecapa_device)
        save_embeddings(keys, embs, OUTPUT_DIR / "ecapa_embeddings.npz")

    if args.model in ("wav2vec2", "both"):
        print(f"\n{'='*50}")
        print("Wav2Vec2 Embedding Extraction")
        print(f"{'='*50}")
        keys, embs = extract_wav2vec2_embeddings(speaker_clips, device)
        save_embeddings(keys, embs, OUTPUT_DIR / "wav2vec2_embeddings.npz")

    print("\nDone.")


if __name__ == "__main__":
    main()

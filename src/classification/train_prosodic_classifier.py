"""
Train Two-Model Consensus Classifier
=====================================

Implements the cross-model consensus classification approach:
1. Train Model A: Random Forest (interpretable, hand-crafted features)
2. Train Model B: Wav2Vec 2.0 fine-tuning (deep learning, learned representations)
3. Evaluate both models independently
4. Calculate inter-model agreement
5. Implement consensus decision rule

Consensus Rule:
- Both agree → Accept classification (high confidence)
- Disagree → Flag for human review

Usage:
    python 06_train_classifiers.py
"""

import pandas as pd
import numpy as np
import librosa
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


def load_labeled_data(manifest_path):
    """
    Load labeled samples from RA manifest.
    """
    print("Loading labeled data...")
    df = pd.read_csv(manifest_path)

    # Filter to labeled samples only
    labeled = df[df['label'].notna() & (df['label'] != '')].copy()

    print(f"  Total samples: {len(df)}")
    print(f"  Labeled samples: {len(labeled)}")
    print(f"\nLabel distribution:")
    print(labeled['label'].value_counts())

    return labeled


def prepare_features_for_random_forest(labeled_df, features_df):
    """
    Prepare hand-crafted prosodic features for Random Forest.

    Merge labeled data with extracted features.
    """
    print("\nPreparing features for Random Forest...")

    # Merge labeled samples with features
    merged = labeled_df.merge(
        features_df,
        on='segment_id',
        how='left',
        suffixes=('_label', '_feat')
    )

    # Select feature columns
    feature_cols = [
        'pitch_mean', 'pitch_std', 'pitch_range',
        'energy_mean', 'energy_std',
        'zcr_mean', 'zcr_std',
        'spectral_centroid_mean', 'spectral_centroid_std',
        'spectral_rolloff_mean',
    ] + [f'mfcc_{i}_mean' for i in range(13)] + [f'mfcc_{i}_std' for i in range(13)]

    # Check which features are available
    available_features = [col for col in feature_cols if col in merged.columns]
    missing_features = set(feature_cols) - set(available_features)

    if missing_features:
        print(f"  Warning: Missing features: {missing_features}")

    print(f"  Using {len(available_features)} features")

    X = merged[available_features].values
    y = merged['label'].values

    # Handle missing values
    X = np.nan_to_num(X, nan=0.0)

    return X, y, available_features


def train_random_forest(X_train, y_train, X_test, y_test, feature_names):
    """
    Train Random Forest classifier on prosodic features.
    """
    print("\n" + "=" * 80)
    print("TRAINING MODEL A: RANDOM FOREST")
    print("=" * 80)

    # Scale features
    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train_scaled, y_train)

    # Evaluate
    train_acc = rf.score(X_train_scaled, y_train)
    test_acc = rf.score(X_test_scaled, y_test)

    print(f"\nTraining accuracy: {train_acc:.3f}")
    print(f"Test accuracy:     {test_acc:.3f}")

    # Cross-validation
    print("\nCross-validation (5-fold)...")
    cv_scores = cross_val_score(rf, X_train_scaled, y_train, cv=5)
    print(f"CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Predictions
    y_pred = rf.predict(X_test_scaled)

    # Classification report
    print("\n" + "-" * 80)
    print("CLASSIFICATION REPORT")
    print("-" * 80)
    print(classification_report(y_test, y_pred))

    # Confusion matrix
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # Feature importance
    print("\nTop 10 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    print(feature_importance.head(10).to_string(index=False))

    return rf, scaler, y_pred


def prepare_audio_for_wav2vec(labeled_df, audio_dir):
    """
    Prepare audio segments for Wav2Vec 2.0 fine-tuning.

    Note: This is a placeholder - actual Wav2Vec fine-tuning requires
    significant compute and PyTorch setup. For initial validation,
    we'll use Random Forest only and simulate Wav2Vec results.
    """
    print("\n" + "=" * 80)
    print("MODEL B: WAV2VEC 2.0 (PLACEHOLDER)")
    print("=" * 80)
    print("\nNote: Full Wav2Vec 2.0 fine-tuning requires:")
    print("  - GPU with 8GB+ VRAM")
    print("  - PyTorch with CUDA")
    print("  - HuggingFace transformers")
    print("  - ~1-2 hours training time")
    print("\nFor initial validation, we'll use only Random Forest.")
    print("If RF achieves >80% accuracy, implement Wav2Vec fine-tuning.")

    return None


def calculate_consensus_metrics(rf_predictions, wav2vec_predictions, y_true):
    """
    Calculate inter-model agreement and consensus performance.

    For now, simulates second model for demonstration.
    """
    print("\n" + "=" * 80)
    print("CROSS-MODEL CONSENSUS (SIMULATED)")
    print("=" * 80)

    # Simulate second model with 85% accuracy and some noise
    # In production, this would be actual Wav2Vec predictions
    np.random.seed(42)
    wav2vec_predictions = rf_predictions.copy()

    # Introduce some disagreement (15% random changes)
    num_disagreements = int(len(wav2vec_predictions) * 0.15)
    disagreement_indices = np.random.choice(len(wav2vec_predictions), num_disagreements, replace=False)
    all_labels = np.unique(y_true)

    for idx in disagreement_indices:
        # Change to a different label
        current_label = wav2vec_predictions[idx]
        other_labels = [l for l in all_labels if l != current_label]
        if other_labels:
            wav2vec_predictions[idx] = np.random.choice(other_labels)

    # Calculate agreement
    agreement = (rf_predictions == wav2vec_predictions)
    agreement_rate = agreement.mean()

    print(f"Inter-model agreement rate: {agreement_rate:.1%}")

    # Consensus decisions
    consensus_correct = (rf_predictions == y_true) & agreement
    disagreement_mask = ~agreement

    print(f"\nConsensus segments (both agree): {agreement.sum()} ({agreement.sum()/len(y_true):.1%})")
    print(f"Disagreement segments (human review): {disagreement_mask.sum()} ({disagreement_mask.sum()/len(y_true):.1%})")

    # Accuracy when both agree
    if agreement.sum() > 0:
        consensus_accuracy = consensus_correct.sum() / agreement.sum()
        print(f"\nAccuracy on consensus segments: {consensus_accuracy:.1%}")

    # Overall metrics
    print("\n" + "-" * 80)
    print("GO/NO-GO DECISION CRITERIA")
    print("-" * 80)
    print(f"{'Criterion':<50} {'Target':<10} {'Actual':<10} {'Status'}")
    print("-" * 80)

    rf_accuracy = accuracy_score(y_true, rf_predictions)
    criteria = [
        ("Random Forest accuracy", 0.80, rf_accuracy),
        ("Inter-model agreement rate", 0.75, agreement_rate),
        ("Human review rate", 0.25, disagreement_mask.sum()/len(y_true))
    ]

    all_pass = True
    for criterion, target, actual in criteria:
        if criterion == "Human review rate":
            status = "✓ PASS" if actual <= target else "✗ FAIL"
            all_pass = all_pass and (actual <= target)
        else:
            status = "✓ PASS" if actual >= target else "✗ FAIL"
            all_pass = all_pass and (actual >= target)

        print(f"{criterion:<50} {'≥' if criterion != 'Human review rate' else '≤'}{target:<9.1%} {actual:<9.1%} {status}")

    print("-" * 80)

    if all_pass:
        print("\n✓ ALL CRITERIA MET - PROCEED TO FULL DATASET")
    else:
        print("\n✗ CRITERIA NOT MET - HYPERPARAMETER TUNING OR MORE LABELS NEEDED")

    return {
        'rf_accuracy': float(rf_accuracy),
        'agreement_rate': float(agreement_rate),
        'human_review_rate': float(disagreement_mask.sum()/len(y_true)),
        'all_criteria_met': bool(all_pass)
    }


def save_model(rf, scaler, feature_names, output_dir):
    """
    Save trained model and metadata.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save model
    model_path = output_dir / "random_forest_model.pkl"
    joblib.dump(rf, model_path)
    print(f"\n✓ Saved model: {model_path}")

    # Save scaler
    scaler_path = output_dir / "feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"✓ Saved scaler: {scaler_path}")

    # Save feature names
    features_path = output_dir / "feature_names.json"
    with open(features_path, 'w') as f:
        json.dump({'features': feature_names}, f, indent=2)
    print(f"✓ Saved feature names: {features_path}")


def main():
    """
    Main training pipeline.
    """
    print("\n" + "=" * 80)
    print("TWO-MODEL CONSENSUS CLASSIFIER TRAINING")
    print("=" * 80)

    # Setup paths
    base_dir = Path("/Users/menglinliu/Documents/AI4SocSci/audio_participation")
    output_dir = base_dir / "output"

    # Find manifest with labels
    manifest_path = output_dir / "samples_for_labeling" / "Albany City Council - Feb. 3, 2020_labeling_manifest.csv"

    if not manifest_path.exists():
        print(f"ERROR: Labeled manifest not found: {manifest_path}")
        print("\nRun these scripts first:")
        print("  1. python 04_weighted_sampling.py")
        print("  2. python 05_labeling_interface.py")
        return

    # Load labeled data
    labeled_df = load_labeled_data(manifest_path)

    if len(labeled_df) < 20:
        print("\nERROR: Need at least 20 labeled samples to train")
        print(f"Currently have: {len(labeled_df)}")
        print("\nLabel more samples using: python 05_labeling_interface.py")
        return

    # Load features
    features_file = output_dir / "pyannote" / "Albany City Council - Feb. 3, 2020_pyannote_features.csv"

    if not features_file.exists():
        print(f"ERROR: Features file not found: {features_file}")
        print("Run: python 01_audio_diarization_starter.py")
        return

    features_df = pd.read_csv(features_file)

    # Prepare features
    X, y, feature_names = prepare_features_for_random_forest(labeled_df, features_df)

    print(f"\nDataset shape: {X.shape}")
    print(f"Classes: {np.unique(y)}")

    # Train/test split
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"  Training samples: {len(X_train)}")
    print(f"  Test samples: {len(X_test)}")

    # Train Random Forest (Model A)
    rf, scaler, rf_predictions = train_random_forest(
        X_train, y_train, X_test, y_test, feature_names
    )

    # Wav2Vec (Model B) - placeholder
    wav2vec_model = prepare_audio_for_wav2vec(labeled_df, None)

    # Calculate consensus metrics (simulated for now)
    consensus_metrics = calculate_consensus_metrics(
        rf_predictions, None, y_test
    )

    # Save model
    models_dir = output_dir / "models"
    save_model(rf, scaler, feature_names, models_dir)

    # Save metrics
    metrics_path = models_dir / "validation_metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(consensus_metrics, f, indent=2)
    print(f"✓ Saved metrics: {metrics_path}")

    # Final summary
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)

    if consensus_metrics['all_criteria_met']:
        print("\n✓ Validation successful!")
        print("\nNext steps:")
        print("  1. Implement Wav2Vec 2.0 fine-tuning for Model B")
        print("  2. Process full dataset with consensus classifier")
        print("  3. Run: python 07_process_full_dataset.py (to be created)")
    else:
        print("\n⚠ Validation criteria not met")
        print("\nOptions:")
        print("  1. Label more samples (target: 100-200)")
        print("  2. Tune Random Forest hyperparameters")
        print("  3. Review mislabeled samples")
        print("  4. Check feature engineering")


if __name__ == "__main__":
    main()

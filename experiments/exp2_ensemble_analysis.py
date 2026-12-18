#!/usr/bin/env python3
"""
Experiment 2: Ensemble & Error Analysis

Combines predictions from all 4 classifiers (5-shot, Pass 3, 2a, 2b) and tests
ensemble strategies. Also analyzes where methods agree/disagree to understand
whether window methods add complementary signal.

Usage:
  python experiments/exp2_ensemble_analysis.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, classification_report
from itertools import combinations

# ============================================================================
# PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

FIVESHOT_FILE = PROJECT_ROOT / "output" / "classification" / "mllm_5shot_results_v3" / "classification_results.csv"
PASS3_FILE = PROJECT_ROOT / "experiments" / "exp1_results" / "exp1d_pass3_temporal_k4_flash_results.csv"
EXP2A_FILE = PROJECT_ROOT / "experiments" / "exp2_results" / "exp2a_window3_flash_results.csv"
EXP2B_FILE = PROJECT_ROOT / "experiments" / "exp2_results" / "exp2b_window3_flash_results.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "exp2_results"

SKIP_MEETINGS = ["Nov 17"]  # Known problematic meeting

# ============================================================================
# LOAD DATA
# ============================================================================

def load_predictions(filepath, name):
    """Load a prediction CSV and return standardized DataFrame."""
    df = pd.read_csv(filepath)
    df = df[df["predicted_label"].isin(["official", "citizen"])].copy()
    df["segment_id"] = df["segment_id"].astype(int)
    # Deduplicate by segment_id + meeting (keep last)
    df = df.drop_duplicates(subset=["segment_id", "meeting"], keep="last")
    df = df.rename(columns={"predicted_label": f"pred_{name}"})
    cols = ["segment_id", "meeting", "true_label", f"pred_{name}"]
    if "city" in df.columns:
        cols.insert(2, "city")
    if "speaker_id" in df.columns:
        cols.insert(3, "speaker_id")
    return df[cols]


def merge_all():
    """Merge all 4 prediction sets on segment_id + meeting."""
    fiveshot = load_predictions(FIVESHOT_FILE, "fiveshot")
    pass3 = load_predictions(PASS3_FILE, "pass3")
    exp2a = load_predictions(EXP2A_FILE, "2a")
    exp2b = load_predictions(EXP2B_FILE, "2b")

    # Start with fiveshot (has most segments), merge others
    merged = fiveshot.merge(
        pass3[["segment_id", "meeting", "pred_pass3"]],
        on=["segment_id", "meeting"], how="outer"
    )
    merged = merged.merge(
        exp2a[["segment_id", "meeting", "pred_2a"]],
        on=["segment_id", "meeting"], how="outer"
    )
    merged = merged.merge(
        exp2b[["segment_id", "meeting", "pred_2b"]],
        on=["segment_id", "meeting"], how="outer"
    )

    # Fill true_label from any source
    for col in ["true_label"]:
        for src in [pass3, exp2a, exp2b]:
            if col in src.columns:
                merged[col] = merged[col].fillna(
                    merged[["segment_id", "meeting"]].merge(
                        src[["segment_id", "meeting", col]],
                        on=["segment_id", "meeting"], how="left"
                    )[col]
                )

    # Fill city/speaker_id from any source
    for col in ["city", "speaker_id"]:
        for src in [pass3, exp2a, exp2b]:
            if col in src.columns:
                fill = merged[["segment_id", "meeting"]].merge(
                    src[["segment_id", "meeting", col]],
                    on=["segment_id", "meeting"], how="left"
                )[col]
                merged[col] = merged[col].fillna(fill)

    return merged


# ============================================================================
# EVALUATION HELPERS
# ============================================================================

def eval_method(true_labels, pred_labels, name=""):
    """Compute metrics for a single method."""
    valid = pd.notna(pred_labels) & pd.notna(true_labels)
    y_true = true_labels[valid]
    y_pred = pred_labels[valid]
    n = len(y_true)
    if n == 0:
        return {"method": name, "n": 0}

    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=["citizen", "official"])
    tp, fn, fp, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    cit_p = tp / (tp + fp) if (tp + fp) > 0 else 0
    cit_r = tp / (tp + fn) if (tp + fn) > 0 else 0
    cit_f1 = 2 * cit_p * cit_r / (cit_p + cit_r) if (cit_p + cit_r) > 0 else 0

    return {
        "method": name, "n": n, "accuracy": round(acc, 4),
        "kappa": round(kappa, 4),
        "cit_precision": round(cit_p, 4), "cit_recall": round(cit_r, 4),
        "cit_f1": round(cit_f1, 4),
        "cit_tp": tp, "cit_fn": fn, "cit_fp": fp, "off_tn": tn,
    }


def majority_vote(row, pred_cols):
    """Majority vote across available predictions."""
    votes = [row[c] for c in pred_cols if pd.notna(row[c])]
    if not votes:
        return np.nan
    citizen_votes = sum(1 for v in votes if v == "citizen")
    return "citizen" if citizen_votes > len(votes) / 2 else "official"


def and_vote(row, pred_cols):
    """AND rule: citizen only if ALL methods agree citizen."""
    votes = [row[c] for c in pred_cols if pd.notna(row[c])]
    if not votes:
        return np.nan
    return "citizen" if all(v == "citizen" for v in votes) else "official"


def or_vote(row, pred_cols):
    """OR rule: citizen if ANY method says citizen."""
    votes = [row[c] for c in pred_cols if pd.notna(row[c])]
    if not votes:
        return np.nan
    return "citizen" if any(v == "citizen" for v in votes) else "official"


def any_n_vote(row, pred_cols, n=2):
    """Citizen if at least n methods say citizen."""
    votes = [row[c] for c in pred_cols if pd.notna(row[c])]
    if not votes:
        return np.nan
    citizen_votes = sum(1 for v in votes if v == "citizen")
    return "citizen" if citizen_votes >= n else "official"


# ============================================================================
# MAIN ANALYSIS
# ============================================================================

def main():
    print("=" * 70)
    print("EXPERIMENT 2: ENSEMBLE & ERROR ANALYSIS")
    print("=" * 70)

    # Load and merge
    merged = merge_all()
    print(f"\nTotal merged segments: {len(merged)}")

    # Filter out Nov 17
    for skip in SKIP_MEETINGS:
        merged = merged[~merged["meeting"].str.contains(skip, na=False)]
    print(f"After excluding {SKIP_MEETINGS}: {len(merged)} segments")

    pred_cols = ["pred_fiveshot", "pred_pass3", "pred_2a", "pred_2b"]
    method_names = {"pred_fiveshot": "5-shot baseline", "pred_pass3": "Pass 3 bootstrap",
                    "pred_2a": "2a: window-3 no labels", "pred_2b": "2b: window-3 + labels"}

    # Count coverage
    print("\nCoverage per method:")
    for col in pred_cols:
        n_valid = merged[col].notna().sum()
        print(f"  {method_names[col]}: {n_valid}/{len(merged)} segments")

    # Restrict to segments with ALL 4 predictions for fair comparison
    all4 = merged.dropna(subset=pred_cols).copy()
    print(f"\nSegments with ALL 4 predictions: {len(all4)}")
    print(f"  Citizens: {(all4['true_label'] == 'citizen').sum()}")
    print(f"  Officials: {(all4['true_label'] == 'official').sum()}")

    # ---- PART 1: Individual method performance (on common set) ----
    print(f"\n{'='*70}")
    print("PART 1: INDIVIDUAL METHODS (on common {}-segment set)".format(len(all4)))
    print(f"{'='*70}")

    results = []
    for col in pred_cols:
        r = eval_method(all4["true_label"], all4[col], method_names[col])
        results.append(r)
        print(f"\n  {r['method']:30s}  Acc={r['accuracy']:.3f}  κ={r['kappa']:.3f}  "
              f"Cit.P={r['cit_precision']:.3f}  Cit.R={r['cit_recall']:.3f}  Cit.F1={r['cit_f1']:.3f}")

    # ---- PART 2: Agreement analysis ----
    print(f"\n{'='*70}")
    print("PART 2: AGREEMENT ANALYSIS")
    print(f"{'='*70}")

    # Pairwise agreement
    print("\nPairwise agreement rates:")
    for c1, c2 in combinations(pred_cols, 2):
        agree = (all4[c1] == all4[c2]).mean()
        print(f"  {method_names[c1]:30s} vs {method_names[c2]:30s}: {agree:.3f}")

    # All-4 agreement
    all_agree = (all4[pred_cols[0]] == all4[pred_cols[1]]) & \
                (all4[pred_cols[1]] == all4[pred_cols[2]]) & \
                (all4[pred_cols[2]] == all4[pred_cols[3]])
    print(f"\nAll 4 methods agree: {all_agree.sum()}/{len(all4)} ({all_agree.mean():.3f})")
    agree_df = all4[all_agree]
    disagree_df = all4[~all_agree]
    print(f"  When all agree: accuracy = {accuracy_score(agree_df['true_label'], agree_df[pred_cols[0]]):.3f}")
    print(f"  Disagreement segments: {len(disagree_df)}")

    # ---- PART 3: Complementarity analysis ----
    print(f"\n{'='*70}")
    print("PART 3: COMPLEMENTARITY — Who catches which citizens?")
    print(f"{'='*70}")

    citizens = all4[all4["true_label"] == "citizen"].copy()
    print(f"\nTotal citizens in common set: {len(citizens)}")

    for col in pred_cols:
        caught = (citizens[col] == "citizen").sum()
        print(f"  {method_names[col]:30s}: catches {caught}/{len(citizens)} ({caught/len(citizens):.3f})")

    # Unique catches per method (caught by this method but missed by all others)
    print("\nUnique catches (caught ONLY by this method):")
    for col in pred_cols:
        other_cols = [c for c in pred_cols if c != col]
        unique = citizens[
            (citizens[col] == "citizen") &
            (citizens[other_cols].apply(lambda r: all(r == "official"), axis=1))
        ]
        print(f"  {method_names[col]:30s}: {len(unique)} unique catches")
        if len(unique) > 0:
            for _, row in unique.iterrows():
                print(f"    segment_id={int(row['segment_id'])}, meeting={row['meeting']}")

    # Unique misses (missed ONLY by this method)
    print("\nUnique misses (missed ONLY by this method, caught by all others):")
    for col in pred_cols:
        other_cols = [c for c in pred_cols if c != col]
        unique_miss = citizens[
            (citizens[col] == "official") &
            (citizens[other_cols].apply(lambda r: all(r == "citizen"), axis=1))
        ]
        print(f"  {method_names[col]:30s}: {len(unique_miss)} unique misses")
        if len(unique_miss) > 0:
            for _, row in unique_miss.iterrows():
                print(f"    segment_id={int(row['segment_id'])}, meeting={row['meeting']}")

    # False positive analysis
    print("\nFalse positive analysis (officials predicted as citizen):")
    officials = all4[all4["true_label"] == "official"].copy()
    for col in pred_cols:
        fp = (officials[col] == "citizen").sum()
        print(f"  {method_names[col]:30s}: {fp} false positives")

    # ---- PART 4: Ensemble methods ----
    print(f"\n{'='*70}")
    print("PART 4: ENSEMBLE METHODS")
    print(f"{'='*70}")

    ensemble_results = []

    # 4-way ensembles
    print("\n--- 4-way ensembles (all methods) ---")
    all4["ens_majority_4"] = all4.apply(lambda r: majority_vote(r, pred_cols), axis=1)
    all4["ens_and_4"] = all4.apply(lambda r: and_vote(r, pred_cols), axis=1)
    all4["ens_or_4"] = all4.apply(lambda r: or_vote(r, pred_cols), axis=1)
    all4["ens_any3of4"] = all4.apply(lambda r: any_n_vote(r, pred_cols, n=3), axis=1)

    for ens_col, ens_name in [
        ("ens_majority_4", "Majority (≥3 of 4 = citizen)"),
        ("ens_and_4", "AND (all 4 = citizen)"),
        ("ens_or_4", "OR (any 1 = citizen)"),
        ("ens_any3of4", "Any 3 of 4 = citizen"),
    ]:
        r = eval_method(all4["true_label"], all4[ens_col], ens_name)
        ensemble_results.append(r)
        print(f"  {r['method']:35s}  Acc={r['accuracy']:.3f}  κ={r['kappa']:.3f}  "
              f"Cit.P={r['cit_precision']:.3f}  Cit.R={r['cit_recall']:.3f}  Cit.F1={r['cit_f1']:.3f}")

    # 3-way ensembles (best combos)
    print("\n--- 3-way ensembles (majority vote) ---")
    for combo in combinations(pred_cols, 3):
        combo_names = " + ".join(method_names[c].split(":")[0].split("(")[0].strip()[:12] for c in combo)
        all4[f"ens_maj3_{'_'.join(c.split('_')[1] for c in combo)}"] = \
            all4.apply(lambda r, cols=list(combo): majority_vote(r, cols), axis=1)
        ens_col = f"ens_maj3_{'_'.join(c.split('_')[1] for c in combo)}"
        r = eval_method(all4["true_label"], all4[ens_col], f"Majority: {combo_names}")
        ensemble_results.append(r)
        print(f"  {r['method']:35s}  Acc={r['accuracy']:.3f}  κ={r['kappa']:.3f}  "
              f"Cit.P={r['cit_precision']:.3f}  Cit.R={r['cit_recall']:.3f}  Cit.F1={r['cit_f1']:.3f}")

    # 2-way AND ensembles
    print("\n--- 2-way AND ensembles ---")
    for c1, c2 in combinations(pred_cols, 2):
        name = f"AND: {method_names[c1].split(':')[0].split('(')[0].strip()[:12]} + {method_names[c2].split(':')[0].split('(')[0].strip()[:12]}"
        all4[f"ens_and_{c1}_{c2}"] = all4.apply(lambda r, a=c1, b=c2: and_vote(r, [a, b]), axis=1)
        r = eval_method(all4["true_label"], all4[f"ens_and_{c1}_{c2}"], name)
        ensemble_results.append(r)
        print(f"  {r['method']:35s}  Acc={r['accuracy']:.3f}  κ={r['kappa']:.3f}  "
              f"Cit.P={r['cit_precision']:.3f}  Cit.R={r['cit_recall']:.3f}  Cit.F1={r['cit_f1']:.3f}")

    # 2-way OR ensembles
    print("\n--- 2-way OR ensembles ---")
    for c1, c2 in combinations(pred_cols, 2):
        name = f"OR: {method_names[c1].split(':')[0].split('(')[0].strip()[:12]} + {method_names[c2].split(':')[0].split('(')[0].strip()[:12]}"
        all4[f"ens_or_{c1}_{c2}"] = all4.apply(lambda r, a=c1, b=c2: or_vote(r, [a, b]), axis=1)
        r = eval_method(all4["true_label"], all4[f"ens_or_{c1}_{c2}"], name)
        ensemble_results.append(r)
        print(f"  {r['method']:35s}  Acc={r['accuracy']:.3f}  κ={r['kappa']:.3f}  "
              f"Cit.P={r['cit_precision']:.3f}  Cit.R={r['cit_recall']:.3f}  Cit.F1={r['cit_f1']:.3f}")

    # ---- PART 5: Per-meeting breakdown of best ensembles ----
    print(f"\n{'='*70}")
    print("PART 5: PER-MEETING BREAKDOWN (top ensembles)")
    print(f"{'='*70}")

    # Find best ensemble by citizen F1
    all_results = results + ensemble_results
    best_by_f1 = sorted(all_results, key=lambda x: x.get("cit_f1", 0), reverse=True)[:5]
    print("\nTop 5 methods by Citizen F1:")
    for i, r in enumerate(best_by_f1):
        print(f"  {i+1}. {r['method']:35s}  Cit.F1={r['cit_f1']:.3f}  Acc={r['accuracy']:.3f}  κ={r['kappa']:.3f}")

    # Per-meeting for top methods
    # Use majority-4 and best AND ensemble
    top_ens_cols = ["ens_majority_4", "ens_and_4"]
    for ens_col in top_ens_cols:
        ens_name = ens_col.replace("ens_", "").replace("_", " ")
        print(f"\n  --- {ens_name} per meeting ---")
        for meeting in sorted(all4["meeting"].unique()):
            m = all4[all4["meeting"] == meeting]
            n_cit = (m["true_label"] == "citizen").sum()
            n_off = (m["true_label"] == "official").sum()
            r = eval_method(m["true_label"], m[ens_col], meeting)
            print(f"    {meeting[:40]:40s}  N={r['n']} (off={n_off}, cit={n_cit})  "
                  f"Acc={r['accuracy']:.3f}  Cit.P={r['cit_precision']:.3f}  "
                  f"Cit.R={r['cit_recall']:.3f}  Cit.F1={r['cit_f1']:.3f}")

    # ---- PART 6: Detailed disagreement analysis ----
    print(f"\n{'='*70}")
    print("PART 6: DETAILED DISAGREEMENT ANALYSIS")
    print(f"{'='*70}")

    # For citizens: show each citizen's prediction pattern
    print(f"\nAll {len(citizens)} citizens — prediction pattern across 4 methods:")
    print(f"  {'seg_id':>8s}  {'meeting':>40s}  {'5shot':>7s}  {'pass3':>7s}  {'2a':>7s}  {'2b':>7s}  {'correct':>7s}")
    for _, row in citizens.sort_values(["meeting", "segment_id"]).iterrows():
        preds = [row[c] for c in pred_cols]
        n_correct = sum(1 for p in preds if p == "citizen")
        marker = f"{n_correct}/4"
        if n_correct == 0:
            marker += " !!"
        print(f"  {int(row['segment_id']):>8d}  {row['meeting']:>40s}  "
              f"{'✓' if row['pred_fiveshot']=='citizen' else '✗':>7s}  "
              f"{'✓' if row['pred_pass3']=='citizen' else '✗':>7s}  "
              f"{'✓' if row['pred_2a']=='citizen' else '✗':>7s}  "
              f"{'✓' if row['pred_2b']=='citizen' else '✗':>7s}  "
              f"{marker}")

    # ---- SUMMARY ----
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    # Sort all results by citizen F1
    all_sorted = sorted(all_results, key=lambda x: x.get("cit_f1", 0), reverse=True)
    print(f"\n{'Method':40s}  {'N':>4s}  {'Acc':>6s}  {'κ':>6s}  {'Cit.P':>6s}  {'Cit.R':>6s}  {'Cit.F1':>6s}")
    print("-" * 80)
    for r in all_sorted:
        print(f"{r['method']:40s}  {r['n']:>4d}  {r['accuracy']:>6.3f}  {r['kappa']:>6.3f}  "
              f"{r['cit_precision']:>6.3f}  {r['cit_recall']:>6.3f}  {r['cit_f1']:>6.3f}")

    # Save results
    results_df = pd.DataFrame(all_sorted)
    results_df.to_csv(OUTPUT_DIR / "ensemble_analysis_results.csv", index=False)
    print(f"\nResults saved to: {OUTPUT_DIR / 'ensemble_analysis_results.csv'}")

    # Save the merged predictions
    all4.to_csv(OUTPUT_DIR / "merged_predictions_all4.csv", index=False)
    print(f"Merged predictions saved to: {OUTPUT_DIR / 'merged_predictions_all4.csv'}")


if __name__ == "__main__":
    main()

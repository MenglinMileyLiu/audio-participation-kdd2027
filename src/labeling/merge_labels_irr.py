"""
General-purpose script to merge RA annotation labels and calculate inter-rater reliability.

Supports N raters with Excel workbook input (one workbook per RA, with per-meeting sheets).
Computes pairwise Cohen's Kappa, Fleiss' Kappa, raw agreement, and majority-vote consensus.

Usage:
    python src/labeling/merge_labels_irr.py \
        --input-dir "/path/to/ra_excel_files" \
        --output-dir "output/ra_annotation/results"
"""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from sklearn.metrics import cohen_kappa_score

import warnings
warnings.filterwarnings('ignore')

VALID_LABELS = {'official', 'citizen', 'staff', 'other'}
MAX_HEADER_SEARCH = 5  # search first N rows for the header
HEADER_COLS = ['city', 'meeting', 'paradigm', 'speaker_id',
               'n_clips_available', 'first_appearance', 'total_speaking_sec',
               'clip_1', 'clip_2', 'clip_3', 'label', 'confidence', 'notes']


# ---------------------------------------------------------------------------
# IRR metrics
# ---------------------------------------------------------------------------

def calculate_fleiss_kappa(ratings):
    """
    Calculate Fleiss' Kappa for multiple raters.
    ratings: DataFrame where each row is an item and each column is a rater's label.
    """
    n_items, n_raters = ratings.shape

    categories = pd.unique(ratings.values.ravel())
    categories = [c for c in categories if pd.notna(c)]

    counts = np.zeros((n_items, len(categories)))
    for i in range(n_items):
        for j, cat in enumerate(categories):
            counts[i, j] = (ratings.iloc[i] == cat).sum()

    P_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    P_bar = np.mean(P_i)

    p_j = np.sum(counts, axis=0) / (n_items * n_raters)
    P_e = np.sum(p_j ** 2)

    if P_e == 1:
        return 0.0
    return (P_bar - P_e) / (1 - P_e)


def interpret_kappa(kappa):
    if kappa < 0:
        return "Poor (less than chance)"
    elif kappa < 0.20:
        return "Slight"
    elif kappa < 0.40:
        return "Fair"
    elif kappa < 0.60:
        return "Moderate"
    elif kappa < 0.80:
        return "Substantial"
    else:
        return "Almost Perfect"


# ---------------------------------------------------------------------------
# Excel parsing
# ---------------------------------------------------------------------------

def discover_ra_files(input_dir):
    """Find all RA Excel files in a directory, excluding temp files."""
    input_dir = Path(input_dir)
    files = sorted(
        f for f in input_dir.glob("*.xlsx")
        if not f.name.startswith("~$")
    )
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in {input_dir}")
    return files


def extract_ra_name(path):
    """Extract RA name from filename like 'RA2_assignment.xlsx'."""
    stem = Path(path).stem
    # Remove common suffixes
    for suffix in ['_assignment', '_annotations', '_labels']:
        if stem.endswith(suffix):
            stem = stem[:len(stem) - len(suffix)]
    return stem.strip()


def normalize_label(raw):
    """Normalize a label string to one of the valid labels, or None."""
    if pd.isna(raw) or str(raw).strip() == '':
        return None
    cleaned = str(raw).strip().lower()
    if cleaned in VALID_LABELS:
        return cleaned
    return None


def parse_ra_excel(path):
    """
    Parse one RA's Excel workbook into a flat DataFrame.

    Expects the format from generate_ra_annotation_tasks.py:
      - 'Instructions' sheet (skipped)
      - Each meeting sheet: 3 metadata rows, then header row, then data
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    ra_name = extract_ra_name(path)
    all_rows = []

    for sheet_name in wb.sheetnames:
        if sheet_name.lower() == 'instructions':
            continue

        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))

        if len(rows) < 2:
            continue  # empty sheet

        # Auto-detect header row by looking for 'speaker_id' in first N rows
        header_idx = None
        for idx in range(min(MAX_HEADER_SEARCH, len(rows))):
            row_vals = [str(v).strip().lower() if v else '' for v in rows[idx]]
            if 'speaker_id' in row_vals:
                header_idx = idx
                break

        if header_idx is None:
            continue  # no recognizable header

        header = [str(h).strip().lower() if h else f'col_{i}'
                  for i, h in enumerate(rows[header_idx])]

        for row in rows[header_idx + 1:]:
            if row is None or all(v is None for v in row):
                continue
            record = dict(zip(header, row))
            record['_sheet'] = sheet_name
            all_rows.append(record)

    wb.close()

    if not all_rows:
        raise ValueError(f"No data rows found in {path}")

    df = pd.DataFrame(all_rows)

    # Ensure required columns exist
    for col in ['city', 'meeting', 'speaker_id', 'label']:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {path}")

    df['label'] = df['label'].apply(normalize_label)
    df['ra_name'] = ra_name

    return df[['city', 'meeting', 'speaker_id', 'label', 'confidence', 'notes', 'ra_name']]


# ---------------------------------------------------------------------------
# Consensus / majority vote
# ---------------------------------------------------------------------------

def majority_vote(labels):
    """
    Given a list of labels (may contain None), return the consensus label.
    Consensus = label chosen by >50% of raters who provided a valid label.
    If tie, return 'disputed'.
    """
    valid = [l for l in labels if l is not None]
    if not valid:
        return 'missing'
    counts = Counter(valid)
    top_label, top_count = counts.most_common(1)[0]
    if top_count > len(valid) / 2:
        return top_label
    return 'disputed'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Merge RA annotation labels and compute inter-rater reliability."
    )
    parser.add_argument('--input-dir', required=True,
                        help="Directory containing RA Excel annotation files")
    parser.add_argument('--output-dir', default='output/ra_annotation/results',
                        help="Directory for output files")
    parser.add_argument('--compare-gemini', default=None,
                        help="Path to Gemini production classification CSV for comparison")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # -- Discover and parse RA files --
    print("=" * 80)
    print("RA LABEL MERGER & INTER-RATER RELIABILITY")
    print("=" * 80)

    ra_files = discover_ra_files(args.input_dir)
    print(f"\nFound {len(ra_files)} RA file(s):")
    for f in ra_files:
        print(f"  - {f.name}")

    ra_dfs = []
    for f in ra_files:
        df = parse_ra_excel(f)
        ra_name = df['ra_name'].iloc[0]
        print(f"  {ra_name}: {len(df)} speaker annotations")
        ra_dfs.append(df)

    ra_names = [df['ra_name'].iloc[0] for df in ra_dfs]
    n_raters = len(ra_names)

    # -- Merge into wide format on (city, meeting, speaker_id) --
    print(f"\nMerging labels from {n_raters} raters...")
    merge_key = ['city', 'meeting', 'speaker_id']

    # Start with the first RA, then outer-join the rest
    merged = ra_dfs[0][merge_key + ['label', 'confidence', 'notes']].rename(
        columns={'label': f'label_{ra_names[0]}',
                 'confidence': f'confidence_{ra_names[0]}',
                 'notes': f'notes_{ra_names[0]}'}
    )
    for df, name in zip(ra_dfs[1:], ra_names[1:]):
        right = df[merge_key + ['label', 'confidence', 'notes']].rename(
            columns={'label': f'label_{name}',
                     'confidence': f'confidence_{name}',
                     'notes': f'notes_{name}'}
        )
        merged = merged.merge(right, on=merge_key, how='outer')

    label_cols = [f'label_{name}' for name in ra_names]
    print(f"  Total unique speakers: {len(merged)}")

    # -- Consensus via majority vote --
    merged['consensus_label'] = merged[label_cols].apply(
        lambda row: majority_vote(row.tolist()), axis=1
    )

    # -- Print label distributions --
    print(f"\n{'LABEL DISTRIBUTIONS':=^80}")
    for name in ra_names:
        col = f'label_{name}'
        dist = merged[col].value_counts(dropna=False).to_dict()
        print(f"\n  {name}:")
        for lbl, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            lbl_str = str(lbl) if pd.notna(lbl) else '<missing>'
            print(f"    {lbl_str:12s} {cnt:4d}")

    print(f"\n  Consensus:")
    for lbl, cnt in merged['consensus_label'].value_counts().items():
        print(f"    {lbl:12s} {cnt:4d}")

    # -- IRR Metrics --
    report_lines = []

    def rprint(line=""):
        print(line)
        report_lines.append(line)

    rprint(f"\n{'INTER-RATER RELIABILITY METRICS':=^80}")
    rprint(f"\nRaters ({n_raters}): {', '.join(ra_names)}")

    # Rows where all raters provided a valid label
    all_valid = merged.dropna(subset=label_cols)
    rprint(f"Speakers with all {n_raters} labels: {len(all_valid)} / {len(merged)}")

    # --- Pairwise Cohen's Kappa and raw agreement ---
    rprint(f"\n{'Pairwise Cohen\'s Kappa & Agreement':->60}")
    kappa_results = []
    for ra_a, ra_b in itertools.combinations(ra_names, 2):
        col_a, col_b = f'label_{ra_a}', f'label_{ra_b}'
        pair_valid = merged.dropna(subset=[col_a, col_b])
        n_pair = len(pair_valid)
        if n_pair == 0:
            rprint(f"  {ra_a} vs {ra_b}: no overlapping labels")
            continue
        raw_agree = (pair_valid[col_a] == pair_valid[col_b]).sum()
        raw_pct = raw_agree / n_pair * 100
        kappa = cohen_kappa_score(pair_valid[col_a], pair_valid[col_b])
        kappa_results.append({'pair': f'{ra_a} vs {ra_b}',
                              'kappa': kappa, 'agreement_pct': raw_pct,
                              'n': n_pair})
        rprint(f"  {ra_a} vs {ra_b}: Kappa={kappa:.3f} ({interpret_kappa(kappa)}), "
               f"Agreement={raw_pct:.1f}% ({raw_agree}/{n_pair})")

    # --- Fleiss' Kappa (N-way) ---
    if n_raters >= 2 and len(all_valid) > 0:
        rprint(f"\n{'Fleiss\' Kappa (all raters)':->60}")
        ratings_matrix = all_valid[label_cols]
        fleiss_k = calculate_fleiss_kappa(ratings_matrix)
        rprint(f"  Fleiss' Kappa: {fleiss_k:.3f} ({interpret_kappa(fleiss_k)})")
        rprint(f"  Based on {len(all_valid)} speakers rated by all {n_raters} raters")

    # --- Per-city breakdown ---
    rprint(f"\n{'Agreement by City':->60}")
    for city in sorted(merged['city'].dropna().unique()):
        city_df = merged[merged['city'] == city]
        city_valid = city_df.dropna(subset=label_cols)
        if len(city_valid) < 2:
            rprint(f"  {city}: too few speakers ({len(city_valid)})")
            continue
        # All-rater agreement: every rater gave the same label
        all_agree = city_valid[label_cols].nunique(axis=1) == 1
        agree_pct = all_agree.sum() / len(city_valid) * 100
        rprint(f"  {city}: {agree_pct:.1f}% full agreement "
               f"({all_agree.sum()}/{len(city_valid)} speakers)")

    # --- Per-meeting breakdown ---
    rprint(f"\n{'Agreement by Meeting':->60}")
    for _, grp in merged.groupby(['city', 'meeting']):
        meeting_valid = grp.dropna(subset=label_cols)
        if len(meeting_valid) < 2:
            continue
        city = grp['city'].iloc[0]
        meeting = grp['meeting'].iloc[0]
        all_agree = meeting_valid[label_cols].nunique(axis=1) == 1
        agree_pct = all_agree.sum() / len(meeting_valid) * 100
        rprint(f"  [{city}] {meeting[:50]:50s} "
               f"{agree_pct:5.1f}% ({all_agree.sum()}/{len(meeting_valid)})")

    # --- Disagreement analysis ---
    rprint(f"\n{'Disagreement Analysis':->60}")
    disputed = merged[merged['consensus_label'] == 'disputed']
    rprint(f"  Disputed speakers (no majority): {len(disputed)}")
    if len(disputed) > 0:
        rprint("  Disputed cases:")
        for _, row in disputed.iterrows():
            labels_str = ", ".join(
                f"{name}={row[f'label_{name}']}" for name in ra_names
            )
            rprint(f"    {row['city']} / {row['speaker_id']}: {labels_str}")

    # -- Compare with Gemini if requested --
    if args.compare_gemini:
        rprint(f"\n{'Comparison with Gemini Production Labels':=^80}")
        gemini_df = pd.read_csv(args.compare_gemini)
        # Try to find a label column
        gemini_label_col = None
        for candidate in ['final_label', 'label', 'predicted_label', 'classification']:
            if candidate in gemini_df.columns:
                gemini_label_col = candidate
                break
        if gemini_label_col is None:
            rprint("  WARNING: Could not find label column in Gemini CSV")
        else:
            gemini_df['gemini_label'] = gemini_df[gemini_label_col].apply(normalize_label)
            # Try merging on speaker_id + city, or just speaker_id + meeting
            comparison = merged.merge(
                gemini_df[['city', 'meeting', 'speaker_id', 'gemini_label']].drop_duplicates(),
                on=merge_key, how='inner'
            )
            if len(comparison) == 0:
                rprint("  WARNING: No matching speakers between consensus and Gemini")
            else:
                valid_cmp = comparison.dropna(subset=['consensus_label', 'gemini_label'])
                valid_cmp = valid_cmp[valid_cmp['consensus_label'].isin(VALID_LABELS)]
                if len(valid_cmp) > 0:
                    agree = (valid_cmp['consensus_label'] == valid_cmp['gemini_label']).sum()
                    agree_pct = agree / len(valid_cmp) * 100
                    rprint(f"  Matched speakers: {len(valid_cmp)}")
                    rprint(f"  Consensus vs Gemini agreement: {agree_pct:.1f}% ({agree}/{len(valid_cmp)})")
                    try:
                        kappa = cohen_kappa_score(valid_cmp['consensus_label'],
                                                  valid_cmp['gemini_label'])
                        rprint(f"  Cohen's Kappa (Consensus vs Gemini): {kappa:.3f} ({interpret_kappa(kappa)})")
                    except Exception:
                        pass

    # -- Save outputs --
    print(f"\n{'SAVING OUTPUTS':=^80}")

    # 1. Consolidated labels (all RA labels + consensus)
    consolidated_path = output_dir / "consolidated_labels.csv"
    merged.to_csv(consolidated_path, index=False)
    print(f"  consolidated_labels.csv: {len(merged)} rows -> {consolidated_path}")

    # 2. Consensus ground truth (clean)
    consensus_cols = ['city', 'meeting', 'speaker_id', 'consensus_label']
    consensus_df = merged[consensus_cols].copy()
    consensus_path = output_dir / "consensus_ground_truth.csv"
    consensus_df.to_csv(consensus_path, index=False)
    print(f"  consensus_ground_truth.csv: {len(consensus_df)} rows -> {consensus_path}")

    # 3. IRR report
    report_path = output_dir / "irr_report.txt"
    with open(report_path, 'w') as f:
        f.write("\n".join(report_lines))
    print(f"  irr_report.txt -> {report_path}")

    print(f"\n{'DONE':=^80}")


if __name__ == "__main__":
    main()

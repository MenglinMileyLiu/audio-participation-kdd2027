#!/usr/bin/env python3
"""
Generate RA annotation tasks from production audio clips.

Strategy:
  - Select 5 meetings per city (30 total across 6 cities)
  - Prefer "main" city council meetings (filter out subcommittees, school boards, etc.)
  - Paradigm 1 (Full, 2/city): annotate ALL speakers in the meeting
  - Paradigm 2 (Beginning, 3/city): annotate speakers who appear in first 15% of meeting time

  Annotation unit = SPEAKER (not segment).
  RA listens to up to 3 sample clips per speaker, then assigns one label.

  3 RAs receive ~10 meetings each, balanced by total speaker count.

Outputs (in output/ra_annotation/):
  - ra1_assignment.xlsx, ra2_assignment.xlsx, ra3_assignment.xlsx
  - master_assignments.csv  (all meetings + RA assignments)
  - per_meeting/{meeting}_clips_manifest.csv  (full clip list per meeting, for clip sharing)

Usage:
  python scripts/generate_ra_annotation_tasks.py
  python scripts/generate_ra_annotation_tasks.py --dry-run
"""

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False
    print("Warning: openpyxl not installed. Will output CSV only. pip install openpyxl")

# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST      = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
CLIPS_BASE    = PROJECT_ROOT / "output" / "production_clips"
OUTPUT_DIR    = PROJECT_ROOT / "output" / "ra_annotation"

SEED           = 42
P1_PER_CITY    = 2     # full-meeting annotation
P2_PER_CITY    = 3     # beginning-only annotation
BEGINNING_PCT  = 0.15  # first 15% of meeting time = beginning window
N_SAMPLE_CLIPS = 3     # clips shown to RA per speaker
N_RAS          = 3

# Meeting title substrings to EXCLUDE (case-insensitive)
EXCLUDE_PATTERNS = [
    "school committee", "board of education", "planning board",
    "zoning board", "zoning appeals", "parking authority",
    "housing authority", "finance committee", "finance subcommittee",
    "accounts committee", "ad hoc", "candidate forum",
    "reorganization", "work session", "workshop",
    "utilities authority", "improvement authority",
    "town hall",          # smaller forums, fewer officials
    "subcommittee",
]

# =============================================================================
# HELPERS
# =============================================================================

def is_main_council_meeting(meeting_name: str) -> bool:
    name_lower = meeting_name.lower()
    for pat in EXCLUDE_PATTERNS:
        if pat in name_lower:
            return False
    return True


def select_meetings(df: pd.DataFrame, city: str,
                    n_p1: int, n_p2: int, seed: int) -> pd.DataFrame:
    """Select P1 + P2 meetings for a city, preferring main council meetings."""
    rng = np.random.default_rng(seed)
    city_df = df[df["city"] == city].copy()
    meetings = city_df["meeting"].unique()

    main = [m for m in meetings if is_main_council_meeting(m)]
    other = [m for m in meetings if not is_main_council_meeting(m)]

    # Try to fill quota from main council meetings first
    pool = list(main) if len(main) >= n_p1 + n_p2 else list(main) + list(other)
    rng.shuffle(pool)
    selected = pool[: n_p1 + n_p2]

    rows = []
    for i, m in enumerate(selected):
        paradigm = "P1_Full" if i < n_p1 else "P2_Beginning"
        rows.append({"city": city, "meeting": m, "paradigm": paradigm})
    return pd.DataFrame(rows)


def get_meeting_duration(df_meeting: pd.DataFrame) -> float:
    """Approximate meeting duration from max end_time in diarization."""
    return df_meeting["end_time"].max()


def build_speaker_tasks(df_meeting: pd.DataFrame, meeting_name: str,
                         city: str, paradigm: str,
                         n_clips: int, seed: int) -> pd.DataFrame:
    """
    For each unique speaker in the meeting (filtered by paradigm),
    select up to n_clips representative clips for the RA to listen to.
    Returns one row per speaker with clip paths.
    """
    rng = np.random.default_rng(seed)
    duration = get_meeting_duration(df_meeting)

    if paradigm == "P2_Beginning":
        cutoff = duration * BEGINNING_PCT
        df_meeting = df_meeting[df_meeting["start_time"] <= cutoff]

    rows = []
    for speaker_id, grp in df_meeting.groupby("speaker_id"):
        # Pick clips: earliest, latest, and one random from middle
        grp_sorted = grp.sort_values("start_time")
        valid = grp_sorted[grp_sorted["audio_file"].notna() & (grp_sorted["audio_file"] != "")]

        if valid.empty:
            continue

        clips = []
        if len(valid) >= 1:
            clips.append(valid.iloc[0])   # earliest
        if len(valid) >= 2:
            clips.append(valid.iloc[-1])  # latest
        if len(valid) >= 3:
            mid_idx = rng.integers(1, len(valid) - 1)
            clips.append(valid.iloc[mid_idx])

        # Build clip paths (relative, for Dropbox sharing)
        clip_paths = []
        for c in clips[:n_clips]:
            rel = f"{city}/audio_clips/{c['audio_file']}"
            clip_paths.append(rel)

        # Pad to n_clips columns
        while len(clip_paths) < n_clips:
            clip_paths.append("")

        rows.append({
            "city":              city,
            "meeting":           meeting_name,
            "paradigm":          paradigm,
            "speaker_id":        speaker_id,
            "n_clips_available": len(valid),
            "first_appearance":  round(grp_sorted["start_time"].min(), 1),
            "total_speaking_sec": round(grp["duration_seconds"].sum(), 1),
            **{f"clip_{i+1}": clip_paths[i] for i in range(n_clips)},
            # RA fills these in:
            "label":             "",
            "confidence":        "",
            "notes":             "",
        })

    return pd.DataFrame(rows)


# =============================================================================
# EXCEL WRITER
# =============================================================================

BLUE  = PatternFill(start_color="D6EAF8", end_color="D6EAF8", fill_type="solid")
YELLOW= PatternFill(start_color="FFF9C4", end_color="FFF9C4", fill_type="solid")
GREEN = PatternFill(start_color="D5F5E3", end_color="D5F5E3", fill_type="solid")
GRAY  = PatternFill(start_color="F2F3F4", end_color="F2F3F4", fill_type="solid")
BOLD  = Font(bold=True)

def write_instructions(ws):
    ws.title = "Instructions"
    lines = [
        ("SPEAKER ROLE ANNOTATION — INSTRUCTIONS", True),
        ("", False),
        ("YOUR TASK", True),
        ("For each row, listen to the audio clips provided (clip_1, clip_2, clip_3).", False),
        ("Label the SPEAKER (not the individual clip) with their institutional role.", False),
        ("", False),
        ("LABELS", True),
        ("official  — Mayor, council member, city clerk, city attorney, department heads, staff presenting", False),
        ("citizen   — Members of the public: residents, advocates, business owners at public comment", False),
        ("staff     — Consultants or contractors (use only if clearly NOT an elected/appointed official)", False),
        ("other     — No audible speech, test audio, completely unidentifiable", False),
        ("", False),
        ("CONFIDENCE", True),
        ("high    — You are confident. The speaker clearly sounds like official/citizen.", False),
        ("medium  — Fairly confident but some ambiguity.", False),
        ("low     — Guessing. Clip is noisy, very short, or ambiguous.", False),
        ("", False),
        ("TIPS", True),
        ("Officials: formal language, procedural phrases ('I move to approve'), address by title", False),
        ("Citizens: state their name/address, speak TO the council, often public comment section", False),
        ("If unsure between official/staff → use 'official'", False),
        ("Same speaker_id = same person. Labels should be consistent across clips from same speaker.", False),
        ("", False),
        ("WORKFLOW", True),
        ("1. Open the 'Annotations' sheet (or per-meeting sheet).", False),
        ("2. For each row, play the clips listed in clip_1, clip_2, clip_3.", False),
        ("3. Fill in 'label', 'confidence', and optionally 'notes'.", False),
        ("4. Save frequently. Return the completed file to Prof. Liu.", False),
        ("", False),
        ("CLIP LOCATION", True),
        ("Clips are in the shared Dropbox folder: production_clips/{city}/audio_clips/", False),
        ("The clip_1/clip_2/clip_3 columns show the relative path within that folder.", False),
    ]
    for text, bold in lines:
        row = ws.append([text])
        if bold:
            ws.cell(ws.max_row, 1).font = Font(bold=True, size=12 if "INSTRUCTIONS" in text else 11)
    ws.column_dimensions["A"].width = 90


def write_annotation_sheet(ws, tasks_df: pd.DataFrame, sheet_title: str):
    ws.title = sheet_title[:31]

    prefilled_cols = ["city", "meeting", "paradigm", "speaker_id",
                      "n_clips_available", "first_appearance", "total_speaking_sec",
                      "clip_1", "clip_2", "clip_3"]
    ra_cols        = ["label", "confidence", "notes"]
    all_cols       = prefilled_cols + ra_cols

    # Header row
    ws.append(all_cols)
    for col_idx, col in enumerate(all_cols, 1):
        cell = ws.cell(1, col_idx)
        cell.font = BOLD
        cell.fill = BLUE if col in prefilled_cols else YELLOW
        cell.alignment = Alignment(horizontal="center")

    # Data rows
    for _, row in tasks_df.iterrows():
        ws.append([row.get(c, "") for c in all_cols])
        for col_idx, col in enumerate(all_cols, 1):
            cell = ws.cell(ws.max_row, col_idx)
            cell.fill = GRAY if col in prefilled_cols else PatternFill()

    # Dropdowns for label and confidence
    label_dv = DataValidation(
        type="list", formula1='"official,citizen,staff,other"', showDropDown=False
    )
    conf_dv  = DataValidation(
        type="list", formula1='"high,medium,low"', showDropDown=False
    )
    ws.add_data_validation(label_dv)
    ws.add_data_validation(conf_dv)

    label_col = get_column_letter(all_cols.index("label") + 1)
    conf_col  = get_column_letter(all_cols.index("confidence") + 1)
    n = len(tasks_df) + 1
    label_dv.sqref = f"{label_col}2:{label_col}{n}"
    conf_dv.sqref  = f"{conf_col}2:{conf_col}{n}"

    # Column widths
    widths = {"city": 14, "meeting": 50, "paradigm": 14, "speaker_id": 12,
              "n_clips_available": 8, "first_appearance": 10, "total_speaking_sec": 10,
              "clip_1": 55, "clip_2": 55, "clip_3": 55,
              "label": 12, "confidence": 12, "notes": 30}
    for col_idx, col in enumerate(all_cols, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = widths.get(col, 14)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Print selection summary without writing files")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "per_meeting").mkdir(exist_ok=True)

    print("Loading manifest...")
    df = pd.read_csv(MANIFEST)
    df["audio_file"] = df["audio_file"].fillna("")

    cities = [c for c in df["city"].unique() if c != "East_Palo_Alto"]
    # East Palo Alto only has 2 meetings — add both manually
    epa_meetings = df[df["city"] == "East_Palo_Alto"]["meeting"].unique()

    # -------------------------------------------------------------------------
    # Select meetings
    # -------------------------------------------------------------------------
    all_selected = []
    for city in cities:
        sel = select_meetings(df, city, P1_PER_CITY, P2_PER_CITY, seed=SEED)
        all_selected.append(sel)

    # East Palo Alto: both meetings as P1
    for m in epa_meetings:
        all_selected.append(pd.DataFrame([{
            "city": "East_Palo_Alto", "meeting": m, "paradigm": "P1_Full"
        }]))

    selected_df = pd.concat(all_selected, ignore_index=True)
    print(f"\nSelected {len(selected_df)} meetings:")
    print(selected_df.groupby(["city", "paradigm"]).size().to_string())

    # -------------------------------------------------------------------------
    # Build speaker-level annotation tasks
    # -------------------------------------------------------------------------
    all_tasks = []
    for _, sel_row in selected_df.iterrows():
        city    = sel_row["city"]
        meeting = sel_row["meeting"]
        paradigm= sel_row["paradigm"]

        df_m = df[(df["city"] == city) & (df["meeting"] == meeting)].copy()
        tasks = build_speaker_tasks(df_m, meeting, city, paradigm,
                                    N_SAMPLE_CLIPS, seed=SEED)
        all_tasks.append(tasks)

        # Save per-meeting clip manifest
        clip_manifest_path = OUTPUT_DIR / "per_meeting" / f"{city}_{meeting[:50]}_clips.csv"
        tasks.to_csv(clip_manifest_path, index=False)

    tasks_df = pd.concat(all_tasks, ignore_index=True)
    print(f"\nTotal speakers to annotate: {len(tasks_df)}")
    print(f"Avg speakers per meeting: {len(tasks_df) / len(selected_df):.1f}")

    # -------------------------------------------------------------------------
    # All 3 RAs label the SAME set (full overlap for inter-rater reliability)
    # -------------------------------------------------------------------------
    print(f"\nInter-rater reliability design: all {N_RAS} RAs label the same {len(selected_df)} meetings.")
    print(f"  Total speakers per RA: {len(tasks_df)}")
    print(f"  Pairwise Cohen's Kappa will be computed across all RA pairs after collection.")

    # Save master assignment
    master_path = OUTPUT_DIR / "master_assignments.csv"
    selected_df.to_csv(master_path, index=False)
    print(f"\nMaster assignments: {master_path}")

    if args.dry_run:
        print("\n[DRY RUN] No Excel files written.")
        return

    # -------------------------------------------------------------------------
    # Write per-RA Excel files (identical content, separate files)
    # -------------------------------------------------------------------------
    if not HAS_OPENPYXL:
        print("openpyxl not available — writing CSVs instead")
        for ra in range(1, N_RAS + 1):
            tasks_df.to_csv(OUTPUT_DIR / f"ra{ra}_assignment.csv", index=False)
        return

    meetings_ordered = tasks_df["meeting"].unique()

    for ra in range(1, N_RAS + 1):
        out_path = OUTPUT_DIR / f"ra{ra}_assignment.xlsx"
        wb = Workbook()
        write_instructions(wb.active)

        for meeting in meetings_ordered:
            city      = tasks_df[tasks_df["meeting"] == meeting]["city"].iloc[0]
            paradigm  = tasks_df[tasks_df["meeting"] == meeting]["paradigm"].iloc[0]
            sheet_tasks = tasks_df[tasks_df["meeting"] == meeting].copy()
            sheet_name  = f"{city[:4]}_{meeting[:22]}"
            ws = wb.create_sheet(title=sheet_name)
            ws.append([f"Meeting: {meeting}"])
            ws.cell(1, 1).font = Font(bold=True, size=12)
            ws.append([f"City: {city}   |   Paradigm: {paradigm}   |   {len(sheet_tasks)} speakers"])
            ws.append([])
            write_annotation_sheet(ws, sheet_tasks, sheet_name)

        wb.save(out_path)
        print(f"  Saved RA {ra}: {out_path.name}  ({len(meetings_ordered)} meetings, {len(tasks_df)} speakers)")

    print(f"\nAll files written to: {OUTPUT_DIR}")
    print("\nNext steps:")
    print("  1. Share the production_clips/ Dropbox folder with all 3 RAs (same folder for all)")
    print("  2. Send each RA their own Excel file (ra1/ra2/ra3) — they fill independently")
    print("  3. RAs return completed Excel → run scripts/merge_ra_labels.py to compute IRR")
    print(f"  4. Target Cohen's Kappa ≥ 0.80 across all RA pairs")


if __name__ == "__main__":
    main()

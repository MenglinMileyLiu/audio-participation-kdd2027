#!/usr/bin/env python3
"""
Generate RA annotation package for any round.

Selects new meetings (excluding all previously labeled ones), generates
per-RA Excel files with the same format as Round 4, and copies the
relevant audio clips into a self-contained package directory.

Usage:
  python scripts/generate_ra_annotation_round.py --round 5
  python scripts/generate_ra_annotation_round.py --round 6 --dry-run
"""

import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

# =============================================================================
# CONFIG
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST     = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
CLIPS_BASE   = PROJECT_ROOT / "output" / "production_clips"
MASTER_CSV   = PROJECT_ROOT / "output" / "ra_annotation" / "master_assignments.csv"
# ROUND, SEED, OUTPUT_DIR set via CLI args in main()
ROUND          = None
SEED           = None
OUTPUT_DIR     = None

# Seed per round: deterministic mapping
ROUND_SEEDS = {4: 42, 5: 55, 6: 66, 7: 77, 8: 88, 9: 99, 10: 110}
P1_PER_CITY    = 2    # full-meeting annotation
P2_PER_CITY    = 3    # beginning-only annotation
BEGINNING_PCT  = 0.15
N_SAMPLE_CLIPS = 3
RA_NAMES       = ["RA2", "RA3", "RA1"]

# Meeting title substrings to EXCLUDE (case-insensitive)
EXCLUDE_PATTERNS = [
    "school committee", "board of education", "planning board",
    "zoning board", "zoning appeals", "parking authority",
    "housing authority", "finance committee", "finance subcommittee",
    "accounts committee", "ad hoc", "candidate forum",
    "reorganization", "work session", "workshop",
    "utilities authority", "improvement authority",
    "town hall", "subcommittee", "cannabis control board",
    "pension board", "caucus meeting", "special caucus",
    "rezoning", "rezonng",
    "board of governors", "board of health", "board of elections",
    "conservation committee", "ordinance committee",
    "rent control", "middlesex",  # avoid non-New-Brunswick meetings
    "rutgers",                    # university meetings, not city council
    "historic preservation",
    "advisory board", "community schools",
    "economic development committee",
    "public schools", "public budget",
    "roof replacement", "huntington",
    "woodbridge",      # different municipality in New Brunswick data
    "ward 4", "ward meeting",
    "voting machine", "examination committee",
    "public safety committee",
    "nj economic development", "authority board",
    "old bridge", "piscataway", "south brunswick",  # non-New-Brunswick municipalities
    "township council",  # generic catch for neighboring townships
    "real estate committee", "redevelopment authority",
    "citizen advisory committee",
    "zning board", "zoining board",  # typos of "zoning board" in data
]

# =============================================================================
# HELPERS
# =============================================================================

def load_excluded_meetings() -> set:
    """Load all previously labeled meetings from master_assignments.csv."""
    if not MASTER_CSV.exists():
        return set()
    prev = pd.read_csv(MASTER_CSV)
    return set(zip(prev["city"], prev["meeting"]))


def is_main_council_meeting(meeting_name: str) -> bool:
    name_lower = meeting_name.lower()
    for pat in EXCLUDE_PATTERNS:
        if pat in name_lower:
            return False
    return True


def select_meetings(df: pd.DataFrame, city: str,
                    n_p1: int, n_p2: int, seed: int,
                    excluded: set) -> pd.DataFrame:
    """Select P1 + P2 meetings for a city, excluding previously used ones."""
    rng = np.random.default_rng(seed)
    city_df = df[df["city"] == city].copy()
    meetings = city_df["meeting"].unique()

    # Filter out excluded meetings
    available = [m for m in meetings if (city, m) not in excluded]
    main = [m for m in available if is_main_council_meeting(m)]
    other = [m for m in available if not is_main_council_meeting(m)]

    total_needed = n_p1 + n_p2
    pool = list(main) if len(main) >= total_needed else list(main) + list(other)
    rng.shuffle(pool)
    selected = pool[:total_needed]

    if len(selected) < total_needed:
        print(f"  WARNING: {city} only has {len(selected)}/{total_needed} available meetings")

    rows = []
    for i, m in enumerate(selected):
        paradigm = "P1_Full" if i < n_p1 else "P2_Beginning"
        rows.append({"city": city, "meeting": m, "paradigm": paradigm})
    return pd.DataFrame(rows)


def get_meeting_duration(df_meeting: pd.DataFrame) -> float:
    return df_meeting["end_time"].max()


def build_speaker_tasks(df_meeting: pd.DataFrame, meeting_name: str,
                        city: str, paradigm: str,
                        n_clips: int, seed: int) -> pd.DataFrame:
    """Build speaker-level annotation rows with up to n_clips per speaker."""
    rng = np.random.default_rng(seed)
    duration = get_meeting_duration(df_meeting)

    if paradigm == "P2_Beginning":
        cutoff = duration * BEGINNING_PCT
        df_meeting = df_meeting[df_meeting["start_time"] <= cutoff]

    rows = []
    for speaker_id, grp in df_meeting.groupby("speaker_id"):
        grp_sorted = grp.sort_values("start_time")
        valid = grp_sorted[grp_sorted["audio_file"].notna() & (grp_sorted["audio_file"] != "")]

        if valid.empty:
            continue

        clips = []
        if len(valid) >= 1:
            clips.append(valid.iloc[0])
        if len(valid) >= 2:
            clips.append(valid.iloc[-1])
        if len(valid) >= 3:
            mid_idx = rng.integers(1, len(valid) - 1)
            clips.append(valid.iloc[mid_idx])

        clip_paths = []
        for c in clips[:n_clips]:
            clip_paths.append(c["audio_file"])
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
            "label":             "",
            "confidence":        "",
            "notes":             "",
        })

    return pd.DataFrame(rows)


# =============================================================================
# EXCEL WRITER
# =============================================================================

BLUE   = PatternFill(start_color="D6EAF8", end_color="D6EAF8", fill_type="solid")
YELLOW = PatternFill(start_color="FFF9C4", end_color="FFF9C4", fill_type="solid")
GRAY   = PatternFill(start_color="F2F3F4", end_color="F2F3F4", fill_type="solid")
BOLD   = Font(bold=True)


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
        ("1. Open each meeting sheet (tabs at the bottom).", False),
        ("2. For each row, play the audio clips in the city's audio_clips/ folder.", False),
        ("3. Fill in 'label', 'confidence', and optionally 'notes'.", False),
        ("4. Save frequently. Return the completed file to Prof. Liu.", False),
        ("", False),
        ("CLIP LOCATION", True),
        ("Clips are in the city subfolders: {city}/audio_clips/{filename}", False),
        ("The clip_1/clip_2/clip_3 columns show the audio filename.", False),
    ]
    for text, bold in lines:
        ws.append([text])
        if bold:
            ws.cell(ws.max_row, 1).font = Font(bold=True, size=12 if "INSTRUCTIONS" in text else 11)
    ws.column_dimensions["A"].width = 90


def write_meeting_sheet(ws, tasks_df: pd.DataFrame, meeting: str,
                        city: str, paradigm: str):
    """Write one meeting's annotation sheet with metadata rows + data."""
    sheet_name = f"{city[:4]}_{meeting[:22]}"
    ws.title = sheet_name[:31]

    # Metadata rows
    ws.append([f"Meeting: {meeting}"])
    ws.cell(1, 1).font = Font(bold=True, size=12)
    ws.append([f"City: {city}   |   Paradigm: {paradigm}   |   {len(tasks_df)} speakers"])
    ws.append([])  # blank row

    prefilled_cols = ["city", "meeting", "paradigm", "speaker_id",
                      "n_clips_available", "first_appearance", "total_speaking_sec",
                      "clip_1", "clip_2", "clip_3"]
    ra_cols = ["label", "confidence", "notes"]
    all_cols = prefilled_cols + ra_cols

    # Header row (row 4)
    ws.append(all_cols)
    header_row = ws.max_row
    for col_idx, col in enumerate(all_cols, 1):
        cell = ws.cell(header_row, col_idx)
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
        type="list", formula1='"official,citizen,other"', showDropDown=False
    )
    conf_dv = DataValidation(
        type="list", formula1='"high,medium,low"', showDropDown=False
    )
    ws.add_data_validation(label_dv)
    ws.add_data_validation(conf_dv)

    label_col = get_column_letter(all_cols.index("label") + 1)
    conf_col  = get_column_letter(all_cols.index("confidence") + 1)
    n = header_row + len(tasks_df)
    label_dv.sqref = f"{label_col}{header_row+1}:{label_col}{n}"
    conf_dv.sqref  = f"{conf_col}{header_row+1}:{conf_col}{n}"

    # Column widths
    widths = {"city": 14, "meeting": 50, "paradigm": 14, "speaker_id": 12,
              "n_clips_available": 8, "first_appearance": 10, "total_speaking_sec": 10,
              "clip_1": 45, "clip_2": 45, "clip_3": 45,
              "label": 12, "confidence": 12, "notes": 30}
    for col_idx, col in enumerate(all_cols, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = widths.get(col, 14)


# =============================================================================
# MAIN
# =============================================================================

def main():
    global ROUND, SEED, OUTPUT_DIR

    parser = argparse.ArgumentParser(description="Generate RA annotation package for a given round")
    parser.add_argument("--round", type=int, required=True,
                        help="Round number (e.g., 5, 6)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print selection summary without writing files")
    args = parser.parse_args()

    ROUND = args.round
    SEED = ROUND_SEEDS.get(ROUND, ROUND * 11)
    OUTPUT_DIR = PROJECT_ROOT / "output" / f"RA_Package_Round{ROUND}"

    print(f"=== Round {ROUND} RA Annotation Package Generator (seed={SEED}) ===\n")

    # Load manifest
    print("Loading manifest...")
    df = pd.read_csv(MANIFEST)
    df["audio_file"] = df["audio_file"].fillna("")

    # Load exclusions
    excluded = load_excluded_meetings()
    print(f"Excluding {len(excluded)} previously labeled meetings")

    # Cities — skip East Palo Alto (only 2 meetings, both used)
    cities = sorted([c for c in df["city"].unique() if c != "East_Palo_Alto"])
    print(f"Cities: {', '.join(cities)}\n")

    # -------------------------------------------------------------------------
    # Select meetings
    # -------------------------------------------------------------------------
    all_selected = []
    for city in cities:
        sel = select_meetings(df, city, P1_PER_CITY, P2_PER_CITY,
                              seed=SEED, excluded=excluded)
        all_selected.append(sel)
        for _, row in sel.iterrows():
            print(f"  [{row['city']}] {row['paradigm']}: {row['meeting']}")

    selected_df = pd.concat(all_selected, ignore_index=True)
    print(f"\nSelected {len(selected_df)} meetings across {len(cities)} cities")
    print(selected_df.groupby(["city", "paradigm"]).size().unstack(fill_value=0).to_string())

    # -------------------------------------------------------------------------
    # Build speaker-level tasks
    # -------------------------------------------------------------------------
    all_tasks = []
    for _, sel_row in selected_df.iterrows():
        city     = sel_row["city"]
        meeting  = sel_row["meeting"]
        paradigm = sel_row["paradigm"]

        df_m = df[(df["city"] == city) & (df["meeting"] == meeting)].copy()
        tasks = build_speaker_tasks(df_m, meeting, city, paradigm,
                                    N_SAMPLE_CLIPS, seed=SEED)
        all_tasks.append(tasks)

    tasks_df = pd.concat(all_tasks, ignore_index=True)
    print(f"\nTotal speakers to annotate: {len(tasks_df)}")
    print(f"Avg speakers per meeting: {len(tasks_df) / len(selected_df):.1f}")

    # Breakdown
    print("\nSpeakers per city:")
    for city in cities:
        n = len(tasks_df[tasks_df["city"] == city])
        print(f"  {city}: {n}")

    print(f"\nAll {len(RA_NAMES)} RAs label the same {len(selected_df)} meetings (full overlap for IRR).")

    if args.dry_run:
        print("\n[DRY RUN] No files written.")
        return

    # -------------------------------------------------------------------------
    # Create package directory
    # -------------------------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Copy audio clips per city
    # -------------------------------------------------------------------------
    print("\nCopying audio clips...")
    clips_copied = 0
    for city in cities:
        city_tasks = tasks_df[tasks_df["city"] == city]
        clip_files = set()
        for col in ["clip_1", "clip_2", "clip_3"]:
            clip_files.update(city_tasks[col].dropna().replace("", np.nan).dropna().tolist())

        if not clip_files:
            continue

        city_clips_dir = OUTPUT_DIR / city / "audio_clips"
        city_clips_dir.mkdir(parents=True, exist_ok=True)

        for clip_name in clip_files:
            src = CLIPS_BASE / city / "audio_clips" / clip_name
            dst = city_clips_dir / clip_name
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)
                clips_copied += 1
            elif not src.exists():
                print(f"  WARNING: missing clip {src}")

    print(f"  Copied {clips_copied} audio clips")

    # -------------------------------------------------------------------------
    # Write per-RA Excel files
    # -------------------------------------------------------------------------
    meetings_ordered = tasks_df.drop_duplicates("meeting")[["city", "meeting", "paradigm"]].values

    for ra_name in RA_NAMES:
        out_path = OUTPUT_DIR / f"{ra_name}_round{ROUND}_assignment.xlsx"
        wb = Workbook()
        write_instructions(wb.active)

        for city, meeting, paradigm in meetings_ordered:
            sheet_tasks = tasks_df[tasks_df["meeting"] == meeting].copy()
            ws = wb.create_sheet()
            write_meeting_sheet(ws, sheet_tasks, meeting, city, paradigm)

        wb.save(out_path)
        print(f"  Saved: {out_path.name}  ({len(meetings_ordered)} meetings, {len(tasks_df)} speakers)")

    # -------------------------------------------------------------------------
    # Copy labeling guide
    # -------------------------------------------------------------------------
    guide_src = PROJECT_ROOT / "docs" / "RA_AUDIO_LABELING_GUIDE.md"
    if guide_src.exists():
        shutil.copy2(guide_src, OUTPUT_DIR / "RA_AUDIO_LABELING_GUIDE.md")
        print(f"  Copied labeling guide")

    # -------------------------------------------------------------------------
    # Update master assignments
    # -------------------------------------------------------------------------
    selected_df["round"] = ROUND
    if MASTER_CSV.exists():
        prev = pd.read_csv(MASTER_CSV)
        if "round" not in prev.columns:
            prev["round"] = 4
        combined = pd.concat([prev, selected_df], ignore_index=True)
    else:
        combined = selected_df
    combined.to_csv(MASTER_CSV, index=False)
    print(f"\n  Updated master_assignments.csv ({len(combined)} total meetings)")

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"Round {ROUND} package ready: {OUTPUT_DIR}")
    print(f"  {len(selected_df)} meetings, {len(tasks_df)} speakers")
    print(f"  {len(RA_NAMES)} RAs, full overlap design")
    print(f"  {clips_copied} audio clips copied")
    print(f"\nNext steps:")
    print(f"  1. Share the {OUTPUT_DIR.name}/ folder with RAs")
    print(f"  2. Each RA opens their own Excel file and fills in labels")
    print(f"  3. After collection: python src/labeling/merge_labels_irr.py \\")
    print(f"       --input-dir <returned_excels> --output-dir output/ra_annotation/round{ROUND}_results")


if __name__ == "__main__":
    main()

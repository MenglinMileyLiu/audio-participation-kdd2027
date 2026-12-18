#!/usr/bin/env python3
"""
Generate standardized Excel annotation templates for RAs.

Creates one .xlsx file per RA with:
- Instructions sheet (read-only reference)
- Meeting Assignments sheet (Section 1: one row per meeting)
- Speaker Labels sheet (Section 2: one row per speaker)

Pre-filled columns are color-coded light blue; RA-fillable columns are light yellow.
Data validation dropdowns are added for role and confidence columns.
"""

import csv
import os
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter


# === Configuration ===
BASE_DIR = "/Users/menglinliu/Documents/AI4SocSci/audio_participation"
BATCH_DIR = os.path.join(BASE_DIR, "output/ra_video_annotation/batch1")
ASSIGNMENTS_CSV = os.path.join(BATCH_DIR, "meeting_assignments.csv")
LABELS_CSV = os.path.join(BATCH_DIR, "speaker_labels.csv")
OUTPUT_DIR = BATCH_DIR

# Style constants
PREFILLED_FILL = PatternFill(start_color="D6EAF8", end_color="D6EAF8", fill_type="solid")  # Light blue
RA_FILL = PatternFill(start_color="FEF9E7", end_color="FEF9E7", fill_type="solid")  # Light yellow
HEADER_FILL = PatternFill(start_color="2C3E50", end_color="2C3E50", fill_type="solid")  # Dark blue
HEADER_FONT = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
NORMAL_FONT = Font(name="Calibri", size=11)
BOLD_FONT = Font(name="Calibri", bold=True, size=11)
TITLE_FONT = Font(name="Calibri", bold=True, size=14)
SUBTITLE_FONT = Font(name="Calibri", bold=True, size=12)
INSTRUCTION_FONT = Font(name="Calibri", size=11)
THIN_BORDER = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)
WRAP_ALIGNMENT = Alignment(wrap_text=True, vertical="top")
CENTER_ALIGNMENT = Alignment(horizontal="center", vertical="center")


def read_csv(path):
    """Read CSV and return list of dicts."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def create_instructions_sheet(ws):
    """Create the Instructions tab with formatted guidance."""
    ws.sheet_properties.tabColor = "4472C4"
    ws.column_dimensions["A"].width = 100

    instructions = [
        ("INSTRUCTIONS: Video-Based Speaker Annotation", TITLE_FONT),
        ("", None),
        ("Project: Measuring Citizen Participation in Local Government", SUBTITLE_FONT),
        ("PI: Prof. Menglin (Miley) Liu", SUBTITLE_FONT),
        ("", None),
        ("=" * 80, None),
        ("OVERVIEW", SUBTITLE_FONT),
        ("=" * 80, None),
        ("Watch city council meeting recordings on YouTube and label every speaker you can", INSTRUCTION_FONT),
        ("identify as either a government official or a member of the public (citizen).", INSTRUCTION_FONT),
        ("", None),
        ("This workbook has 3 sheets:", BOLD_FONT),
        ("  1. Instructions (this sheet) - Read first!", INSTRUCTION_FONT),
        ("  2. Meeting Assignments - Fill in summary counts after watching each meeting", INSTRUCTION_FONT),
        ("  3. Speaker Labels - Fill in one row per speaker you identify", INSTRUCTION_FONT),
        ("", None),
        ("=" * 80, None),
        ("WHICH COLUMNS TO FILL IN", SUBTITLE_FONT),
        ("=" * 80, None),
        ("", None),
        ("Meeting Assignments sheet:", BOLD_FONT),
        ("  The first 10 columns are pre-filled (video_id through random_timestamps).", INSTRUCTION_FONT),
        ("  Do NOT edit them. You only fill in the LAST 4 columns:", INSTRUCTION_FONT),
        ("  total_speakers_identified, total_officials, total_citizens, video_quality_notes", INSTRUCTION_FONT),
        ("", None),
        ("Speaker Labels sheet:", BOLD_FONT),
        ("  The first 5 columns are pre-filled (video_id through speaker_number).", INSTRUCTION_FONT),
        ("  Do NOT edit them. You fill in the remaining 6 columns:", INSTRUCTION_FONT),
        ("  speaker_description, role, confidence, first_seen_timestamp, how_identified, notes", INSTRUCTION_FONT),
        ("", None),
        ("  20 rows are pre-filled per meeting. Leave extra rows blank if fewer speakers.", INSTRUCTION_FONT),
        ("  If more than 20 speakers, add new rows at the bottom.", INSTRUCTION_FONT),
        ("", None),
        ("=" * 80, None),
        ("SPEAKER ROLE DEFINITIONS (two categories only)", SUBTITLE_FONT),
        ("=" * 80, None),
        ("", None),
        ("OFFICIAL: Elected representatives, government staff, and anyone who runs the meeting.", BOLD_FONT),
        ("  Includes: Mayor, council members, city manager, city clerk, city attorney,", INSTRUCTION_FONT),
        ("  department heads, planning directors, consultants presenting to the council.", INSTRUCTION_FONT),
        ("  How to recognize: Seated at the dais (elevated platform); have nameplates;", INSTRUCTION_FONT),
        ("  call for votes; lead agenda items; address each other by title", INSTRUCTION_FONT),
        ("  ('Council Member Garcia', 'Madam Mayor'); present technical reports;", INSTRUCTION_FONT),
        ("  introduced as staff ('our planning director'); present throughout the meeting.", INSTRUCTION_FONT),
        ("", None),
        ("CITIZEN: Members of the public attending or speaking at the meeting.", BOLD_FONT),
        ("  Includes: Residents, community advocates, business owners, anyone NOT part", INSTRUCTION_FONT),
        ("  of the government.", INSTRUCTION_FONT),
        ("  How to recognize: Approach the podium during public comment; introduce", INSTRUCTION_FONT),
        ("  themselves by name (often with address); speak to the council; sit in", INSTRUCTION_FONT),
        ("  audience seating; typically speak once, briefly; call in by phone.", INSTRUCTION_FONT),
        ("", None),
        (">>> Every speaker is either OFFICIAL or CITIZEN. No other categories. <<<", BOLD_FONT),
        (">>> When in doubt, government staff count as OFFICIAL. <<<", BOLD_FONT),
        ("", None),
        ("=" * 80, None),
        ("TWO TYPES OF ANNOTATION", SUBTITLE_FONT),
        ("=" * 80, None),
        ("", None),
        ("TYPE A - Full Meeting (annotation_type = 'full')", BOLD_FONT),
        ("  Watch the ENTIRE meeting from start to finish. Label EVERY speaker.", INSTRUCTION_FONT),
        ("  The 'watch_beginning_until' column will say 'end'.", INSTRUCTION_FONT),
        ("", None),
        ("TYPE B - Beginning + Random Spots (annotation_type = 'beginning + random')", BOLD_FONT),
        ("  You watch in TWO parts:", INSTRUCTION_FONT),
        ("", None),
        ("  PART 1: Watch from 0:00 to the time in 'watch_beginning_until' column.", INSTRUCTION_FONT),
        ("          Label every speaker you see.", INSTRUCTION_FONT),
        ("", None),
        ("  PART 2: Jump to each time listed in 'random_timestamps' column.", INSTRUCTION_FONT),
        ("          At each timestamp, watch 2 MINUTES of video.", INSTRUCTION_FONT),
        ("          Label any NEW speakers you see.", INSTRUCTION_FONT),
        ("", None),
        ("  EXAMPLE for V11 (110 min meeting):", BOLD_FONT),
        ("    watch_beginning_until = 16:30", INSTRUCTION_FONT),
        ("    random_timestamps = 32:54; 66:29; 75:10; 81:41; 92:54", INSTRUCTION_FONT),
        ("", None),
        ("    Step 1: Watch from 0:00 to 16:30 continuously     (16.5 min)", INSTRUCTION_FONT),
        ("    Step 2: Jump to 32:54, watch until 34:54           (2 min)", INSTRUCTION_FONT),
        ("    Step 3: Jump to 66:29, watch until 68:29           (2 min)", INSTRUCTION_FONT),
        ("    Step 4: Jump to 75:10, watch until 77:10           (2 min)", INSTRUCTION_FONT),
        ("    Step 5: Jump to 81:41, watch until 83:41           (2 min)", INSTRUCTION_FONT),
        ("    Step 6: Jump to 92:54, watch until 94:54           (2 min)", INSTRUCTION_FONT),
        ("    TOTAL watching time: ~26.5 min", BOLD_FONT),
        ("", None),
        ("    You do NOT need to watch the parts in between.", INSTRUCTION_FONT),
        ("", None),
        ("  How to jump to a timestamp on YouTube:", INSTRUCTION_FONT),
        ("    Click on the progress bar, or add &t= followed by seconds to the URL.", INSTRUCTION_FONT),
        ("    Example: &t=1800 jumps to 30:00.", INSTRUCTION_FONT),
        ("", None),
        ("=" * 80, None),
        ("WHAT TO DO IF...", SUBTITLE_FONT),
        ("=" * 80, None),
        ("  Video is unavailable: Write 'video unavailable' in video_quality_notes. Skip.", INSTRUCTION_FONT),
        ("  Audio only (no video): Still label using audio cues. Note 'audio only'.", INSTRUCTION_FONT),
        ("  Poor audio quality: Do your best. Mark 'low' confidence. Note the issue.", INSTRUCTION_FONT),
        ("  Can't tell role: Make your best guess (official or citizen). Mark 'low' confidence.", INSTRUCTION_FONT),
        ("  Speaker talks a long time: One row per speaker only.", INSTRUCTION_FONT),
        ("  Someone reads a citizen letter: Label the reader (official), not the writer.", INSTRUCTION_FONT),
        ("  Citizen calls in by phone: Label as 'citizen'. Note 'phone call'.", INSTRUCTION_FONT),
        ("", None),
        ("=" * 80, None),
        ("SAVING AND SUBMITTING", SUBTITLE_FONT),
        ("=" * 80, None),
        ("  Save frequently - after every meeting!", INSTRUCTION_FONT),
        ("  When done, save as: Annotation_[YourName]_[date].xlsx", INSTRUCTION_FONT),
        ("  Send to Prof. Liu when you complete your assigned batch.", INSTRUCTION_FONT),
        ("", None),
        ("Questions? Email or message Prof. Liu with the video_id and a description.", INSTRUCTION_FONT),
    ]

    for i, (text, font) in enumerate(instructions, start=1):
        cell = ws.cell(row=i, column=1, value=text)
        if font:
            cell.font = font
        else:
            cell.font = INSTRUCTION_FONT



def create_meeting_assignments_sheet(ws, meetings):
    """Create the Meeting Assignments tab (Section 1)."""
    ws.sheet_properties.tabColor = "548235"

    # Define columns: (header, width, is_prefilled)
    columns = [
        ("video_id", 10, True),
        ("city", 22, True),
        ("state", 16, True),
        ("meeting_title", 55, True),
        ("meeting_date", 14, True),
        ("youtube_url", 50, True),
        ("video_length_min", 16, True),
        ("annotation_type", 22, True),
        ("watch_beginning_until", 22, True),
        ("random_timestamps", 45, True),
        ("total_speakers_identified", 22, False),
        ("total_officials", 15, False),
        ("total_citizens", 15, False),
        ("video_quality_notes", 35, False),
    ]

    # Write headers
    for col_idx, (header, width, is_prefilled) in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # Write data rows
    for row_idx, meeting in enumerate(meetings, start=2):
        for col_idx, (header, _, is_prefilled) in enumerate(columns, start=1):
            value = meeting.get(header, "")
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = NORMAL_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=(header in ["meeting_title", "random_timestamps"]))

            if is_prefilled:
                cell.fill = PREFILLED_FILL
            else:
                cell.fill = RA_FILL

    # Make youtube_url clickable
    url_col = 6  # youtube_url column
    for row_idx in range(2, len(meetings) + 2):
        cell = ws.cell(row=row_idx, column=url_col)
        url = cell.value
        if url:
            cell.hyperlink = url
            cell.font = Font(name="Calibri", size=11, color="0563C1", underline="single")

    # Freeze top row
    ws.freeze_panes = "A2"

    # Add a note at the top using row height
    ws.row_dimensions[1].height = 30


def create_speaker_labels_sheet(ws, labels):
    """Create the Speaker Labels tab (Section 2) with data validation."""
    ws.sheet_properties.tabColor = "BF8F00"

    # Define columns: (header, width, is_prefilled)
    columns = [
        ("video_id", 10, True),
        ("city", 22, True),
        ("meeting_title", 50, True),
        ("youtube_url", 50, True),
        ("speaker_number", 15, True),
        ("speaker_description", 40, False),
        ("role", 12, False),
        ("confidence", 12, False),
        ("first_seen_timestamp", 20, False),
        ("how_identified", 45, False),
        ("notes", 35, False),
    ]

    # Write headers
    for col_idx, (header, width, is_prefilled) in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx, value=header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # Write data rows
    for row_idx, label in enumerate(labels, start=2):
        for col_idx, (header, _, is_prefilled) in enumerate(columns, start=1):
            value = label.get(header, "")
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            cell.font = NORMAL_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(vertical="top", wrap_text=(header in ["meeting_title", "how_identified"]))

            if is_prefilled:
                cell.fill = PREFILLED_FILL
            else:
                cell.fill = RA_FILL

    # Make youtube_url clickable
    url_col = 4  # youtube_url column
    for row_idx in range(2, len(labels) + 2):
        cell = ws.cell(row=row_idx, column=url_col)
        url = cell.value
        if url:
            cell.hyperlink = url
            cell.font = Font(name="Calibri", size=11, color="0563C1", underline="single")

    # Add data validation for 'role' column (column 7)
    role_validation = DataValidation(
        type="list",
        formula1='"official,citizen"',
        allow_blank=True,
    )
    role_validation.error = "Please select: official or citizen"
    role_validation.errorTitle = "Invalid Role"
    role_validation.prompt = "Select the speaker's role"
    role_validation.promptTitle = "Speaker Role"
    role_validation.showErrorMessage = True
    role_validation.showInputMessage = True
    last_row = len(labels) + 1
    role_validation.add(f"G2:G{last_row}")
    ws.add_data_validation(role_validation)

    # Add data validation for 'confidence' column (column 8)
    conf_validation = DataValidation(
        type="list",
        formula1='"high,medium,low"',
        allow_blank=True,
    )
    conf_validation.error = "Please select: high, medium, or low"
    conf_validation.errorTitle = "Invalid Confidence"
    conf_validation.prompt = "How confident are you in this label?"
    conf_validation.promptTitle = "Confidence Level"
    conf_validation.showErrorMessage = True
    conf_validation.showInputMessage = True
    conf_validation.add(f"H2:H{last_row}")
    ws.add_data_validation(conf_validation)

    # Freeze top row
    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 30


def main():
    # Read data
    meetings = read_csv(ASSIGNMENTS_CSV)
    labels = read_csv(LABELS_CSV)

    print(f"Loaded {len(meetings)} meetings and {len(labels)} speaker label rows")

    # Create the template workbook
    wb = Workbook()

    # Sheet 1: Instructions
    ws_instructions = wb.active
    ws_instructions.title = "Instructions"
    create_instructions_sheet(ws_instructions)

    # Sheet 2: Meeting Assignments
    ws_meetings = wb.create_sheet("Meeting Assignments")
    create_meeting_assignments_sheet(ws_meetings, meetings)

    # Sheet 3: Speaker Labels
    ws_labels = wb.create_sheet("Speaker Labels")
    create_speaker_labels_sheet(ws_labels, labels)

    # Save the template
    template_path = os.path.join(OUTPUT_DIR, "Annotation_Template.xlsx")
    wb.save(template_path)
    print(f"Saved template: {template_path}")

    # Also create individual copies for RAs (blank, ready to distribute)
    for ra_name in ["RA3", "RA2", "RA1"]:
        ra_path = os.path.join(OUTPUT_DIR, f"Annotation_{ra_name}.xlsx")
        wb.save(ra_path)
        print(f"Saved RA copy: {ra_path}")

    print("\nDone! Files created:")
    print(f"  Template:  {template_path}")
    print(f"  RA copies: Annotation_RA3.xlsx, Annotation_RA2.xlsx, Annotation_RA1.xlsx")


if __name__ == "__main__":
    main()

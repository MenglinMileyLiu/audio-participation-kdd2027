#!/usr/bin/env python3
"""
Production 5-Shot Classifier: Official vs Citizen — All Cities
===============================================================

Single-pass 5-shot classification using FIXED exemplars from ground truth.
Complement to production_classify.py (which uses temporal bootstrapping).

Method:
  - 5 fixed exemplars per city (4 official + 1 citizen) from Round 3 ground truth
  - Interleaved order: official, official, citizen, official, official
  - Same prompt, model, and speaker-level multi-clip approach as production_classify.py

Resume behavior:
  - Results are saved after EVERY SPEAKER (not just after each meeting)
  - On --resume, skips individual speakers already in the results CSV
  - Safe to interrupt (Ctrl+C) at any time — no work is lost

Purpose:
  Running this + bootstrapping enables the AND-ensemble (best method, 93.2% in pilot).

Output:
  output/production_results_5shot/{city}_5shot_results.csv
  output/production_results_5shot/ALL_CITIES_5shot_results.csv

Usage:
  export GEMINI_API_KEY="your-key"

  python3 scripts/production_5shot.py --resume             # recommended
  python3 scripts/production_5shot.py --city Brockton      # single city
  python3 scripts/production_5shot.py --dry-run            # no API calls
  python3 scripts/production_5shot.py --limit 5            # first 5 meetings (testing)
"""

import argparse
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST     = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
GROUND_TRUTH = PROJECT_ROOT / "output" / "ground_truth" / "GROUND_TRUTH_CONSOLIDATED.csv"
OUTPUT_DIR   = PROJECT_ROOT / "output" / "production_results_5shot"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEFAULT_MODEL  = "gemini-2.5-flash"
N_OFFICIALS    = 4     # official exemplars per city
N_CITIZENS     = 1     # citizen exemplars per city
MAX_CLIPS      = 3     # clips sent per target speaker
RETRY_LIMIT    = 5
RETRY_DELAY    = 10    # seconds — base delay, grows exponentially (10, 30, 90, ...)
API_TIMEOUT    = 90    # seconds — hard timeout per API call

# Rate limiter — enforced globally across all worker threads
_rate_lock      = threading.Lock()
_call_times: list = []

def _rate_limit(max_rpm: int):
    """Block until we are below max_rpm calls in the last 60 seconds."""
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

# ---- EXACT same prompt as production_classify.py ----
PROMPT = """Listen to this audio clip from a city council meeting.

Classify the speaker as either:
- "official" (government official or staff member)
- "citizen" (member of the public)

Respond with ONLY ONE WORD: either "official" or "citizen"

Response (one word only):"""

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(OUTPUT_DIR / "production_5shot.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# Graceful shutdown on Ctrl+C
_shutdown_requested = False

def _signal_handler(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    log.info("\n  Shutdown requested — finishing current speaker then saving...")

signal.signal(signal.SIGINT, _signal_handler)

# =============================================================================
# GEMINI HELPERS  (same as production_classify.py)
# =============================================================================

def _make_client():
    """Create a fresh google-genai client with HTTP timeout."""
    from google import genai
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options={"timeout": API_TIMEOUT * 1000},
    )
    return client


def _extract_usage(response) -> dict:
    """Extract token counts from Gemini response."""
    usage = {"prompt_tokens": 0, "response_tokens": 0, "total_tokens": 0}
    try:
        meta = response.usage_metadata
        usage["prompt_tokens"]   = getattr(meta, "prompt_token_count",     0) or 0
        usage["response_tokens"] = getattr(meta, "candidates_token_count", 0) or 0
        usage["total_tokens"]    = usage["prompt_tokens"] + usage["response_tokens"]
    except Exception:
        pass
    return usage


def _parse_label(text: str) -> str:
    """Parse model response into official/citizen/unknown."""
    t = text.strip().lower()
    if "citizen" in t:
        return "citizen"
    if "official" in t:
        return "official"
    return "unknown"


MAX_RPM = 200


# =============================================================================
# EXEMPLAR SELECTION — FIXED PER CITY
# =============================================================================

def select_fixed_exemplars(ground_truth_path: Path) -> dict:
    """
    Pre-select FIXED exemplars for each production city from ground truth.
    4 officials + 1 citizen per city, interleaved order.

    Returns:
        dict: {city_name: [(audio_path_str, label_str), ...]}
    """
    gt = pd.read_csv(ground_truth_path)

    prod_cities = ['Asbury_Park', 'Brockton', 'Inglewood', 'Jersey_City', 'New_Brunswick']
    city_exemplars = {}

    for city in prod_cities:
        city_df = gt[gt['city'] == city].copy()
        city_df = city_df[city_df['audio_path'].notna()]
        officials = city_df[city_df['final_label'] == 'official']
        citizens = city_df[city_df['final_label'] == 'citizen']

        if len(officials) < N_OFFICIALS or len(citizens) < N_CITIZENS:
            log.warning(f"  {city}: insufficient exemplars "
                       f"(officials={len(officials)}, citizens={len(citizens)})")
            continue

        sel_off = officials.sample(n=N_OFFICIALS, random_state=42)
        sel_cit = citizens.sample(n=N_CITIZENS, random_state=42)

        off_exemplars = []
        for _, row in sel_off.iterrows():
            path = str(PROJECT_ROOT / row['audio_path'])
            if Path(path).exists():
                off_exemplars.append((path, 'official'))

        cit_exemplars = []
        for _, row in sel_cit.iterrows():
            path = str(PROJECT_ROOT / row['audio_path'])
            if Path(path).exists():
                cit_exemplars.append((path, 'citizen'))

        if len(off_exemplars) < N_OFFICIALS or len(cit_exemplars) < N_CITIZENS:
            log.warning(f"  {city}: some exemplar audio files missing")
            continue

        # Interleave: official, official, citizen, official, official
        interleaved = [
            off_exemplars[0],
            off_exemplars[1],
            cit_exemplars[0],
            off_exemplars[2],
            off_exemplars[3],
        ]

        city_exemplars[city] = interleaved
        log.info(f"  {city}: 5 exemplars selected (4 off + 1 cit)")

    return city_exemplars


# =============================================================================
# CLASSIFY ONE SPEAKER
# =============================================================================

def classify_speaker_api(query_clips: list,
                         exemplars: list,
                         model_name: str = DEFAULT_MODEL) -> tuple:
    """
    Classify a speaker given their audio clips and fixed exemplars.

    query_clips : list of absolute path strings (up to MAX_CLIPS)
    exemplars   : list of (audio_path_str, label_str) — 5 fixed exemplars
    Returns     : (label, response_text, usage_dict, wall_time_sec)
    """
    from google.genai import types as gentypes

    client = _make_client()
    t0 = time.time()
    uploaded = []

    try:
        def _upload(path):
            f = client.files.upload(file=path)
            while f.state.name == "PROCESSING":
                time.sleep(0.5)
                f = client.files.get(name=f.name)
            uploaded.append(f)
            return f

        content = []

        # Few-shot exemplars (fixed, interleaved)
        for i, (ex_path, ex_label) in enumerate(exemplars):
            content.append(f"Example {i+1} - This speaker is: {ex_label}")
            content.append(_upload(ex_path))

        # Query: one or more clips from the target speaker
        content.append("\nNow classify this audio segment:")
        if len(query_clips) > 1:
            content.append(
                f"The following {len(query_clips)} clips are all from "
                f"the SAME speaker. Classify this speaker:"
            )
        for qp in query_clips:
            content.append(_upload(qp))

        content.append(PROMPT)

        config = gentypes.GenerateContentConfig(temperature=0.0)
        _rate_limit(MAX_RPM)
        response = client.models.generate_content(
            model=model_name,
            contents=content,
            config=config,
        )
        wall_time = time.time() - t0
        usage = _extract_usage(response)
        label = _parse_label(response.text)
        return label, response.text.strip(), usage, wall_time

    except Exception as e:
        return "error", str(e)[:200], {}, time.time() - t0

    finally:
        for f in uploaded:
            try:
                client.files.delete(name=f.name)
            except Exception:
                pass


# =============================================================================
# DATA HELPERS  (same as production_classify.py)
# =============================================================================

def build_speaker_table(df_meeting: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse clip-level manifest rows into one row per speaker.
    Selects up to MAX_CLIPS representative clips (first, middle, last).
    """
    rows = []
    for speaker_id, grp in df_meeting.groupby("speaker_id"):
        valid = grp[
            grp["audio_path"].notna() &
            (grp["audio_path"] != "")
        ].copy()
        valid["abs_path"] = valid["audio_path"].apply(
            lambda p: str(PROJECT_ROOT / p) if p else ""
        )
        valid = valid[valid["abs_path"].apply(lambda p: Path(p).exists())]

        if valid.empty:
            continue

        valid = valid.sort_values("start_time").reset_index(drop=True)
        n = len(valid)
        idxs = sorted({0, n // 2, n - 1})
        clips = [valid.iloc[i]["abs_path"] for i in idxs]

        rows.append({
            "speaker_id":       speaker_id,
            "first_appearance": valid["start_time"].min(),
            "total_sec":        grp["duration_seconds"].sum().round(1),
            "n_clips":          n,
            "all_clips":        clips,
        })

    return pd.DataFrame(rows).sort_values("first_appearance").reset_index(drop=True)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Production 5-shot classifier — fixed exemplars from ground truth"
    )
    parser.add_argument("--city",    type=str, default=None,
                        help="Process only this city (default: all).")
    parser.add_argument("--model",   type=str, default=DEFAULT_MODEL,
                        help=f"Gemini model. Default: {DEFAULT_MODEL}")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip speakers already in results file (speaker-level resume).")
    parser.add_argument("--dry-run", action="store_true",
                        help="No API calls — verify pipeline structure only.")
    parser.add_argument("--limit",   type=int, default=None,
                        help="Process only first N meetings per city (for testing).")
    parser.add_argument("--rpm",     type=int, default=200,
                        help="Max API calls per minute (default: 200).")
    args = parser.parse_args()

    if not args.dry_run:
        if not GEMINI_API_KEY:
            log.error("GEMINI_API_KEY not set.  Run: export GEMINI_API_KEY='your-key'")
            sys.exit(1)
        try:
            from google import genai  # noqa: F401
        except ImportError:
            log.error("google-genai not installed.  Run: pip install google-genai")
            sys.exit(1)

    log.info("=" * 60)
    log.info("PRODUCTION 5-SHOT CLASSIFIER (fixed exemplars)")
    log.info(f"  Model      : {args.model}")
    log.info(f"  Temperature: 0.0")
    log.info(f"  Exemplars  : {N_OFFICIALS} official + {N_CITIZENS} citizen per city")
    log.info(f"  Order      : interleaved (off, off, cit, off, off)")
    log.info(f"  Max clips  : {MAX_CLIPS} per target speaker")
    log.info(f"  Resume     : {args.resume}")
    log.info(f"  Dry run    : {args.dry_run}")
    log.info(f"  RPM cap    : {args.rpm}")
    log.info("=" * 60)

    global MAX_RPM
    MAX_RPM = args.rpm

    # Select fixed exemplars from ground truth
    log.info("\nSelecting fixed exemplars from ground truth...")
    city_exemplars = select_fixed_exemplars(GROUND_TRUTH)
    if not city_exemplars:
        log.error("No exemplars could be selected. Check ground truth file.")
        sys.exit(1)

    log.info(f"\nExemplars selected for {len(city_exemplars)} cities:")
    for city, exs in city_exemplars.items():
        labels = [lbl for _, lbl in exs]
        log.info(f"  {city}: {labels}")

    # Load manifest
    df = pd.read_csv(MANIFEST)
    df["audio_path"] = df["audio_path"].fillna("")
    df["audio_file"] = df["audio_file"].fillna("")

    cities = sorted(df["city"].unique())
    if args.city:
        if args.city not in cities:
            log.error(f"Unknown city '{args.city}'. Valid: {cities}")
            sys.exit(1)
        cities = [args.city]

    # Filter to cities that have exemplars
    cities = [c for c in cities if c in city_exemplars]
    if not cities:
        log.error("No cities with valid exemplars found in manifest.")
        sys.exit(1)

    log.info(f"\nCities    : {cities}")
    log.info(f"Meetings  : {df[df['city'].isin(cities)]['meeting'].nunique():,}")
    log.info(f"Speakers  : ~{df[df['city'].isin(cities)].groupby(['city','meeting','speaker_id']).ngroups:,}")

    # Warm up connection
    if not args.dry_run:
        log.info("Warming up Gemini connection...")
        try:
            client = _make_client()
            _ = list(client.files.list())
            log.info("  Connection OK")
        except Exception as e:
            log.warning(f"  Warmup warning (will retry on first call): {e}")

    grand_total = []

    for city in cities:
        if _shutdown_requested:
            break

        city_df  = df[df["city"] == city]
        meetings = sorted(city_df["meeting"].unique())
        out_path = OUTPUT_DIR / f"{city}_5shot_results.csv"
        exemplars = city_exemplars[city]

        # ---- SPEAKER-LEVEL RESUME ----
        # Load existing results and build set of already-done (meeting, speaker_id)
        done_speakers: set = set()
        city_rows: list = []
        if args.resume and out_path.exists():
            existing = pd.read_csv(out_path)
            done_speakers = set(zip(existing["meeting"], existing["speaker_id"]))
            city_rows = existing.to_dict("records")
            log.info(f"\n{city}: {len(done_speakers)} speakers already done, will skip.")

        if args.limit:
            meetings = meetings[:args.limit]

        log.info(f"\n{'='*50}")
        log.info(f"CITY: {city}  ({len(meetings)} meetings)")

        n_classified = n_skipped = 0

        for meeting in tqdm(meetings, desc=city):
            if _shutdown_requested:
                break

            df_m = city_df[city_df["meeting"] == meeting]
            speakers = build_speaker_table(df_m)

            if speakers.empty:
                continue

            for _, spk in speakers.iterrows():
                if _shutdown_requested:
                    break

                sid = spk["speaker_id"]

                # Skip if already classified
                if (meeting, sid) in done_speakers:
                    n_skipped += 1
                    continue

                clips = spk["all_clips"][:MAX_CLIPS]

                # Classify
                if args.dry_run:
                    label, resp, usage, wt = "official", "DRY_RUN", {}, 0.0
                else:
                    label, resp, usage, wt = "error", "not_run", {}, 0.0
                    for attempt in range(RETRY_LIMIT):
                        label, resp, usage, wt = classify_speaker_api(
                            clips, exemplars, args.model
                        )
                        if label != "error":
                            break
                        if attempt < RETRY_LIMIT - 1:
                            # Exponential backoff: 10s, 30s, 90s, ...
                            backoff = RETRY_DELAY * (3 ** attempt)
                            log.warning(
                                f"    Retry {attempt+1}/{RETRY_LIMIT} "
                                f"{sid} (backoff {backoff}s): {resp[:80]}"
                            )
                            time.sleep(backoff)

                # Record result
                result = {
                    "city":             city,
                    "meeting":          meeting,
                    "speaker_id":       sid,
                    "method":           "5shot_fixed",
                    "label":            label,
                    "first_appearance": round(spk["first_appearance"], 1),
                    "total_sec":        spk["total_sec"],
                    "n_clips_sent":     len(clips),
                    "n_exemplars":      len(exemplars),
                    "response_text":    resp[:200] if isinstance(resp, str) else str(resp)[:200],
                    "prompt_tokens":    usage.get("prompt_tokens", 0),
                    "response_tokens":  usage.get("response_tokens", 0),
                    "wall_time_sec":    round(wt, 2),
                }
                city_rows.append(result)
                n_classified += 1

                # SAVE AFTER EVERY SPEAKER — no work lost on crash/interrupt
                pd.DataFrame(city_rows).to_csv(out_path, index=False)

            # Log progress after each meeting
            n_off = sum(1 for r in city_rows if r["meeting"] == meeting and r["label"] == "official")
            n_cit = sum(1 for r in city_rows if r["meeting"] == meeting and r["label"] == "citizen")
            if n_off + n_cit > 0:
                log.info(f"  [OK] {meeting[:55]}  off={n_off} cit={n_cit}")

        log.info(f"\n{city}: {n_classified} classified, {n_skipped} skipped (already done)")
        grand_total.extend(city_rows)

    # Combined output
    if grand_total:
        combined = pd.DataFrame(grand_total)
        combined_path = OUTPUT_DIR / "ALL_CITIES_5shot_results.csv"
        combined.to_csv(combined_path, index=False)

        log.info("\n" + "=" * 60)
        if _shutdown_requested:
            log.info("INTERRUPTED — partial results saved. Run with --resume to continue.")
        else:
            log.info("DONE")
        log.info(f"Total speakers classified : {len(combined):,}")
        log.info(f"Label distribution:\n{combined['label'].value_counts().to_string()}")
        log.info(f"By city:\n{combined.groupby('city')['label'].value_counts().to_string()}")
        log.info(f"\nFinal results: {combined_path}")


if __name__ == "__main__":
    main()

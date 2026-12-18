#!/usr/bin/env python3
"""
Production Window 2b Classifier: Official vs Citizen — All Cities
==================================================================

Window-3 classification with neighbor labels (hybrid method from exp2).
Sends 1 before + query + 1 after speaker audio, with Pass 3 bootstrap
labels for neighbors, to classify the query speaker.

This provides a third independent classification signal alongside:
  - 5-shot fixed exemplars (production_5shot.py)
  - Pass 3 temporal bootstrapping (production_classify.py)

Enabling majority voting across 3 methods and deeper agreement analysis.

Method:
  - Window = 3 speakers: 1 before (chronologically) + query + 1 after
  - Neighbor order determined by first_appearance in speaker table
  - Neighbor labels sourced from Pass 3 bootstrap results
  - Up to 3 clips for query speaker, 1 clip per neighbor speaker
  - Same prompt structure as exp2_multiagent.py variant 2b

Resume behavior:
  - Results saved after EVERY SPEAKER (not just after each meeting)
  - On --resume, skips individual speakers already in the results CSV
  - Safe to interrupt (Ctrl+C) at any time — no work is lost

Output:
  output/production_results_window2b/{city}_window2b_results.csv
  output/production_results_window2b/ALL_CITIES_window2b_results.csv

Usage:
  export GEMINI_API_KEY="your-key"

  python3 scripts/production_window2b.py --dry-run --limit 2   # verify pipeline
  python3 scripts/production_window2b.py --city Asbury_Park --limit 1
  python3 scripts/production_window2b.py --resume              # full production run
"""

import argparse
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# =============================================================================
# CONFIGURATION
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST     = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"
PASS3_FILE   = PROJECT_ROOT / "output" / "production_results" / "ALL_CITIES_pass3_results.csv"
OUTPUT_DIR   = PROJECT_ROOT / "output" / "production_results_window2b"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEFAULT_MODEL  = "gemini-2.5-flash"
MAX_CLIPS      = 3     # clips sent per query speaker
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

# ---- Prompt adapted from exp2_multiagent.py PROMPT_2B ----
PROMPT_2B = """You are listening to {n} consecutive audio clips from a city council meeting, in chronological order.

{audio_descriptions}

Based on the meeting context, the neighboring classifications, and audio characteristics, classify the TARGET speaker ({target_label}) as either:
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
        logging.FileHandler(OUTPUT_DIR / "production_window2b.log", mode="a"),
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

MAX_RPM = 200

# =============================================================================
# GEMINI HELPERS  (same as production_5shot.py)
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


# =============================================================================
# DATA HELPERS
# =============================================================================

def load_pass3_labels(pass3_path: Path) -> dict:
    """
    Load Pass 3 bootstrap labels from ALL_CITIES_pass3_results.csv.
    Filters to pass==3 and label in [official, citizen].

    Returns:
        dict: (city, meeting, speaker_id) -> label
    """
    if not pass3_path.exists():
        log.error(f"Pass 3 file not found: {pass3_path}")
        sys.exit(1)

    df = pd.read_csv(pass3_path)
    df = df[df["pass"] == 3].copy()
    df = df[df["label"].isin(["official", "citizen"])]

    labels = {}
    for _, r in df.iterrows():
        labels[(r["city"], r["meeting"], r["speaker_id"])] = r["label"]

    log.info(f"Loaded {len(labels):,} Pass 3 labels from {pass3_path.name}")
    return labels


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


def select_speaker_window(speaker_idx: int, speakers_df: pd.DataFrame) -> dict:
    """
    Given a speaker index in the sorted speaker table, select the immediately
    preceding and following speakers (different speaker_id).

    Returns dict with keys:
        before: row (Series) or None
        query:  row (Series)
        after:  row (Series) or None
    """
    query = speakers_df.iloc[speaker_idx]
    n = len(speakers_df)

    before = speakers_df.iloc[speaker_idx - 1] if speaker_idx > 0 else None
    after  = speakers_df.iloc[speaker_idx + 1] if speaker_idx < n - 1 else None

    return {"before": before, "query": query, "after": after}


# =============================================================================
# CLASSIFY ONE SPEAKER (WINDOW 2B)
# =============================================================================

def classify_window_api(query_clips: list,
                        window: dict,
                        pass3_labels: dict,
                        city: str,
                        meeting: str,
                        model_name: str = DEFAULT_MODEL) -> tuple:
    """
    Classify a speaker using window context (neighbor audio + labels).

    query_clips : list of absolute path strings (up to MAX_CLIPS)
    window      : dict with before/query/after rows
    pass3_labels: dict (city, meeting, speaker_id) -> label
    Returns     : (label, response_text, usage_dict, wall_time_sec,
                   neighbor_before_id, neighbor_after_id,
                   neighbor_before_label, neighbor_after_label)
    """
    from google.genai import types as gentypes

    client = _make_client()
    t0 = time.time()
    uploaded = []

    neighbor_before_id = ""
    neighbor_after_id = ""
    neighbor_before_label = ""
    neighbor_after_label = ""

    try:
        def _upload(path):
            f = client.files.upload(file=path)
            while f.state.name == "PROCESSING":
                time.sleep(0.5)
                f = client.files.get(name=f.name)
            uploaded.append(f)
            return f

        content = []
        descriptions = []
        audio_num = 0

        # --- Before neighbor ---
        before = window["before"]
        if before is not None:
            before_clips = before.get("all_clips", [])
            if before_clips and Path(before_clips[0]).exists():
                audio_num += 1
                neighbor_before_id = before["speaker_id"]
                key = (city, meeting, neighbor_before_id)
                neighbor_before_label = pass3_labels.get(key, "unknown")
                desc = f"Audio {audio_num}: [This speaker was classified as: {neighbor_before_label}] (before the target)"
                descriptions.append(desc)
                content.append(desc)
                content.append(_upload(before_clips[0]))

        # --- Query speaker (up to MAX_CLIPS) ---
        target_label = None
        for qp in query_clips:
            audio_num += 1
            desc = f"Audio {audio_num}: [TARGET - classify this speaker]"
            if target_label is None:
                target_label = f"Audio {audio_num}"
            descriptions.append(desc)
            content.append(desc)
            content.append(_upload(qp))

        # --- After neighbor ---
        after = window["after"]
        if after is not None:
            after_clips = after.get("all_clips", [])
            if after_clips and Path(after_clips[0]).exists():
                audio_num += 1
                neighbor_after_id = after["speaker_id"]
                key = (city, meeting, neighbor_after_id)
                neighbor_after_label = pass3_labels.get(key, "unknown")
                desc = f"Audio {audio_num}: [This speaker was classified as: {neighbor_after_label}] (after the target)"
                descriptions.append(desc)
                content.append(desc)
                content.append(_upload(after_clips[0]))

        prompt = PROMPT_2B.format(
            n=audio_num,
            audio_descriptions="\n".join(descriptions),
            target_label=target_label or "Audio 1",
        )
        content.append(prompt)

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
        return (label, response.text.strip(), usage, wall_time,
                neighbor_before_id, neighbor_after_id,
                neighbor_before_label, neighbor_after_label)

    except Exception as e:
        return ("error", str(e)[:200], {}, time.time() - t0,
                neighbor_before_id, neighbor_after_id,
                neighbor_before_label, neighbor_after_label)

    finally:
        for f in uploaded:
            try:
                client.files.delete(name=f.name)
            except Exception:
                pass


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Production Window 2b classifier — neighbor audio + Pass 3 labels"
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
    log.info("PRODUCTION WINDOW 2B CLASSIFIER (neighbor audio + labels)")
    log.info(f"  Model      : {args.model}")
    log.info(f"  Temperature: 0.0")
    log.info(f"  Window     : 3 speakers (1 before + query + 1 after)")
    log.info(f"  Max clips  : {MAX_CLIPS} per query speaker, 1 per neighbor")
    log.info(f"  Resume     : {args.resume}")
    log.info(f"  Dry run    : {args.dry_run}")
    log.info(f"  RPM cap    : {args.rpm}")
    log.info("=" * 60)

    global MAX_RPM
    MAX_RPM = args.rpm

    # Load Pass 3 labels
    log.info("\nLoading Pass 3 bootstrap labels...")
    pass3_labels = load_pass3_labels(PASS3_FILE)

    label_counts = pd.Series(list(pass3_labels.values())).value_counts()
    log.info(f"  Pass 3 label distribution: {dict(label_counts)}")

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

    log.info(f"\nCities    : {cities}")
    log.info(f"Meetings  : {df[df['city'].isin(cities)]['meeting'].nunique():,}")
    log.info(f"Speakers  : ~{df[df['city'].isin(cities)].groupby(['city','meeting','speaker_id']).ngroups:,}")

    # Dry run: show pipeline summary and example windows
    if args.dry_run:
        log.info("\n--- DRY RUN: verifying pipeline ---")
        for city in cities:
            city_df = df[df["city"] == city]
            meetings = sorted(city_df["meeting"].unique())
            if args.limit:
                meetings = meetings[:args.limit]

            for meeting in meetings:
                df_m = city_df[city_df["meeting"] == meeting]
                speakers = build_speaker_table(df_m)
                if speakers.empty:
                    log.info(f"  [SKIP] {meeting[:60]} — no valid clips")
                    continue

                log.info(f"\n  Meeting: {meeting[:60]}")
                log.info(f"    Speakers: {len(speakers)}")

                for i, (_, spk) in enumerate(speakers.iterrows()):
                    window = select_speaker_window(i, speakers)
                    sid = spk["speaker_id"]
                    clips = spk["all_clips"][:MAX_CLIPS]

                    before = window["before"]
                    after = window["after"]

                    before_id = before["speaker_id"] if before is not None else "NONE"
                    after_id = after["speaker_id"] if after is not None else "NONE"

                    before_label = "N/A"
                    after_label = "N/A"
                    if before is not None:
                        before_label = pass3_labels.get((city, meeting, before_id), "unknown")
                    if after is not None:
                        after_label = pass3_labels.get((city, meeting, after_id), "unknown")

                    log.info(
                        f"    [{i:3d}] {sid}  "
                        f"clips={len(clips)}  "
                        f"before={before_id}({before_label})  "
                        f"after={after_id}({after_label})  "
                        f"t={spk['first_appearance']:.1f}s"
                    )

        log.info("\n--- DRY RUN complete — no API calls made ---")
        return

    # Warm up connection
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
        out_path = OUTPUT_DIR / f"{city}_window2b_results.csv"

        # ---- SPEAKER-LEVEL RESUME ----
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

            for i, (_, spk) in enumerate(speakers.iterrows()):
                if _shutdown_requested:
                    break

                sid = spk["speaker_id"]

                # Skip if already classified
                if (meeting, sid) in done_speakers:
                    n_skipped += 1
                    continue

                clips = spk["all_clips"][:MAX_CLIPS]
                window = select_speaker_window(i, speakers)

                # Classify with retries
                label, resp, usage, wt = "error", "not_run", {}, 0.0
                nb_id, na_id, nb_label, na_label = "", "", "", ""

                for attempt in range(RETRY_LIMIT):
                    (label, resp, usage, wt,
                     nb_id, na_id, nb_label, na_label) = classify_window_api(
                        clips, window, pass3_labels, city, meeting, args.model
                    )
                    if label != "error":
                        break
                    if attempt < RETRY_LIMIT - 1:
                        backoff = RETRY_DELAY * (3 ** attempt)
                        log.warning(
                            f"    Retry {attempt+1}/{RETRY_LIMIT} "
                            f"{sid} (backoff {backoff}s): {resp[:80]}"
                        )
                        time.sleep(backoff)

                # Compute actual window size
                window_size = 1  # query always present
                if nb_id:
                    window_size += 1
                if na_id:
                    window_size += 1

                # Record result
                result = {
                    "city":                 city,
                    "meeting":              meeting,
                    "speaker_id":           sid,
                    "method":               "window2b",
                    "label":                label,
                    "window_size":          window_size,
                    "neighbor_before_id":   nb_id,
                    "neighbor_after_id":    na_id,
                    "neighbor_before_label": nb_label,
                    "neighbor_after_label": na_label,
                    "first_appearance":     round(spk["first_appearance"], 1),
                    "total_sec":            spk["total_sec"],
                    "n_clips_sent":         len(clips),
                    "response_text":        resp[:200] if isinstance(resp, str) else str(resp)[:200],
                    "prompt_tokens":        usage.get("prompt_tokens", 0),
                    "response_tokens":      usage.get("response_tokens", 0),
                    "wall_time_sec":        round(wt, 2),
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
        combined_path = OUTPUT_DIR / "ALL_CITIES_window2b_results.csv"
        combined.to_csv(combined_path, index=False)

        log.info("\n" + "=" * 60)
        if _shutdown_requested:
            log.info("INTERRUPTED — partial results saved. Run with --resume to continue.")
        else:
            log.info("DONE")
        log.info(f"Total speakers classified : {len(combined):,}")
        log.info(f"Label distribution:\n{combined['label'].value_counts().to_string()}")
        log.info(f"By city:\n{combined.groupby('city')['label'].value_counts().to_string()}")

        # Window size statistics
        log.info(f"\nWindow size distribution:\n{combined['window_size'].value_counts().sort_index().to_string()}")

        # Neighbor label usage
        n_with_before = (combined['neighbor_before_id'] != '').sum()
        n_with_after = (combined['neighbor_after_id'] != '').sum()
        log.info(f"\nNeighbor coverage: {n_with_before} with before, {n_with_after} with after")

        log.info(f"\nFinal results: {combined_path}")


if __name__ == "__main__":
    main()

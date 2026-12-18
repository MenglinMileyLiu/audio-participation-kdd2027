#!/usr/bin/env python3
"""
Production Classifier: Official vs Citizen — All 6 Cities
==========================================================

Reads ALL_CITIES_MANIFEST.csv and classifies every unique speaker
in every meeting using the same Gemini-based methods validated in the
experiment scripts (exp1_temporal_exemplars.py, exp2_multiagent.py).

NOTE: This script does NOT modify the experiment scripts. It reuses
the same PROMPT and the same Gemini API call pattern.

Method (--passes flag):
  Pass 0  — Zero-shot: no exemplars
  Pass 1+ — Temporal bootstrapping: use previous-pass labels as k=4
             nearest-neighbor exemplars (same logic as exp1 variant 1c/1d)

Classification unit = one SPEAKER per meeting.
  - Sends up to 3 clips from that speaker in one Gemini call.
  - Returns one label (official / citizen) per speaker.

Output:
  output/production_results/{city}_pass{N}_results.csv  ← per city, per pass
  output/production_results/ALL_CITIES_pass{N}_results.csv ← combined final

Usage:
  export GEMINI_API_KEY="your-key"

  python scripts/production_classify.py --passes 0        # zero-shot only
  python scripts/production_classify.py --passes 3        # full bootstrap (recommended)
  python scripts/production_classify.py --city Brockton   # single city
  python scripts/production_classify.py --resume          # skip completed meetings
  python scripts/production_classify.py --dry-run         # no API calls
  python scripts/production_classify.py --limit 5         # first 5 meetings (testing)
"""

import argparse
import logging
import os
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
OUTPUT_DIR   = PROJECT_ROOT / "output" / "production_results"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
DEFAULT_MODEL  = "gemini-2.5-flash"
K_EXEMPLARS    = 4     # temporal neighbors (same as exp1 default)
MAX_CLIPS      = 3     # clips sent per speaker call
RETRY_LIMIT    = 3
RETRY_DELAY    = 10    # seconds between retries
API_TIMEOUT    = 90    # seconds — hard timeout per API call (set at HTTP level)

# Rate limiter — enforced globally across all worker threads
# Default: 8 RPM (safely under the free-tier 10 RPM limit).
# Increase with --rpm if you have a paid key (e.g. --rpm 60).
_rate_lock      = threading.Lock()
_call_times: list = []   # timestamps of recent generate_content calls

def _rate_limit(max_rpm: int):
    """Block until we are below max_rpm calls in the last 60 seconds."""
    if max_rpm <= 0:
        return
    window = 60.0
    min_gap = window / max_rpm          # minimum seconds between calls
    with _rate_lock:
        now = time.time()
        # Drop calls older than the window
        while _call_times and now - _call_times[0] > window:
            _call_times.pop(0)
        if len(_call_times) >= max_rpm:
            sleep_for = window - (now - _call_times[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
        # Also enforce a minimum gap between consecutive calls
        if _call_times:
            gap = time.time() - _call_times[-1]
            if gap < min_gap:
                time.sleep(min_gap - gap)
        _call_times.append(time.time())

# ---- EXACT same prompt as exp1_temporal_exemplars.py ----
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
        logging.FileHandler(OUTPUT_DIR / "production_classify.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# =============================================================================
# GEMINI HELPERS  (uses google-genai SDK for proper HTTP-level timeouts)
# =============================================================================

def _make_client():
    """Create a fresh google-genai client with HTTP timeout."""
    from google import genai
    from google.genai import types as gentypes  # noqa: F401
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options={"timeout": API_TIMEOUT * 1000},  # SDK expects milliseconds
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
    """Same parsing logic as exp1_temporal_exemplars.classify_with_exemplars."""
    t = text.strip().lower()
    if "citizen" in t:
        return "citizen"
    if "official" in t:
        return "official"
    return "unknown"


MAX_RPM = 8   # set by --rpm at startup; default safe for free tier

def classify_speaker(query_clips: list,
                     exemplars: list,
                     model_name: str = DEFAULT_MODEL) -> tuple:
    """
    Classify a speaker given their audio clips and optional exemplars.

    Mirrors classify_with_exemplars() and classify_zero_shot() from
    exp1_temporal_exemplars.py — same upload/prompt/parse pattern.

    Uses google-genai SDK (v1.x) for proper HTTP-level timeouts so
    hung connections are interrupted cleanly.

    query_clips : list of absolute path strings (up to MAX_CLIPS)
    exemplars   : list of (audio_path_str, label_str) — empty for zero-shot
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

        # Few-shot exemplars (same structure as classify_with_exemplars)
        for i, (ex_path, ex_label) in enumerate(exemplars):
            content.append(f"Example {i+1} - This speaker is: {ex_label}")
            content.append(_upload(ex_path))

        # Query: one or more clips from the same speaker
        if exemplars:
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
        _rate_limit(MAX_RPM)   # enforce RPM cap before each generate call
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
# TEMPORAL EXEMPLAR SELECTION  (same logic as exp1_temporal_exemplars.py)
# =============================================================================

def select_temporal_exemplars(query_speaker: str,
                               query_time: float,
                               speakers_df: pd.DataFrame,
                               labels: dict,
                               k: int) -> list:
    """
    Same logic as select_temporal_exemplars() in exp1_temporal_exemplars.py.
    Picks k speakers from same meeting, closest in time, that already have labels.
    Returns list of (clip_path, label).
    """
    pool = speakers_df[
        (speakers_df["speaker_id"] != query_speaker)
        & (speakers_df["speaker_id"].isin(labels))
        & (speakers_df["best_clip"] != "")
    ].copy()

    if pool.empty:
        return []

    pool["_time_dist"] = (pool["first_appearance"] - query_time).abs()
    pool = pool.sort_values("_time_dist").head(k)

    result = []
    for _, row in pool.iterrows():
        clip = row["best_clip"]
        if Path(clip).exists():
            result.append((clip, labels[row["speaker_id"]]))
    return result


# =============================================================================
# DATA HELPERS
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
            "speaker_id":      speaker_id,
            "first_appearance": valid["start_time"].min(),
            "total_sec":       grp["duration_seconds"].sum().round(1),
            "n_clips":         n,
            "best_clip":       clips[0],
            "all_clips":       clips,
        })

    return pd.DataFrame(rows).sort_values("first_appearance").reset_index(drop=True)


# =============================================================================
# CLASSIFY ONE MEETING  (all passes)
# =============================================================================

def classify_meeting(city: str, meeting: str,
                     df_meeting: pd.DataFrame,
                     n_passes: int,
                     dry_run: bool,
                     model_name: str,
                     workers: int = 1) -> list:
    """
    Run bootstrapping classification for one meeting.
    Pass 0 = zero-shot. Pass 1..n = temporal exemplars from previous pass.
    Within each pass, speakers are classified in parallel (workers > 1).
    Returns list of result dicts (one per speaker per pass).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    speakers = build_speaker_table(df_meeting)
    if speakers.empty:
        log.warning(f"  [SKIP] no valid clips for: {meeting[:60]}")
        return []

    labels  = {}   # speaker_id -> label from previous pass
    results = []

    for pass_num in range(n_passes + 1):
        # Snapshot: all speakers in this pass use labels from the *previous* pass
        labels_snap = dict(labels)

        def _work(spk, _pn=pass_num, _ls=labels_snap):
            sid   = spk["speaker_id"]
            clips = spk["all_clips"][:MAX_CLIPS]
            t0    = spk["first_appearance"]

            exemplars = (
                select_temporal_exemplars(sid, t0, speakers, _ls, k=K_EXEMPLARS)
                if _pn > 0 and _ls else []
            )

            if dry_run:
                return sid, spk, "official", "DRY_RUN", {}, 0.0, len(exemplars), len(clips)

            label, resp, usage, wt = "error", "not_run", {}, 0.0
            for attempt in range(RETRY_LIMIT):
                label, resp, usage, wt = classify_speaker(clips, exemplars, model_name)
                if label != "error":
                    break
                if attempt < RETRY_LIMIT - 1:
                    log.warning(f"    Retry {attempt+1}/{RETRY_LIMIT} {sid}: {resp[:80]}")
                    time.sleep(RETRY_DELAY)

            return sid, spk, label, resp, usage, wt, len(exemplars), len(clips)

        spk_rows = [row for _, row in speakers.iterrows()]
        pass_labels = {}
        effective_w = min(workers, len(spk_rows)) if workers > 1 else 1

        if effective_w > 1:
            with ThreadPoolExecutor(max_workers=effective_w) as executor:
                future_map = {executor.submit(_work, spk): spk for spk in spk_rows}
                for fut in as_completed(future_map):
                    try:
                        sid, spk, label, resp, usage, wt, n_ex, n_cl = fut.result()
                    except Exception as exc:
                        spk = future_map[fut]
                        sid = spk["speaker_id"]
                        label, resp, usage, wt, n_ex, n_cl = "error", str(exc)[:200], {}, 0.0, 0, 0
                    pass_labels[sid] = label
                    results.append({
                        "city":             city,
                        "meeting":          meeting,
                        "speaker_id":       sid,
                        "pass":             pass_num,
                        "label":            label,
                        "first_appearance": round(spk["first_appearance"], 1),
                        "total_sec":        spk["total_sec"],
                        "n_clips_sent":     n_cl,
                        "n_exemplars":      n_ex,
                        "response_text":    resp[:200],
                        "prompt_tokens":    usage.get("prompt_tokens", 0),
                        "response_tokens":  usage.get("response_tokens", 0),
                        "wall_time_sec":    round(wt, 2),
                    })
        else:
            for spk in spk_rows:
                sid, spk, label, resp, usage, wt, n_ex, n_cl = _work(spk)
                pass_labels[sid] = label
                results.append({
                    "city":             city,
                    "meeting":          meeting,
                    "speaker_id":       sid,
                    "pass":             pass_num,
                    "label":            label,
                    "first_appearance": round(spk["first_appearance"], 1),
                    "total_sec":        spk["total_sec"],
                    "n_clips_sent":     n_cl,
                    "n_exemplars":      n_ex,
                    "response_text":    resp[:200],
                    "prompt_tokens":    usage.get("prompt_tokens", 0),
                    "response_tokens":  usage.get("response_tokens", 0),
                    "wall_time_sec":    round(wt, 2),
                })

        labels = {sid: lbl for sid, lbl in pass_labels.items()
                  if lbl in ("official", "citizen")}

    n_off = sum(1 for l in labels.values() if l == "official")
    n_cit = sum(1 for l in labels.values() if l == "citizen")
    log.info(f"  [OK] {meeting[:58]}  official={n_off}  citizen={n_cit}")
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Production classifier — all 6 cities"
    )
    parser.add_argument("--city",    type=str, default=None,
                        help="Process only this city (default: all).")
    parser.add_argument("--passes",  type=int, default=3,
                        help="Bootstrap passes (0=zero-shot, 3=recommended). Default: 3.")
    parser.add_argument("--model",   type=str, default=DEFAULT_MODEL,
                        help=f"Gemini model. Default: {DEFAULT_MODEL}")
    parser.add_argument("--resume",  action="store_true",
                        help="Skip meetings already present in results file.")
    parser.add_argument("--dry-run", action="store_true",
                        help="No API calls — verify pipeline structure only.")
    parser.add_argument("--limit",   type=int, default=None,
                        help="Process only first N meetings per city (for testing).")
    parser.add_argument("--workers", type=int, default=10,
                        help="Parallel workers per meeting pass (default: 10).")
    parser.add_argument("--rpm",     type=int, default=8,
                        help="Max generate_content calls per minute across all workers (default: 8). "
                             "Free tier: 10 RPM. Paid tier: set higher, e.g. 60.")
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
    log.info("PRODUCTION CLASSIFIER")
    log.info(f"  Model   : {args.model}")
    log.info(f"  Passes  : {args.passes}  (0=zero-shot, 3=full bootstrap)")
    log.info(f"  Resume  : {args.resume}")
    log.info(f"  Dry run : {args.dry_run}")
    log.info(f"  Workers : {args.workers}")
    log.info(f"  RPM cap : {args.rpm}")
    log.info("=" * 60)

    global MAX_RPM
    MAX_RPM = args.rpm

    df = pd.read_csv(MANIFEST)
    df["audio_path"] = df["audio_path"].fillna("")
    df["audio_file"] = df["audio_file"].fillna("")

    cities = sorted(df["city"].unique())
    if args.city:
        if args.city not in cities:
            log.error(f"Unknown city '{args.city}'. Valid: {cities}")
            sys.exit(1)
        cities = [args.city]

    log.info(f"Cities    : {cities}")
    log.info(f"Meetings  : {df[df['city'].isin(cities)]['meeting'].nunique():,}")
    log.info(f"Speakers  : ~{df[df['city'].isin(cities)].groupby(['city','meeting','speaker_id']).ngroups:,}")

    # Warm up connection before main loop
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
        city_df  = df[df["city"] == city]
        meetings = sorted(city_df["meeting"].unique())
        out_path = OUTPUT_DIR / f"{city}_pass{args.passes}_results.csv"

        # Resume: skip meetings that already have pass-N results
        done: set = set()
        city_rows = []
        if args.resume and out_path.exists():
            existing = pd.read_csv(out_path)
            done = set(existing[existing["pass"] == args.passes]["meeting"].unique())
            city_rows = existing.to_dict("records")
            log.info(f"\n{city}: {len(done)} meetings already done, skipping.")

        if args.limit:
            meetings = meetings[: args.limit]

        log.info(f"\n{'='*50}")
        log.info(f"CITY: {city}  ({len(meetings)} meetings)")

        n_ok = n_skip = n_err = 0

        for meeting in tqdm(meetings, desc=city):
            if meeting in done:
                n_skip += 1
                continue

            df_m = city_df[city_df["meeting"] == meeting]
            try:
                rows = classify_meeting(
                    city, meeting, df_m,
                    n_passes=args.passes,
                    dry_run=args.dry_run,
                    model_name=args.model,
                    workers=args.workers,
                )
            except Exception as e:
                log.error(f"  [ERR] {meeting[:60]}: {e}")
                n_err += 1
                continue

            if rows:
                city_rows.extend(rows)
                n_ok += 1
            else:
                n_err += 1

            # Incremental save — safe to interrupt and resume
            pd.DataFrame(city_rows).to_csv(out_path, index=False)

        log.info(f"\n{city}: {n_ok} done, {n_skip} skipped, {n_err} errors")
        grand_total.extend(city_rows)

    # Combined output
    if grand_total:
        combined = pd.DataFrame(grand_total)
        combined_path = OUTPUT_DIR / f"ALL_CITIES_pass{args.passes}_results.csv"
        combined.to_csv(combined_path, index=False)

        final = combined[combined["pass"] == args.passes]
        log.info("\n" + "=" * 60)
        log.info("DONE")
        log.info(f"Total speakers classified : {len(final):,}")
        log.info(f"Label distribution:\n{final['label'].value_counts().to_string()}")
        log.info(f"By city:\n{final.groupby('city')['label'].value_counts().to_string()}")
        log.info(f"\nFinal results: {combined_path}")


if __name__ == "__main__":
    main()

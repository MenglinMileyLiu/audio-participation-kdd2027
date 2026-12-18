#!/usr/bin/env python3
"""
Video-only MLLM baseline -- FEASIBILITY PILOT.

Answers Ge Shi's Table 6 "video-only MLLM" row on a small sample first, so we
learn the go/no-go before downloading all 178 meeting videos. The question:
can a multimodal LLM classify a council speaker as official vs. citizen from
VIDEO FRAMES ALONE (no audio), and -- critically -- is the speaker even on
screen (fixed dais cameras often don't show the person at the podium)?

Everything mirrors the audio pipeline for a like-for-like Table 6 comparison:
same ground-truth speakers, same diarization timestamps, same official/citizen
prompt, same speaker-level result, Gemini 2.5 Flash at temperature 0. The ONLY
change is the input modality: still frames instead of audio.

Stages (each checkpoints to CSV; safe to re-run):
  select    -- pick N GT meetings (balanced by class), resolve YouTube link +
               diarization file, write per-speaker segment timestamps
  frames    -- STREAM frames at each GT speaker's segment midpoints straight from
               YouTube (~15 KB/frame; NO full video download -- ~150 MB for all 178
               meetings vs. ~50 GB if whole videos were downloaded)
  classify  -- Gemini video-only classification + on-screen visibility flag
  report    -- accuracy, visibility rate, accuracy|visible, per-class

Usage:
  export GEMINI_API_KEY=...                      # never hardcode
  python scripts/video_only_pilot.py select
  python scripts/video_only_pilot.py frames
  python scripts/video_only_pilot.py classify --dry-run   # count calls, no API
  python scripts/video_only_pilot.py classify
  python scripts/video_only_pilot.py report
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "video_pilot"
VIDEO_DIR = OUT / "videos"
FRAME_DIR = OUT / "frames"
CATALOG = ROOT / "data" / "rent_control_videos_to_scrape.csv"

GT_ROUNDS = [2, 4, 5, 6, 7, 9, 10, 11]
PROD = ["Asbury_Park", "Brockton", "Inglewood", "Jersey_City", "New_Brunswick"]
CITY_DIR = {"Asbury_Park": "Asbury", "Brockton": "Brockton", "Inglewood": "Inglewood",
            "Jersey_City": "Jersey", "New_Brunswick": "NB"}

MEETINGS_PER_CITY = 4       # top-K balanced meetings per production city
MAX_SPK_PER_MEETING = 25    # cap speakers per meeting
FRAMES_PER_SPEAKER = 3      # first / middle / last speaking segment
MIN_SEG_SEC = 1.0          # ignore sub-second segments when picking frames
MODEL = "gemini-2.5-flash"

PROMPT = """These are still frames captured from a city council meeting video at moments when one particular person is speaking. Judge ONLY from what is visible (setting, seating, position at a dais vs. a podium, attire, camera framing).

Classify the speaker's role:
- "official": an elected council member or government staff (typically seated at the dais/front table facing the audience).
- "citizen": a member of the public (typically standing at a podium/lectern facing the dais, or in the audience).

First say whether a speaker is clearly visible in the frames at all.

Respond in EXACTLY this format, nothing else:
VISIBLE: <yes/no>
LABEL: <official/citizen/unknown>"""


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def slug(meeting, sk):
    return re.sub(r"[^A-Za-z0-9]+", "_", f"{meeting}__{sk}").strip("_")[:120]


# --- select -----------------------------------------------------------------

def features_path(city, meeting):
    d = ROOT / "output" / "diarization" / CITY_DIR[city]
    for f in glob.glob(str(d / "*_pyannote_features.csv")):
        if norm(os.path.basename(f).replace("_pyannote_features.csv", "")) == norm(meeting):
            return f
    return None


def pick_segments(feat_csv, speaker):
    df = pd.read_csv(feat_csv, usecols=["start_time", "end_time", "speaker_id"])
    df = df[(df["speaker_id"] == speaker) & (df["end_time"] - df["start_time"] >= MIN_SEG_SEC)]
    df = df.sort_values("start_time").reset_index(drop=True)
    if df.empty:
        return []
    n = len(df)
    idxs = sorted(set([0, n // 2, n - 1]))[:FRAMES_PER_SPEAKER]
    return [round((df.iloc[i]["start_time"] + df.iloc[i]["end_time"]) / 2, 2) for i in idxs]


def select(_):
    OUT.mkdir(parents=True, exist_ok=True)
    gt = pd.concat([pd.read_csv(ROOT / f"output/ra_annotation/round{r}_results/consensus_ground_truth.csv")
                    for r in GT_ROUNDS], ignore_index=True)
    gt = gt[gt["consensus_label"].isin(["official", "citizen"])]
    gt = gt[gt["city"].isin(PROD)].drop_duplicates(["meeting", "speaker_id"])

    cat = pd.read_csv(CATALOG)
    url_by = {norm(t): (v, u) for t, v, u in zip(cat["vid_title"], cat["vid_id"], cat["youtube_url"])}

    rows, chosen = [], []
    for city in PROD:
        g = gt[gt["city"] == city]
        # rank meetings by class balance (min of #official,#citizen) then size
        cand = []
        for m, mg in g.groupby("meeting"):
            if any(x in m.lower() for x in ("virtual", "zoom")):
                continue  # different visual regime (video tiles, no dais/podium)
            no = (mg["consensus_label"] == "official").sum()
            nc = (mg["consensus_label"] == "citizen").sum()
            if norm(m) in url_by and features_path(city, m):
                cand.append((min(no, nc), no + nc, m))
        if not cand:
            print(f"  [skip] no linkable+diarized meeting for {city}", file=sys.stderr)
            continue
        cand.sort(reverse=True)
        for _, _, meeting in cand[:MEETINGS_PER_CITY]:
            vid_id, url = url_by[norm(meeting)]
            chosen.append({"city": city, "meeting": meeting, "vid_id": vid_id, "youtube_url": url})
            fp = features_path(city, meeting)
            mg = g[g["meeting"] == meeting]
            # keep class balance within the per-meeting cap
            mg = pd.concat([mg[mg.consensus_label == "citizen"].head(MAX_SPK_PER_MEETING // 2),
                            mg[mg.consensus_label == "official"].head(MAX_SPK_PER_MEETING // 2)])
            for _, r in mg.iterrows():
                ts = pick_segments(fp, r["speaker_id"])
                if not ts:
                    continue
                rows.append({"city": city, "meeting": meeting, "vid_id": vid_id,
                             "speaker_id": r["speaker_id"], "true_label": r["consensus_label"],
                             "timestamps": ";".join(str(t) for t in ts),
                             "slug": slug(meeting, r["speaker_id"])})

    pd.DataFrame(rows).to_csv(OUT / "pilot_speakers.csv", index=False)
    pd.DataFrame(chosen).to_csv(OUT / "pilot_videos.csv", index=False)
    print(f"Selected {len(chosen)} meetings, {len(rows)} speakers "
          f"(~{len(rows)*FRAMES_PER_SPEAKER} frames, ~{len(rows)} Gemini calls).")
    print(f"  {OUT/'pilot_videos.csv'}  <- review the meetings")
    print(f"  {OUT/'pilot_speakers.csv'}")


# --- frames (streamed -- no full video download) ----------------------------

def stream_url(youtube_url):
    """Resolve a direct <=480p media URL (expires in a few hours; used at once)."""
    r = subprocess.run(["yt-dlp", "--extractor-args", "youtube:player_client=android",
                        "-f", "best[height<=480]/best", "-g", youtube_url],
                       capture_output=True, text=True)
    return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None


def grab(src, t, out):
    """Grab one frame at time t (sec) from a local file OR a stream URL.
    -ss before -i seeks fast; over HTTP ffmpeg range-requests only nearby bytes."""
    subprocess.run(["ffmpeg", "-y", "-ss", str(t), "-i", src,
                    "-frames:v", "1", "-vf", "scale=640:-1", out],
                   capture_output=True)
    return os.path.exists(out)


def frames(_):
    """Extract frames by STREAMING from YouTube -- downloads only the bytes near
    each timestamp (~15 KB/frame), not whole videos. Falls back to a local mp4 in
    output/video_pilot/videos/ if one exists."""
    FRAME_DIR.mkdir(parents=True, exist_ok=True)
    spk = pd.read_csv(OUT / "pilot_speakers.csv")
    vids = pd.read_csv(OUT / "pilot_videos.csv")
    url_by = dict(zip(vids["vid_id"], vids["youtube_url"]))

    made = 0
    for vid_id, grp in spk.groupby("vid_id"):
        local = VIDEO_DIR / f"{vid_id}.mp4"
        # frames still missing for this meeting?
        need = [(r, str(r["timestamps"]).split(";")) for _, r in grp.iterrows()]
        need = [(r, ts) for r, ts in need
                if not all((FRAME_DIR / r["slug"] / f"f{i}.jpg").exists() for i in range(len(ts)))]
        if not need:
            continue
        if local.exists():
            src = str(local)
        else:
            print(f"  resolving stream for {vid_id} ...", flush=True)
            src = stream_url(url_by.get(vid_id, ""))
            if not src:
                print(f"    [FAIL] no stream URL for {vid_id}", file=sys.stderr)
                continue
        for r, ts in need:
            d = FRAME_DIR / r["slug"]
            d.mkdir(exist_ok=True)
            for i, t in enumerate(ts):
                out = str(d / f"f{i}.jpg")
                if os.path.exists(out):
                    continue
                if grab(src, t, out):
                    made += 1
        print(f"  [{vid_id}] frames done ({made} total so far)")
    print(f"Extracted {made} new frames into {FRAME_DIR}  (no video files downloaded)")


# --- classify ---------------------------------------------------------------

def _parse(text):
    vis = re.search(r"VISIBLE:\s*(yes|no)", text, re.I)
    lab = re.search(r"LABEL:\s*(official|citizen|unknown)", text, re.I)
    return (vis.group(1).lower() if vis else "?",
            lab.group(1).lower() if lab else "unknown")


def classify(args):
    spk = pd.read_csv(OUT / "pilot_speakers.csv")
    out_path = OUT / "pilot_predictions.csv"
    done = {}
    if out_path.exists():
        prev = pd.read_csv(out_path)
        # keep only real results; error rows are retried on re-run
        done = {r["slug"]: r for r in prev.to_dict("records")
                if r.get("pred_label") not in ("error", None)}

    todo = [r for _, r in spk.iterrows()
            if r["slug"] not in done and (FRAME_DIR / r["slug"]).exists()
            and any((FRAME_DIR / r["slug"]).glob("f*.jpg"))]
    print(f"{len(todo)} speakers to classify"
          f"{' (DRY RUN -- no API calls)' if args.dry_run else ''}.")
    if args.dry_run:
        return

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY or GOOGLE_API_KEY.")
    from google import genai
    from google.genai import types as gt
    client = genai.Client(api_key=key)

    min_gap = 60.0 / max(1, args.rpm)   # throttle to stay under the RPM cap
    last = [0.0]
    results = list(done.values())
    for j, r in enumerate(todo, 1):
        wait = min_gap - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        last[0] = time.time()
        imgs = sorted((FRAME_DIR / r["slug"]).glob("f*.jpg"))
        # INLINE images (no files.upload) -> 1 request/speaker instead of 4.
        # Frame read + API call are BOTH inside the retry so a transient disk
        # stall or network blip retries instead of crashing the whole run.
        vis, lab = "error", "error"
        for attempt in range(4):
            try:
                content = ["The following frames are from the same speaker:"]
                for p in imgs:
                    content.append(gt.Part.from_bytes(data=p.read_bytes(), mime_type="image/jpeg"))
                content.append(PROMPT)
                resp = client.models.generate_content(
                    model=MODEL, contents=content,
                    config=gt.GenerateContentConfig(temperature=0.0))
                vis, lab = _parse(resp.text)
                break
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if attempt == 3:
                        print(f"    quota-429 (gave up) {r['slug']}", file=sys.stderr)
                    else:
                        time.sleep(min(30, 5 * 2 ** attempt))   # 5,10,20,30s backoff
                    continue
                if attempt < 3:                 # transient read/network error: retry
                    time.sleep(3)
                    continue
                print(f"    err {r['slug']}: {msg[:80]}", file=sys.stderr)
                break
        results.append({"slug": r["slug"], "city": r["city"], "meeting": r["meeting"],
                        "speaker_id": r["speaker_id"], "true_label": r["true_label"],
                        "visible": vis, "pred_label": lab, "n_frames": len(imgs)})
        if j % 10 == 0 or j == len(todo):
            pd.DataFrame(results).to_csv(out_path, index=False)
            print(f"  {j}/{len(todo)}")
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"Wrote {out_path}")


# --- report -----------------------------------------------------------------

def report(_):
    raw = pd.read_csv(OUT / "pilot_predictions.csv")
    n_err = int((raw["pred_label"] == "error").sum())
    df = raw[raw["visible"].isin(["yes", "no"])].copy()   # real responses only
    n = len(df)
    vis = (df["visible"] == "yes").mean() if n else float("nan")
    valid = df[df["pred_label"].isin(["official", "citizen"])].copy()
    acc = (valid["pred_label"] == valid["true_label"]).mean() if len(valid) else float("nan")
    vv = valid[valid["visible"] == "yes"]
    acc_vis = (vv["pred_label"] == vv["true_label"]).mean() if len(vv) else float("nan")
    base = df["true_label"].value_counts(normalize=True).max() if n else float("nan")
    print(f"Total speakers      : {len(raw)}   (errors/quota-failed: {n_err})")
    print(f"Real responses      : {n}")
    print(f"Speaker on-screen   : {vis:.0%}   <-- the feasibility question")
    print(f"Got a label         : {len(valid)}/{n}")
    print(f"Accuracy (labeled)  : {acc:.1%}")
    print(f"Accuracy (visible)  : {acc_vis:.1%}   (n={len(vv)})")
    print(f"Majority baseline   : {base:.1%}")
    if len(valid):
        print("\nBy true class (recall):")
        for c in ["official", "citizen"]:
            s = valid[valid.true_label == c]
            if len(s):
                print(f"  {c:8s}: {(s.pred_label==c).mean():.1%}  (n={len(s)})")
    if n_err:
        print(f"\n{n_err} speakers failed on API quota (429) -- re-run `classify` to finish them.")
    print("\nRead: if 'on-screen' is low, video-only is a weak baseline that justifies "
          "audio; if high, check whether the model is using framing (dais vs podium).")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ["select", "frames", "report"]:
        sub.add_parser(c)
    cl = sub.add_parser("classify")
    cl.add_argument("--dry-run", action="store_true")
    cl.add_argument("--rpm", type=int, default=12,
                    help="max Gemini calls/min (free tier ~10-15; paid: 60+)")
    args = ap.parse_args()
    {"select": select, "frames": frames,
     "classify": classify, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()

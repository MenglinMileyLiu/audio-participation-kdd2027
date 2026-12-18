"""
Audio Scraper for Rent Control Cities (LocalView 2017-2023)
Downloads audio from city council meetings in rent control cities

Usage:
    python scrape_rent_control_audio.py
"""
import os
import pandas as pd
import subprocess
from time import sleep
from pathlib import Path

# === Configuration ===
DROPBOX_LOCAL_PATH = "/Users/menglinliu/Library/CloudStorage/Dropbox/Local_Audio/rent_control_cities"
DATA_PATH = "/Users/menglinliu/Documents/AI4SocSci/audio_participation/rent_control_videos_to_scrape.csv"
LOG_PATH = "/Users/menglinliu/Documents/AI4SocSci/audio_participation/completed_log_rentcontrol.csv"
FAILED_LOG_PATH = "/Users/menglinliu/Documents/AI4SocSci/audio_participation/failed_log_rentcontrol.csv"
COOKIES_FILE = "/Users/menglinliu/Documents/AI4SocSci/audio_participation/cookies.txt"
BATCH_SIZE = 25
WAIT_SECONDS = 180
DOWNLOAD_DELAY = 10

# === Ensure Dropbox folder exists ===
os.makedirs(DROPBOX_LOCAL_PATH, exist_ok=True)

print("=" * 80)
print("RENT CONTROL CITIES AUDIO SCRAPER")
print("=" * 80)

# === Load video metadata ===
print(f"\nLoading data from: {DATA_PATH}")
if not Path(DATA_PATH).exists():
    print(f"ERROR: Data file not found!")
    exit(1)

df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} videos")

# Show coverage
print(f"   {df['state_name'].nunique()} states")
print(f"   {df['place_name'].nunique()} cities")
print(f"\nCities:")
for city in df['place_name'].unique():
    count = len(df[df['place_name'] == city])
    print(f"   - {city}: {count} videos")

# Ensure YouTube URLs are valid
df = df[df["youtube_url"].str.contains("youtube.com", na=False)]
df = df.drop_duplicates(subset="youtube_url")

print(f"\n{len(df):,} unique YouTube videos to download")

# === Load completed downloads ===
if os.path.exists(LOG_PATH):
    completed_df = pd.read_csv(LOG_PATH)
    completed_urls = set(completed_df["youtube_url"].astype(str).str.strip())
    print(f"\nLoaded {len(completed_urls):,} previously completed URLs")
else:
    completed_df = pd.DataFrame(columns=["youtube_url", "filename", "state", "city"])
    completed_urls = set()

# === Load failed downloads ===
if os.path.exists(FAILED_LOG_PATH):
    failed_df = pd.read_csv(FAILED_LOG_PATH)
    failed_urls = set(failed_df["youtube_url"].astype(str).str.strip())
    df = df[~df["youtube_url"].isin(failed_urls)]
    print(f"Skipping {len(failed_urls):,} previously failed URLs")
else:
    failed_df = pd.DataFrame(columns=["youtube_url", "reason", "state", "city"])
    failed_urls = set()

# Filter out already completed
df = df[~df["youtube_url"].isin(completed_urls)]

print(f"\nREMAINING VIDEOS TO DOWNLOAD: {len(df):,}")
print(f"Output directory: {DROPBOX_LOCAL_PATH}")
print()

if len(df) == 0:
    print("All videos already downloaded!")
    exit(0)

# === Download using browser cookies via subprocess ===
def download_audio_with_browser_cookies(youtube_url, city_folder):
    """Download audio from YouTube using yt-dlp with browser cookies"""
    os.makedirs(city_folder, exist_ok=True)
    output_template = f"{city_folder}/%(title)s.%(ext)s"

    command = [
        "yt-dlp",
        "--cookies", COOKIES_FILE,
        "--extract-audio",
        "--audio-format", "mp3",
        "--output", output_template,
        youtube_url
    ]

    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode == 0:
        # Extract actual filename from stdout
        for line in result.stdout.splitlines():
            if "Destination:" in line:
                saved_file = line.split("Destination:")[-1].strip()
                filename = os.path.basename(saved_file)
                return filename
            if "[ExtractAudio]" in line and "Destination:" in line:
                saved_file = line.split("Destination:")[-1].strip()
                filename = os.path.basename(saved_file)
                return filename
        # Check if already downloaded
        for line in result.stdout.splitlines():
            if "has already been downloaded" in line:
                return "already_downloaded"
        return "success_unknown_filename"
    else:
        return None, result.stderr.strip()

# === Batch processing with logging ===
total = len(df)
num_batches = (total // BATCH_SIZE) + 1

for batch_num in range(num_batches):
    start_idx = batch_num * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, total)

    if start_idx >= total:
        break

    print(f"\n{'='*80}")
    print(f"BATCH {batch_num + 1}/{num_batches} (Videos {start_idx + 1}-{end_idx})")
    print(f"{'='*80}")

    batch = df.iloc[start_idx:end_idx]

    for index, row in batch.iterrows():
        url = str(row["youtube_url"]).strip()
        state = str(row.get("state_name", "Unknown"))
        city = str(row.get("place_name", "Unknown"))
        video_title = str(row.get("vid_title", "Unknown"))[:60]

        # Create city-specific folder
        city_folder = os.path.join(DROPBOX_LOCAL_PATH, city.replace(" ", "_"))

        print(f"\nDownloading: {city}, {state}")
        print(f"   Title: {video_title}...")
        print(f"   URL: {url}")

        result = download_audio_with_browser_cookies(url, city_folder)

        if isinstance(result, tuple):  # failed case
            _, error_msg = result
            print(f"   FAILED: {error_msg[:100]}")
            new_row = pd.DataFrame([{"youtube_url": url, "reason": error_msg, "state": state, "city": city}])
            failed_df = pd.concat([failed_df, new_row], ignore_index=True)
            failed_df.to_csv(FAILED_LOG_PATH, index=False)
            failed_urls.add(url)
        elif result is not None:
            print(f"   SUCCESS: {result[:80] if len(result) > 80 else result}")
            new_row = pd.DataFrame([{"youtube_url": url, "filename": result, "state": state, "city": city}])
            completed_df = pd.concat([completed_df, new_row], ignore_index=True)
            completed_df.to_csv(LOG_PATH, index=False)
            completed_urls.add(url)
        else:
            print(f"   WARNING: Could not determine filename")
            new_row = pd.DataFrame([{"youtube_url": url, "reason": "Filename extraction failed", "state": state, "city": city}])
            failed_df = pd.concat([failed_df, new_row], ignore_index=True)
            failed_df.to_csv(FAILED_LOG_PATH, index=False)
            failed_urls.add(url)

        # Rate limiting between downloads
        sleep(DOWNLOAD_DELAY)

    # Progress update
    completed_count = len(completed_urls)
    failed_count = len(failed_urls)
    remaining = total - (start_idx + len(batch))

    print(f"\nPROGRESS:")
    print(f"   Completed: {completed_count:,}")
    print(f"   Failed: {failed_count:,}")
    print(f"   Remaining: {remaining:,}")
    print(f"   Progress: {(completed_count + failed_count)/total*100:.1f}%")

    if batch_num < num_batches - 1 and end_idx < total:
        print(f"\nBatch {batch_num + 1} complete. Waiting {WAIT_SECONDS} seconds before next batch...")
        sleep(WAIT_SECONDS)

print(f"\n{'='*80}")
print("SCRAPING COMPLETE!")
print(f"{'='*80}")
print(f"Total downloaded: {len(completed_urls):,}")
print(f"Total failed: {len(failed_urls):,}")
print(f"Output directory: {DROPBOX_LOCAL_PATH}")
print(f"{'='*80}")

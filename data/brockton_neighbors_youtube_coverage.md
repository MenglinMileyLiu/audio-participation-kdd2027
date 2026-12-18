# Brockton Neighbor Cities: YouTube Government Meeting Coverage

**Date:** March 15, 2026
**Purpose:** Document YouTube channel coverage for Brockton's neighboring cities (non-rent-control) for comparison analysis.

## Source

Neighbors identified via ArcGIS Pro spatial query. YouTube channels found via manual search (not in LocalView dataset). Video metadata scraped via `yt-dlp --flat-playlist`.

## Coverage Summary (2017-2023)

### West Bridgewater
- **Total Videos:** 1,739
- **Govt Meetings:** 1,088
- **Select Board/BOS:** 297
- **2017-2023:** 674
- **Coverage:** 2017-2023 (full)
- **YouTube Channel:** WB-CAM (https://www.youtube.com/channel/UCibNOlggDkioqr0VOvhl5Gg)

### Whitman
- **Total Videos:** 3,755
- **Govt Meetings:** 1,320
- **Select Board/BOS:** 539
- **2017-2023:** 970
- **Coverage:** 2017-2023 (full)
- **YouTube Channel:** WHCA9TV (https://www.youtube.com/user/WHCA9TV)
- **Note:** Channel is shared with Hanson; videos include both towns.

### Easton
- **Total Videos:** 6,744
- **Govt Meetings:** 777
- **Select Board:** 188
- **2017-2023:** 515
- **Coverage:** 2018-2023 (missing 2017)
- **YouTube Channel:** EastonCAT (https://www.youtube.com/@eastoncatTV)

### Abington
- **Total Videos:** 3,481
- **Govt Meetings:** 747
- **Select Board:** 141
- **2017-2023:** 484
- **Coverage:** 2020-2023 (missing 2017-19)
- **YouTube Channel:** AbingtonCAM (https://www.youtube.com/c/AbingtonCAM_02351)

### East Bridgewater
- **Total Videos:** 1,003
- **Govt Meetings:** 506
- **Select Board:** 164
- **2017-2023:** 329
- **Coverage:** 2018-2023 (1 video in 2018)
- **YouTube Channel:** EBCAM (https://www.youtube.com/c/EBCAM)

### Stoughton
- **Total Videos:** 3,221
- **Govt Meetings:** 574
- **Select Board:** 200
- **2017-2023:** 202
- **Coverage:** 2017-2023 (sparse in 2017-18)
- **YouTube Channel:** SMAC (https://www.youtube.com/channel/UCbsqK2Swu_uj9z-ESyZl2gA)

## Not Available on YouTube

- **Avon** — No YouTube channel found. Uses Cablecast VOD only (http://198.0.187.202/CablecastPublicSite/)
- **Holbrook** — No YouTube channel found. Uses Cablecast VOD only (http://reflect-holbrook.cablecast.tv/CablecastPublicSite/)

## Best Matches for Brockton Comparison (2017-2023)

- **West Bridgewater** and **Whitman** have full 2017-2023 coverage with 674 and 970 government meeting videos respectively
- **Easton** and **East Bridgewater** have good coverage from 2019 onward
- **Abington** only starts in 2020
- **Stoughton** has spotty early years (only 6 videos in 2017, 4 in 2018)

## Download CSV

Generated download file: `data/brockton_neighbors_videos_to_scrape.csv`
- **Total:** 3,060 government meeting videos (2017-2023)
- **Format:** Same as `rent_control_videos_to_scrape.csv` (compatible with `src/batch/scrape_audio.py`)

### Year Breakdown (all towns combined)
| Year | Videos |
|------|--------|
| 2017 | 125 |
| 2018 | 167 |
| 2019 | 333 |
| 2020 | 591 |
| 2021 | 625 |
| 2022 | 560 |
| 2023 | 659 |

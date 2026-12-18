# Data

All data here is released under **CC BY 4.0** (see `../LICENSE-DATA`) and is
de-identified. **Raw meeting audio is not included** — it is publicly available
from the cities' official channels. See `../RESPONSIBLE_USE.md` for prohibited
uses (no re-identification, no demographic inference, no audio redistribution).

## `ground_truth/ground_truth_consolidated.csv`
Human-annotated speaker role labels (three independent annotators, majority-vote
resolution) used to validate the classifier.

| column          | description |
|-----------------|-------------|
| `segment_id`    | within-meeting segment index |
| `city`          | city name |
| `meeting`       | meeting title / date |
| `labeling_round`| annotation round (R2, R4–R7, R9–R11) |
| `speaker_id`    | de-identified diarization label (`SPEAKER_NN`) — **not** an identity |
| `final_label`   | consensus role: `official` or `public` (member of the public) |
| `audio_file`    | clip filename (audio itself not distributed) |
| `audio_path`    | original local path, for provenance only |

## Sampling frame (study scope)
`cities.xlsx`, `rent_control_cities_summary.csv`, `*_videos_to_scrape.csv`,
`rent_control_localview_matches.csv`, and the Rent Control Reforms files document
the purposive sampling frame from which the study cities were drawn (municipalities
with rent-control policies). These describe the collection frame; the housing-policy
analysis is not the subject of the paper.

## Derived measures
Aggregate participation measures behind the paper's tables are in `../results/`
(cross-city results, ablations, baseline comparison, floor share by meeting type).

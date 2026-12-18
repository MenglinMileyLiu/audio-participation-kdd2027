# Measuring Public Participation in Local Government with Audio-Based Speaker Classification

Code and released data for the KDD 2027 (AI for Sciences Track) paper:

> Menglin Liu, J. Sophia Wang, and Ge Shi. 2027. *Measuring Public
> Participation in Local Government with Audio-Based Speaker Classification.* In
> Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data
> Mining V.1 (KDD 2027). ACM. https://doi.org/10.1145/3862868.3871673

This repository provides a scientific measurement instrument that classifies each
speaker in a city-council-meeting recording as an **elected official** or a
**member of the public**, directly from the audio signal, and aggregates these
labels into validated measures of participation such as floor-time share. The
pipeline is: **diarize → weighted-sample → classify (multimodal LLM) → aggregate.**

We release the pipeline code, the de-identified human-annotated ground truth, data
partition definitions, and the derived aggregate participation measures. **We do
not redistribute the raw meeting audio**, which remains publicly available from the
cities' official YouTube channels. Please read [`RESPONSIBLE_USE.md`](RESPONSIBLE_USE.md)
before using this code or data.

## Repository structure

```
.
├── src/                    Pipeline (the method in the paper)
│   ├── diarization/        pyannote.audio speaker diarization (who speaks when)
│   ├── sampling/           weighted per-speaker clip sampling
│   ├── classification/     Gemini MLLM audio classification + prosodic baseline
│   ├── labeling/           annotation merge, inter-rater reliability, adjudication
│   ├── batch/              batch processing + audio scraping
│   └── utils/
├── experiments/            MLLM prompt variants, baselines, ablations, held-out tests
│   ├── mllm_5shot_v3.py            production 5-shot classifier
│   ├── exp1_temporal_exemplars.py  temporal exemplar selection + bootstrapping
│   ├── exp2_*.py                   sliding-window + ensemble analysis
│   ├── asr_text_baseline.py        audio-vs-text comparison
│   ├── w4_text_temporal_ensemble.py  text + temporal machinery control
│   ├── heldout_test.py             held-out / temporal test-set evaluation
│   └── exp*_results/               result tables
├── scripts/                production runs, splits, RA-task generation
├── data/                   sampling frame + de-identified ground truth
│   └── ground_truth/ground_truth_consolidated.csv
├── results/                derived aggregate participation measures (paper tables)
├── docs/                   replication guide + classification notes
├── SUPPLEMENT.pdf          online supplement: appendices A–J (algorithms, prompts, proofs, extended tables)
├── requirements.txt
├── .env.example            copy to .env and set GOOGLE_API_KEY
├── LICENSE                 MIT (code)
└── LICENSE-DATA            CC BY 4.0 (data / annotations / derived measures)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env         # then edit .env and set GOOGLE_API_KEY
```

Diarization uses `pyannote.audio` 3.1 (accept the model terms on Hugging Face and
set `HF_TOKEN`). Classification uses Google `gemini-2.5-flash` via the Files API;
set `GOOGLE_API_KEY` in your environment (never hardcode it). All API calls use
`temperature=0` for deterministic, replicable output.

## Reproducing the paper

1. **Diarize** recordings → per-speaker segments: `src/diarization/run_diarization.py`.
2. **Sample** balanced per-speaker clips (≤30 s each): `src/sampling/weighted_sampling.py`.
3. **Classify** with the production methods: `scripts/production_5shot.py`,
   `scripts/production_window2b.py`, `scripts/production_classify.py`;
   the 5-shot + temporal-exemplar + bootstrapping logic is in
   `experiments/mllm_5shot_v3.py` and `experiments/exp1_temporal_exemplars.py`.
4. **Validate** against ground truth and evaluate the held-out/temporal splits:
   `experiments/heldout_test.py`, `scripts/split_kdd.py`.
5. **Baselines / modality comparison**: `src/classification/train_prosodic_classifier.py`,
   `experiments/asr_text_baseline.py`, `experiments/w4_text_temporal_ensemble.py`.

Ground truth, split definitions, and the aggregate measures behind the paper's
tables are in `data/` and `results/` (see [`data/README.md`](data/README.md)).

## Data availability

- **Released here:** pipeline code; de-identified ground-truth annotations
  (speaker role labels keyed by `SPEAKER_NN`, never by identity); data-partition
  definitions; and derived aggregate participation measures.
- **Not released:** raw meeting audio (publicly available from the cities'
  official YouTube channels) and any speaker identities. The instrument classifies
  institutional **role**, not demographic attributes or identity.

## License

Code is released under the **MIT License** ([`LICENSE`](LICENSE)). Data,
annotations, and derived measures are released under **CC BY 4.0**
([`LICENSE-DATA`](LICENSE-DATA)), matching the paper.

## Citation

See [`CITATION.cff`](CITATION.cff). Please cite the KDD 2027 paper if you use this
code or data.

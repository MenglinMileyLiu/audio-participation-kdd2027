#!/usr/bin/env python3
"""Generate tidy, plot-ready descriptive tables from existing pipeline outputs.

Outputs a set of small CSVs under docs/descriptives/ plus a README mapping each
table to a suggested plot. Read-only on all source data.
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "descriptives"
OUT.mkdir(parents=True, exist_ok=True)

# Reuse the paper's loader so floor time = true diarized speaking time and the
# label = majority vote across pass3/5shot/window2b (identical basis to the
# published participation-gap figure). NOTE: `total_sec` in the raw results CSV
# is CAPPED sampling time (~30s/speaker), NOT floor time — do not use it here.
sys.path.insert(0, str(ROOT / "scripts"))
from generate_application_figures import load_merged_data  # noqa: E402


def save(df, name):
    p = OUT / name
    df.to_csv(p, index=False)
    print(f"  -> {name}  ({len(df)} rows)")
    return p


print("[0] loading merged labels + true speaking time (5-city corpus) ...")
merged, _ = load_merged_data()  # city, meeting, speaker_id, label, total_speaking_time_seconds, num_segments
merged["label"] = merged["label"].str.strip().str.lower()
SEC = "total_speaking_time_seconds"

# ---------------------------------------------------------------------------
# 1. Participation gap by city (5-city rent-control corpus)
#    headcount share vs TRUE floor-time share, citizen vs official
# ---------------------------------------------------------------------------
print("[1] participation gap by city (NJ/CA/MA corpus)")
rows = []
for city, g in list(merged.groupby("city")) + [("ALL (pooled)", merged)]:
    n = len(g)
    n_cit = (g["label"] == "citizen").sum()
    sec_tot = g[SEC].sum()
    sec_cit = g.loc[g["label"] == "citizen", SEC].sum()
    rows.append({
        "city": city,
        "n_meetings": g["meeting"].nunique(),
        "n_speakers": n,
        "citizen_headcount_share": round(n_cit / n, 4) if n else None,
        "official_headcount_share": round(1 - n_cit / n, 4) if n else None,
        "citizen_floor_share": round(sec_cit / sec_tot, 4) if sec_tot else None,
        "official_floor_share": round(1 - sec_cit / sec_tot, 4) if sec_tot else None,
        "gap_headcount_minus_floor": round(n_cit / n - sec_cit / sec_tot, 4) if n and sec_tot else None,
    })
save(pd.DataFrame(rows), "desc_participation_gap_by_city.csv")

# Per-meeting citizen floor share (for distributions / box-violin plots)
print("[1b] per-meeting citizen floor share (distribution)")
mrows = []
for (city, mtg), g in merged.groupby(["city", "meeting"]):
    sec_tot = g[SEC].sum()
    if sec_tot <= 0:
        continue
    mrows.append({
        "city": city, "meeting": mtg,
        "n_speakers": len(g),
        "citizen_headcount_share": round((g["label"] == "citizen").mean(), 4),
        "citizen_floor_share": round(g.loc[g["label"] == "citizen", SEC].sum() / sec_tot, 4),
    })
save(pd.DataFrame(mrows), "desc_participation_by_meeting.csv")

# ---------------------------------------------------------------------------
# 2. Citizen participation over time (year), 5-city corpus  (TRUE floor time)
# ---------------------------------------------------------------------------
print("[2] citizen share over time (by year)")
man = pd.read_csv(ROOT / "output/production_clips/ALL_CITIES_MANIFEST.csv",
                  usecols=["city", "meeting", "iso_date"])
mdate = man.dropna(subset=["iso_date"]).groupby(["city", "meeting"], as_index=False)["iso_date"].first()
wt = merged.merge(mdate, on=["city", "meeting"], how="left")
wt["year"] = wt["iso_date"].astype(str).str[:4]
wt = wt[wt["year"].str.match(r"^\d{4}$").fillna(False)]
rows = []
for year, g in wt.groupby("year"):
    sec_tot = g[SEC].sum()
    sec_cit = g.loc[g["label"] == "citizen", SEC].sum()
    rows.append({
        "year": year,
        "n_meetings": g["meeting"].nunique(),
        "n_speakers": len(g),
        "citizen_headcount_share": round((g["label"] == "citizen").mean(), 4),
        "citizen_floor_share": round(sec_cit / sec_tot, 4) if sec_tot else None,
    })
save(pd.DataFrame(rows), "desc_citizen_share_by_year.csv")

# ---------------------------------------------------------------------------
# 3. Georgia data-center study: meeting-level + aggregates
# ---------------------------------------------------------------------------
print("[3] Georgia participation (meeting / jurisdiction / meeting-type)")
ga = pd.read_csv(ROOT / "georgia_datacenter_study/output/classification/all_meeting_participation.csv")
save(ga, "desc_georgia_meeting_participation.csv")

share_cols = ["public_commenter_share", "applicant_share", "official_share"]
time_cols = ["public_commenter_time_s", "applicant_time_s", "official_time_s"]
agg = {c: "mean" for c in share_cols}
agg.update({c: "sum" for c in time_cols})
agg["meeting"] = "count"

by_jur = ga.groupby("jurisdiction").agg(agg).rename(columns={"meeting": "n_meetings"}).reset_index()
save(by_jur.round(4), "desc_georgia_by_jurisdiction.csv")

by_type = ga.groupby("meeting_type").agg(agg).rename(columns={"meeting": "n_meetings"}).reset_index()
save(by_type.round(4), "desc_georgia_by_meeting_type.csv")

# ---------------------------------------------------------------------------
# 4. Gender composition by jurisdiction x role
# ---------------------------------------------------------------------------
print("[4] gender composition by jurisdiction x role")
gfiles = sorted((ROOT / "gender_participation/output").glob("*_speaker_gender.csv"))
gall = []
for f in gfiles:
    d = pd.read_csv(f)
    gall.append(d)
g = pd.concat(gall, ignore_index=True)
g["gender"] = g["gender"].str.strip().str.lower()
g["role"] = g["role"].str.strip().str.lower()
g["sec_used"] = pd.to_numeric(g["sec_used"], errors="coerce").fillna(0)
rows = []
for (jur, role), grp in g.groupby(["jurisdiction", "role"]):
    n = len(grp)
    n_f = (grp["gender"] == "female").sum()
    sec_tot = grp["sec_used"].sum()
    sec_f = grp.loc[grp["gender"] == "female", "sec_used"].sum()
    rows.append({
        "jurisdiction": jur, "role": role, "n_speakers": n,
        "female_headcount_share": round(n_f / n, 4) if n else None,
        "female_floor_share": round(sec_f / sec_tot, 4) if sec_tot else None,
    })
save(pd.DataFrame(rows), "desc_gender_by_jurisdiction_role.csv")

# ---------------------------------------------------------------------------
# 5. Corpus descriptive stats by city (from manifest)
# ---------------------------------------------------------------------------
print("[5] corpus descriptives by city")
rows = []
for city, grp in man.groupby("city"):
    n_mtg = grp["meeting"].nunique()
    rows.append({
        "city": city,
        "n_meetings": n_mtg,
        "n_segments": len(grp),
        "n_speakers": grp.groupby("meeting")["meeting"].count().index.size,  # placeholder
    })
# speaker counts better from classification file
spk = merged.groupby("city")["speaker_id"].size().rename("n_speakers_classified")
corp = pd.DataFrame(rows).drop(columns=["n_speakers"]).merge(spk, on="city", how="left")
corp["avg_segments_per_meeting"] = (corp["n_segments"] / corp["n_meetings"]).round(1)
save(corp, "desc_corpus_by_city.csv")

# ---------------------------------------------------------------------------
# 6. Classifier performance (validation)
# ---------------------------------------------------------------------------
print("[6] classifier performance")
perf = pd.read_csv(ROOT / "experiments/exp2_results/ensemble_analysis_results.csv")
save(perf, "desc_classifier_performance.csv")

print("\nAll descriptive tables written to:", OUT)

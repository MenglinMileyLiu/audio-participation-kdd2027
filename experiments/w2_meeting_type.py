#!/usr/bin/env python3
"""
W2 (reviewer): the aggregate public floor share is driven by corpus composition
(Brockton contributes 499/1,565 meetings at a 0.3% median), but meeting type is never
coded, so the reader cannot tell what share of the corpus is regular council meetings.

This codes each meeting's TYPE from its title (keyword rules) and reports, per city:
  - corpus composition by type (counts + %)
  - public floor share (pooled and meeting-median) by type
so the Brockton figure can be read against the mix of governance bodies that produce it.

Reuses the paper's ensemble label + speaking-time loader (generate_application_figures).
No API. Output: output/asr_text_baseline/../w2_meeting_type/*.csv is written under OUT_DIR.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
from generate_application_figures import load_merged_data, CITY_LABELS  # noqa: E402

OUT_DIR = PROJECT_ROOT / "output" / "w2_meeting_type"


def classify_type(name: str) -> str:
    n = name.lower()
    if re.search(r"\bschool\b|\bbps\b|b\.p\.s", n):
        return "school committee/education"
    if "subcommittee" in n:
        return "subcommittee"
    if re.search(r"\bboard of health\b|\bboard of\b|commission|authority|redevelopment|zoning|planning", n):
        return "board/commission"
    if re.search(r"finance|accounts|license|ordinance|judiciary|personnel|committee", n) and "city council" not in n:
        return "committee"
    if re.search(r"celebration|anniversary|ceremony|vigil|memorial|swearing|inaugurat|proclamation|forum|town hall", n):
        return "ceremonial/special"
    if re.search(r"city council|common council|council meeting|regular meeting|\bcouncil\b", n):
        return "city council (regular)"
    return "other/uncategorized"


def pooled_median_floor(g):
    """g: speakers of one meeting-set. Returns (pooled%, median-across-meetings%)."""
    def frac(mm):
        tot = mm["total_speaking_time_seconds"].sum()
        pub = mm.loc[mm["label"] == "citizen", "total_speaking_time_seconds"].sum()
        return np.nan if tot == 0 else pub / tot
    tot = g["total_speaking_time_seconds"].sum()
    pub = g.loc[g["label"] == "citizen", "total_speaking_time_seconds"].sum()
    pooled = np.nan if tot == 0 else pub / tot
    per_mtg = g.groupby(["city", "meeting"])[["label", "total_speaking_time_seconds"]].apply(frac)
    return pooled * 100, per_mtg.median() * 100


def main():
    print("Loading ensemble labels + speaking time...")
    merged, _ = load_merged_data()
    merged["mtype"] = merged["meeting"].map(classify_type)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # per (city, meeting) type table
    mt = merged.drop_duplicates(["city", "meeting"])[["city", "meeting", "mtype"]]

    print("\n" + "=" * 82)
    print("CORPUS COMPOSITION BY MEETING TYPE (share of each city's meetings)")
    print("=" * 82)
    comp = mt.groupby(["city", "mtype"]).size().unstack(fill_value=0)
    comp_pct = comp.div(comp.sum(axis=1), axis=0) * 100
    for city in comp.index:
        print(f"\n{CITY_LABELS.get(city, city)}  (n={int(comp.loc[city].sum())} meetings)")
        for t in comp.columns:
            c = int(comp.loc[city, t])
            if c:
                print(f"   {t:<28} {c:>4}  ({comp_pct.loc[city, t]:4.1f}%)")

    print("\n" + "=" * 82)
    print("PUBLIC FLOOR SHARE BY MEETING TYPE  (pooled% / meeting-median%; n meetings)")
    print("=" * 82)
    rows = []
    for city in sorted(merged["city"].unique()):
        cdf = merged[merged["city"] == city]
        for t in sorted(cdf["mtype"].unique()):
            g = cdf[cdf["mtype"] == t]
            nm = g["meeting"].nunique()
            if nm == 0:
                continue
            pooled, med = pooled_median_floor(g)
            rows.append(dict(city=city, mtype=t, n_meetings=nm,
                             floor_pooled=round(pooled, 1), floor_median=round(med, 1)))
    rt = pd.DataFrame(rows)
    for city in sorted(rt["city"].unique()):
        print(f"\n{CITY_LABELS.get(city, city)}")
        for r in rt[rt.city == city].itertuples():
            print(f"   {r.mtype:<28} n={r.n_meetings:>4}  pooled={r.floor_pooled:5.1f}%  median={r.floor_median:5.1f}%")

    # Brockton headline: council-regular vs everything else
    print("\n" + "=" * 82)
    print("BROCKTON: regular City Council vs. other bodies")
    print("=" * 82)
    b = merged[merged["city"] == "Brockton"].copy()
    b["is_council"] = b["mtype"] == "city council (regular)"
    for lab, g in [("City Council (regular)", b[b.is_council]), ("All other bodies", b[~b.is_council])]:
        nm = g["meeting"].nunique()
        pooled, med = pooled_median_floor(g)
        print(f"   {lab:<26} meetings={nm:>4}  pooled floor={pooled:5.1f}%  median floor={med:5.1f}%")

    comp.to_csv(OUT_DIR / "composition_counts.csv")
    rt.to_csv(OUT_DIR / "floor_by_type.csv", index=False)
    print(f"\nWrote {OUT_DIR/'composition_counts.csv'} and floor_by_type.csv")


if __name__ == "__main__":
    main()

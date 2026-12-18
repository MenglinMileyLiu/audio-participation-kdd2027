#!/usr/bin/env python3
"""
W1 (reviewer): the headline gap compares two non-comparable statistics.

The abstract/Section 6 pair a POOLED public headcount share (29.9%, a proportion
over all 29,238 speaker clusters) with a MEDIAN-ACROSS-MEETINGS public floor share
(10.0%, per Table 3 note). These differ arbitrarily under skew, and the meeting-level
distribution is heavily skewed. This script recomputes BOTH quantities on BOTH bases
(pooled and meeting-median) so the gap can be read apples-to-apples, and reports the
skew diagnostics that make the choice of estimand consequential.

Reuses the exact ensemble label + speaking-time loader behind Figure 1
(scripts/generate_application_figures.py) so numbers reconcile with the paper.

Usage:
  python3 scripts/w1_headline_recompute.py
"""
import numpy as np
import pandas as pd

from generate_application_figures import load_merged_data, PROD_CITIES, CITY_LABELS

PUBLIC = "citizen"  # dataset label for "member of the public"


def meeting_table(df):
    """Per-meeting public headcount fraction and floor-time fraction."""
    g = df.groupby(["city", "meeting"])[["label", "total_speaking_time_seconds"]]
    head = g.apply(lambda m: (m["label"] == PUBLIC).mean())
    def floor_frac(m):
        tot = m["total_speaking_time_seconds"].sum()
        pub = m.loc[m["label"] == PUBLIC, "total_speaking_time_seconds"].sum()
        return np.nan if tot == 0 else pub / tot
    floor = g.apply(floor_frac)
    return pd.DataFrame({"head_frac": head, "floor_frac": floor}).reset_index()


def shares(df):
    """Return the 2x2: {headcount,floor} x {pooled, meeting-median}, all in %."""
    mt = meeting_table(df)
    tot = df["total_speaking_time_seconds"].sum()
    pub = df.loc[df["label"] == PUBLIC, "total_speaking_time_seconds"].sum()
    return {
        "n_speakers": len(df),
        "n_meetings": df["meeting"].nunique(),
        "head_pooled": (df["label"] == PUBLIC).mean() * 100,
        "head_median": mt["head_frac"].median() * 100,
        "floor_pooled": (pub / tot) * 100,
        "floor_median": mt["floor_frac"].median() * 100,
        # skew diagnostics on the meeting-level floor distribution
        "floor_mean_of_meetings": mt["floor_frac"].mean() * 100,
        "pct_meetings_zero_public": (mt["head_frac"] == 0).mean() * 100,
        "floor_q1": mt["floor_frac"].quantile(0.25) * 100,
        "floor_q3": mt["floor_frac"].quantile(0.75) * 100,
    }


def main():
    print("Loading ensemble labels + speaking time (same loader as Figure 1)...")
    merged, _ = load_merged_data()
    print(f"  {len(merged):,} speakers across {merged['meeting'].nunique()} meetings\n")

    rows = []
    for city in PROD_CITIES:
        c = merged[merged["city"] == city]
        if len(c):
            rows.append((CITY_LABELS.get(city, city), shares(c)))
    rows.append(("All", shares(merged)))

    print("=" * 92)
    print("PUBLIC SHARE — headcount vs floor time, each computed BOTH ways (%)")
    print("=" * 92)
    hdr = f"{'City':<16}{'N sp':>7}{'N mtg':>7} | {'head_pool':>10}{'head_med':>10} | {'floor_pool':>11}{'floor_med':>10}"
    print(hdr)
    print("-" * 92)
    for name, s in rows:
        bold = "**" if name == "All" else "  "
        print(f"{bold}{name:<14}{s['n_speakers']:>7,}{s['n_meetings']:>7} | "
              f"{s['head_pooled']:>9.1f} {s['head_median']:>9.1f} | "
              f"{s['floor_pooled']:>10.1f} {s['floor_median']:>9.1f}")

    print("\n" + "=" * 92)
    print("THE HEADLINE, MADE COMPARABLE (All cities)")
    print("=" * 92)
    a = dict(rows)["All"]
    print(f"  As published (non-comparable):  headcount 29.9% (pooled)  vs  floor 10.0% (meeting-median)")
    print(f"  Both POOLED:                    headcount {a['head_pooled']:.1f}%          vs  floor {a['floor_pooled']:.1f}%")
    print(f"  Both MEETING-MEDIAN:            headcount {a['head_median']:.1f}%          vs  floor {a['floor_median']:.1f}%")

    print("\n" + "=" * 92)
    print("WHY THE BASIS MATTERS — skew of the meeting-level public floor share")
    print("=" * 92)
    print(f"  Meetings with zero public speakers : {a['pct_meetings_zero_public']:.1f}%")
    print(f"  Per-meeting floor share  median    : {a['floor_median']:.1f}%")
    print(f"  Per-meeting floor share  mean      : {a['floor_mean_of_meetings']:.1f}%")
    print(f"  Per-meeting floor share  IQR       : {a['floor_q1']:.1f}% – {a['floor_q3']:.1f}%")
    print(f"  Pooled floor share (time-weighted) : {a['floor_pooled']:.1f}%")


if __name__ == "__main__":
    main()

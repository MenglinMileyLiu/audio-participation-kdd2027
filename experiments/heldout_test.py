#!/usr/bin/env python3
"""
Reviewer PV5u (c): the labeled set is reused for both pipeline selection and final
reporting, so there is no independent test set. This partitions the human GT into a
DEV split (rounds R2, R4-R7 = the N=1,081 subset already used for the supervised
comparison and any operating-point choices) and a held-out TEST split (rounds R9-R11,
which the a-priori operating rules -- T=3 by convergence, majority-vote ensemble --
never touched), and reports each method's accuracy on each split.

No API: reuses production predictions + human GT on disk.

Usage:  python3 experiments/heldout_test.py
"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RES = PROJECT_ROOT / "output" / "production_results"
RES5 = PROJECT_ROOT / "output" / "production_results_5shot"
RESW = PROJECT_ROOT / "output" / "production_results_window2b"
PROD = ["Asbury_Park", "Brockton", "Inglewood", "Jersey_City", "New_Brunswick"]
DEV_ROUNDS = [2, 4, 5, 6, 7]
TEST_ROUNDS = [9, 10, 11]


def load_gt_with_round():
    frames = []
    for r in DEV_ROUNDS + TEST_ROUNDS:
        p = PROJECT_ROOT / "output" / "ra_annotation" / f"round{r}_results" / "consensus_ground_truth.csv"
        if p.exists():
            d = pd.read_csv(p); d["round"] = r; frames.append(d)
    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt.consensus_label.isin(["official", "citizen"])]
    gt = gt[gt.city.isin(PROD)]
    gt = gt.sort_values("round").drop_duplicates(["city", "meeting", "speaker_id"], keep="first")
    gt["split"] = np.where(gt["round"].isin(TEST_ROUNDS), "TEST (R9-11)", "DEV (R2,R4-7)")
    return gt[["city", "meeting", "speaker_id", "consensus_label", "round", "split"]] \
        .rename(columns={"consensus_label": "gold"})


def load(p, c):
    d = pd.read_csv(p)
    if "pass" in d: d = d[d["pass"] == 3]
    d = d[d.label.isin(["official", "citizen"])]
    return d[["city", "meeting", "speaker_id", "label"]].rename(columns={"label": c})


def acc(df, col):
    v = df[df[col].isin(["official", "citizen"])]
    return (v[col] == v["gold"]).mean() * 100, len(v)


def main():
    gt = load_gt_with_round()
    m = gt.merge(load(RES5 / "ALL_CITIES_5shot_results.csv", "p5"), on=["city", "meeting", "speaker_id"], how="left") \
          .merge(load(RES / "ALL_CITIES_pass3_results.csv", "p3"), on=["city", "meeting", "speaker_id"], how="left") \
          .merge(load(RESW / "ALL_CITIES_window2b_results.csv", "pw"), on=["city", "meeting", "speaker_id"], how="left")
    m["maj"] = m.apply(lambda r: (lambda v: Counter(v).most_common(1)[0][0] if v else np.nan)(
        [x for x in (r.p5, r.p3, r.pw) if x in ("official", "citizen")]), axis=1)

    print("Split sizes:")
    for s, g in m.groupby("split"):
        print(f"  {s:<16} N={len(g):>4}  ({(g["gold"]=='official').sum()} off / {(g["gold"]=='citizen').sum()} pub, "
              f"{g['meeting'].nunique()} meetings)")

    print("\n" + "=" * 66)
    print("ACCURACY BY SPLIT  (dev = selection; test = held out)")
    print("=" * 66)
    print(f"  {'Method':<20}{'DEV':>16}{'TEST (held-out)':>20}")
    for name, col in [("5-shot", "p5"), ("Pass 3", "p3"), ("window2b", "pw"), ("Majority ensemble", "maj")]:
        da, dn = acc(m[m.split.str.startswith("DEV")], col)
        ta, tn = acc(m[m.split.str.startswith("TEST")], col)
        print(f"  {name:<20}{da:>6.1f}% (N={dn:>4}){ta:>10.1f}% (N={tn:>4})")
    print("  (R9-11 is harder: more public-comment-heavy rounds; conflates held-out with difficulty.)")

    # --- difficulty-matched random split by MEETING (isolates selection overfitting) ---
    print("\n" + "=" * 66)
    print("DIFFICULTY-MATCHED: random 50/50 split by meeting (seed 42)")
    print("=" * 66)
    rng = np.random.default_rng(42)
    meetings = m["meeting"].unique()
    test_m = set(rng.choice(meetings, size=len(meetings) // 2, replace=False))
    m["rsplit"] = np.where(m["meeting"].isin(test_m), "TEST", "DEV")
    print(f"  {'Method':<20}{'DEV(rand)':>16}{'TEST(rand)':>18}")
    for name, col in [("5-shot", "p5"), ("Pass 3", "p3"), ("window2b", "pw"), ("Majority ensemble", "maj")]:
        da, dn = acc(m[m.rsplit == "DEV"], col)
        ta, tn = acc(m[m.rsplit == "TEST"], col)
        print(f"  {name:<20}{da:>6.1f}% (N={dn:>4}){ta:>10.1f}% (N={tn:>4})")
    print("  (If TEST ~ DEV here, the a-priori operating rules did not overfit the labeled set.)")


if __name__ == "__main__":
    main()

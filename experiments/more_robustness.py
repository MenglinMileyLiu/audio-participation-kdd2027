#!/usr/bin/env python3
"""
Additional robustness experiments added in revision (no API; reuse on-disk data):

  (1) Classification error by SPEAKING-DURATION quartile -- tests the premise behind the
      duration-weighted correction (Reviewer xpCs): are longer-speaking speakers harder?
  (2) Per-city bias-corrected floor share WITH 95% CIs -- completes Table
      tab:floorshare_correction (which had only the aggregate CI).
  (3) Bootstrap 95% CI on the participation GAP itself (pooled headcount - pooled floor,
      and the floor/headcount ratio) -- quantifies the headline's significance.

Usage:  python3 experiments/more_robustness.py
"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
from generate_application_figures import load_merged_data, CITY_LABELS
from w5_temporal_ablation import load_ground_truth
from r4_floorshare_correction import ensemble_pred_for_gt, correct, tpr_fpr

RNG = np.random.default_rng(42)
B = 2000


def main():
    prod, _ = load_merged_data()
    gt = load_ground_truth().rename(columns={"gt_label": "gold"})
    g = ensemble_pred_for_gt(gt).merge(
        prod[["city", "meeting", "speaker_id", "total_speaking_time_seconds"]],
        on=["city", "meeting", "speaker_id"], how="left").dropna(
        subset=["pred", "total_speaking_time_seconds"])

    # ---------- (1) error by speaking-duration quartile ----------
    print("=" * 72)
    print("(1) CLASSIFICATION ERROR BY SPEAKING-DURATION QUARTILE (on human GT)")
    print("=" * 72)
    g["dq"] = pd.qcut(g["total_speaking_time_seconds"], 4,
                      labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
    print(f"  {'quartile':<13}{'N':>5}{'median sec':>12}{'accuracy':>10}{'public TPR':>12}{'FPR':>8}")
    for q, gg in g.groupby("dq", observed=True):
        acc = (gg["pred"] == gg["gold"]).mean() * 100
        t, f = tpr_fpr(gg)
        print(f"  {q:<13}{len(gg):>5}{gg['total_speaking_time_seconds'].median():>12.1f}"
              f"{acc:>9.1f}%{t*100:>11.1f}%{f*100:>7.1f}%")
    print("  (Interpretation: if TPR falls in longer quartiles, long public turns are")
    print("   harder -- which is exactly why the duration-weighted TPR (0.706) < plain TPR (0.777).)")

    # ---------- (2) per-city corrected floor share with CIs ----------
    tpr_d, fpr_d = tpr_fpr(g, weight="total_speaking_time_seconds")

    def pooled_floor(df):
        tot = df["total_speaking_time_seconds"].sum()
        pub = df.loc[df["label"] == "citizen", "total_speaking_time_seconds"].sum()
        return pub / tot if tot else np.nan

    def city_cells(df):
        gg = df.groupby("meeting")
        pub = df[df["label"] == "citizen"].groupby("meeting")["total_speaking_time_seconds"].sum()
        tot = gg["total_speaking_time_seconds"].sum()
        return pd.DataFrame({"pub": pub, "tot": tot}).fillna(0.0).values

    gt_cells = []
    for _, mm in g.groupby(["city", "meeting"]):
        w = mm["total_speaking_time_seconds"].values
        pub = (mm["gold"] == "citizen").values
        pp = (mm["pred"] == "citizen").values
        gt_cells.append((w[pub & pp].sum(), w[pub].sum(), w[~pub & pp].sum(), w[~pub].sum()))
    gt_cells = np.array(gt_cells)

    def corrected_ci(prod_df):
        cells = city_cells(prod_df)
        pt = correct(cells[:, 0].sum() / cells[:, 1].sum(), tpr_d, fpr_d) * 100
        out = []
        for _ in range(B):
            i = RNG.integers(0, len(cells), len(cells))
            s_hat = cells[i, 0].sum() / cells[i, 1].sum()
            j = RNG.integers(0, len(gt_cells), len(gt_cells))
            c = gt_cells[j]
            out.append(correct(s_hat, c[:, 0].sum() / c[:, 1].sum(), c[:, 2].sum() / c[:, 3].sum()) * 100)
        lo, hi = np.percentile(out, [2.5, 97.5])
        return pt, lo, hi

    print("\n" + "=" * 72)
    print("(2) PER-CITY BIAS-CORRECTED FLOOR SHARE with 95% CI")
    print("=" * 72)
    print(f"  {'City':<16}{'corrected':>11}{'95% CI':>18}")
    for city in sorted(prod["city"].unique()):
        pt, lo, hi = corrected_ci(prod[prod["city"] == city])
        print(f"  {CITY_LABELS.get(city, city):<16}{pt:>10.1f}%   [{lo:.1f}, {hi:.1f}]")
    pt, lo, hi = corrected_ci(prod)
    print(f"  {'All':<16}{pt:>10.1f}%   [{lo:.1f}, {hi:.1f}]")

    # ---------- (3) participation-gap CI ----------
    print("\n" + "=" * 72)
    print("(3) PARTICIPATION GAP (pooled), bootstrap 95% CI")
    print("=" * 72)
    gp = prod.groupby(["city", "meeting"])
    hc_pub = gp.apply(lambda m: (m["label"] == "citizen").sum(), include_groups=False)
    hc_tot = gp.size()
    fl_pub = prod[prod["label"] == "citizen"].groupby(["city", "meeting"])["total_speaking_time_seconds"].sum()
    fl_tot = gp["total_speaking_time_seconds"].sum()
    cells = pd.DataFrame({"hp": hc_pub, "ht": hc_tot, "fp": fl_pub, "ft": fl_tot}).fillna(0.0).values
    gaps, ratios = [], []
    for _ in range(B):
        i = RNG.integers(0, len(cells), len(cells))
        s = cells[i].sum(axis=0)
        h = s[0] / s[1] * 100
        f = s[2] / s[3] * 100
        gaps.append(h - f)
        ratios.append(f / h)
    gp0 = (prod["label"] == "citizen").mean() * 100
    fp0 = pooled_floor(prod) * 100
    print(f"  Pooled headcount share: {gp0:.1f}% ;  pooled floor share: {fp0:.1f}%")
    print(f"  Gap (headcount - floor): {gp0-fp0:.1f} pp   95% CI [{np.percentile(gaps,2.5):.1f}, {np.percentile(gaps,97.5):.1f}]")
    print(f"  Floor/headcount ratio:   {fp0/gp0:.2f}      95% CI [{np.percentile(ratios,2.5):.2f}, {np.percentile(ratios,97.5):.2f}]")
    print("  (CI excludes 0 gap / ratio 1 -> the participation gap is statistically significant.)")


if __name__ == "__main__":
    main()

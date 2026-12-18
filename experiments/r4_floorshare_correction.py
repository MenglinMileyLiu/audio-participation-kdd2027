#!/usr/bin/env python3
"""
Reviewer xpCs (W1) + Appendix G Action-4(i,iii,iv): the headline floor-time-share
statistic is an uncorrected plug-in estimate, while only the headcount prevalence is
bias-corrected (App. G). This applies a DURATION-WEIGHTED misclassification correction
to the pooled floor share -- the same DSL inversion s* = (s_hat - FPR)/(TPR - FPR),
but with TPR/FPR estimated on a speaking-time-weighted confusion matrix, so a
misclassified long-speaking official is penalized in proportion to the floor time it
distorts. Also re-estimates (TPR,FPR) by COVID period to TEST the transportability
assumption (Action-4 (i)).

No API. Reuses the ensemble loader + human GT + the diarization manifest (for dates).

Usage:  python3 experiments/r4_floorshare_correction.py
"""
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
from generate_application_figures import load_merged_data, CITY_LABELS  # production ensemble + durations
from w5_temporal_ablation import load_ground_truth                       # human GT (8 rounds)

RES = PROJECT_ROOT / "output" / "production_results"
RES5 = PROJECT_ROOT / "output" / "production_results_5shot"
RESW = PROJECT_ROOT / "output" / "production_results_window2b"
MANIFEST = PROJECT_ROOT / "output" / "production_clips" / "ALL_CITIES_MANIFEST.csv"


def load_pred(path, col):
    d = pd.read_csv(path)
    if "pass" in d:
        d = d[d["pass"] == 3]
    d = d[d.label.isin(["official", "citizen"])]
    return d[["city", "meeting", "speaker_id", "label"]].rename(columns={"label": col})


def ensemble_pred_for_gt(gt):
    m = gt.merge(load_pred(RES5 / "ALL_CITIES_5shot_results.csv", "p5"), on=["city", "meeting", "speaker_id"], how="left") \
          .merge(load_pred(RES / "ALL_CITIES_pass3_results.csv", "p3"), on=["city", "meeting", "speaker_id"], how="left") \
          .merge(load_pred(RESW / "ALL_CITIES_window2b_results.csv", "pw"), on=["city", "meeting", "speaker_id"], how="left")
    m["pred"] = m.apply(lambda r: (lambda v: Counter(v).most_common(1)[0][0] if v else np.nan)(
        [x for x in (r.p5, r.p3, r.pw) if x in ("official", "citizen")]), axis=1)
    return m


def period_of(iso):
    try:
        y = int(str(iso)[:4])
    except Exception:
        return "unknown"
    if y <= 2019:
        return "pre (2017-19)"
    if y <= 2021:
        return "during (2020-21)"
    return "post (2022-23)"


def tpr_fpr(df, weight=None):
    """TPR=P(pred=public|true=public), FPR=P(pred=public|true=official). weight col optional."""
    d = df[df["pred"].isin(["official", "citizen"])].copy()
    w = d[weight] if weight else pd.Series(1.0, index=d.index)
    pub = d["gold"] == "citizen"
    off = d["gold"] == "official"
    pred_pub = d["pred"] == "citizen"
    tpr = (w[pub & pred_pub].sum()) / w[pub].sum()
    fpr = (w[off & pred_pub].sum()) / w[off].sum()
    return tpr, fpr


def correct(s_hat, tpr, fpr):
    return (s_hat - fpr) / (tpr - fpr)


def main():
    print("Loading production ensemble + durations, human GT, and dates...")
    prod, _ = load_merged_data()                      # city, meeting, speaker_id, label, total_speaking_time_seconds
    gt = load_ground_truth().rename(columns={"gt_label": "gold"})
    dates = pd.read_csv(MANIFEST, usecols=["city", "meeting", "iso_date"]).drop_duplicates(["city", "meeting"])
    dates["period"] = dates["iso_date"].map(period_of)

    # GT speakers with true label, ensemble prediction, duration, period
    g = ensemble_pred_for_gt(gt)
    g = g.merge(prod[["city", "meeting", "speaker_id", "total_speaking_time_seconds"]],
                on=["city", "meeting", "speaker_id"], how="left")
    g = g.merge(dates[["city", "meeting", "period"]], on=["city", "meeting"], how="left")
    g = g.dropna(subset=["pred", "total_speaking_time_seconds"])

    # --- validate headcount TPR/FPR vs Appendix G (0.777, 0.059) ---
    tpr_h, fpr_h = tpr_fpr(g)
    print(f"\nHeadcount TPR/FPR (should match App. G 0.777/0.059): TPR={tpr_h:.3f} FPR={fpr_h:.3f}  (N={len(g)})")

    # --- duration-weighted TPR/FPR ---
    tpr_d, fpr_d = tpr_fpr(g, weight="total_speaking_time_seconds")
    print(f"Duration-weighted TPR/FPR:                            TPR={tpr_d:.3f} FPR={fpr_d:.3f}")

    # --- observed vs corrected POOLED floor share (aggregate + per city) ---
    prod = prod.merge(dates[["city", "meeting", "period"]], on=["city", "meeting"], how="left")

    def pooled_floor(df):
        tot = df["total_speaking_time_seconds"].sum()
        pub = df.loc[df["label"] == "citizen", "total_speaking_time_seconds"].sum()
        return pub / tot if tot else np.nan

    print("\n" + "=" * 74)
    print("POOLED PUBLIC FLOOR SHARE: observed (plug-in) vs duration-weighted corrected")
    print("=" * 74)
    print(f"  {'City':<16}{'observed':>10}{'corrected':>12}{'Delta(pp)':>12}")
    for city in sorted(prod["city"].unique()):
        c = prod[prod["city"] == city]
        sh = pooled_floor(c)
        sc = correct(sh, tpr_d, fpr_d)
        print(f"  {CITY_LABELS.get(city, city):<16}{sh*100:>9.1f}%{sc*100:>11.1f}%{(sc-sh)*100:>+11.1f}")
    sh = pooled_floor(prod); sc = correct(sh, tpr_d, fpr_d)
    print(f"  {'ALL':<16}{sh*100:>9.1f}%{sc*100:>11.1f}%{(sc-sh)*100:>+11.1f}")

    # --- transportability: TPR/FPR by period (duration-weighted) + corrected COVID floor shares ---
    print("\n" + "=" * 74)
    print("TRANSPORTABILITY (Action-4 i): duration-weighted TPR/FPR BY PERIOD")
    print("=" * 74)
    print(f"  {'period':<18}{'n_gt':>6}{'TPR_dw':>9}{'FPR_dw':>9} | {'obs floor':>10}{'corr(pooled)':>13}{'corr(period)':>13}")
    for per in ["pre (2017-19)", "during (2020-21)", "post (2022-23)"]:
        gg = g[g["period"] == per]
        if len(gg) < 20:
            print(f"  {per:<18}{len(gg):>6}  (too few GT for a stable stratum estimate)")
            continue
        t, f = tpr_fpr(gg, weight="total_speaking_time_seconds")
        pp = prod[prod["period"] == per]
        sh = pooled_floor(pp)
        print(f"  {per:<18}{len(gg):>6}{t:>9.3f}{f:>9.3f} | {sh*100:>9.1f}%{correct(sh,tpr_d,fpr_d)*100:>12.1f}%{correct(sh,t,f)*100:>12.1f}%")
    print("\n  (If corr(pooled) ~ corr(period), the pooled TPR/FPR transports across periods.)")

    # --- uncertainty bands (Action-4 iv): meeting-clustered bootstrap on corrected floor share ---
    # combines both error sources: resample production meetings (for s_hat) AND GT meetings
    # (for duration-weighted TPR/FPR) independently, recompute s* each draw.
    rng = np.random.default_rng(42)
    B = 2000

    def prod_meeting_cells(df):
        gg = df.groupby(["city", "meeting"])["total_speaking_time_seconds"]
        pub = df[df["label"] == "citizen"].groupby(["city", "meeting"])["total_speaking_time_seconds"].sum()
        tot = gg.sum()
        cells = pd.DataFrame({"pub": pub, "tot": tot}).fillna(0.0)
        return cells["pub"].values, cells["tot"].values

    def gt_meeting_cells(df):
        # per GT meeting: arrays for weighted TPR/FPR numerators/denominators
        rows = []
        for _, mm in df.groupby(["city", "meeting"]):
            w = mm["total_speaking_time_seconds"].values
            pub = (mm["gold"] == "citizen").values
            off = ~pub
            pp = (mm["pred"] == "citizen").values
            rows.append((w[pub & pp].sum(), w[pub].sum(), w[off & pp].sum(), w[off].sum()))
        return np.array(rows)  # cols: tp_w, pubw, fp_w, offw

    def boot_ci(prod_df, gt_df):
        pub, tot = prod_meeting_cells(prod_df)
        cells = gt_meeting_cells(gt_df)
        np_ = len(tot); ng = len(cells)
        pt = correct((pub.sum() / tot.sum()),
                     cells[:, 0].sum() / cells[:, 1].sum(), cells[:, 2].sum() / cells[:, 3].sum())
        out = []
        for _ in range(B):
            i = rng.integers(0, np_, np_)
            s_hat = pub[i].sum() / tot[i].sum()
            j = rng.integers(0, ng, ng)
            c = cells[j]
            tpr = c[:, 0].sum() / c[:, 1].sum()
            fpr = c[:, 2].sum() / c[:, 3].sum()
            out.append(correct(s_hat, tpr, fpr))
        lo, hi = np.percentile(out, [2.5, 97.5])
        return pt * 100, lo * 100, hi * 100

    print("\n" + "=" * 74)
    print("CORRECTED FLOOR SHARE with 95% CI (meeting-clustered, both error sources)")
    print("=" * 74)
    pt, lo, hi = boot_ci(prod, g)
    print(f"  Aggregate (all cities):   {pt:.1f}%   95% CI [{lo:.1f}, {hi:.1f}]")
    print("  --- COVID periods (period-specific TPR/FPR) ---")
    band = {}
    for per in ["pre (2017-19)", "during (2020-21)", "post (2022-23)"]:
        pt, lo, hi = boot_ci(prod[prod["period"] == per], g[g["period"] == per])
        band[per] = (pt, lo, hi)
        print(f"  {per:<18} {pt:5.1f}%   95% CI [{lo:.1f}, {hi:.1f}]")
    dec = band["pre (2017-19)"][0] - band["during (2020-21)"][0]
    print(f"  COVID decline (pre - during), corrected point estimate: {dec:+.1f} pp")


if __name__ == "__main__":
    main()

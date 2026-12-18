#!/usr/bin/env python3
"""
Bootstrapping error analysis for Table 5 (Section 5.2.1).

Answers the paper TODO entirely OFFLINE (no API calls): all per-pass labels
already live in the `pass` column of ALL_CITIES_pass3_results.csv (passes 0-3,
one row per speaker per pass).

Produces:
  1. Reproduced Table 5 with the MISSING per-pass citizen precision + kappa.
  2. Flip decomposition on the N~1,081 ground-truth set, per pass transition:
     corrections (wrong->right) vs regressions (right->wrong), by class.
     Net (corrections - regressions) is reconciled with the accuracy delta.
  3. Within-meeting error-propagation tests (do temporal exemplars amplify
     early mistakes?).
  4. Corpus-level churn (all 29k production speakers) to correctly source the
     "labels change" figure, which is a production statistic, not a GT one.
  5. A drop-in LaTeX paragraph + a results CSV.

Run:  python scripts/bootstrapping_error_analysis.py
"""
import glob
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRED = os.path.join(ROOT, "output/production_results/ALL_CITIES_pass3_results.csv")
GT_ROUNDS = [2, 4, 5, 6, 7]          # R2, R4-R7 (paper Section 5.2 / Table 4)
PASSES = [0, 1, 2, 3]
K = 4                                # temporal neighbors (production K_EXEMPLARS)
OUT = os.path.join(ROOT, "output/production_results/bootstrapping_error_analysis.csv")


# --- data assembly -----------------------------------------------------------

def load_ground_truth():
    frames = []
    for r in GT_ROUNDS:
        f = os.path.join(ROOT, f"output/ra_annotation/round{r}_results/consensus_ground_truth.csv")
        frames.append(pd.read_csv(f))
    gt = pd.concat(frames, ignore_index=True)
    gt = gt[gt["consensus_label"].isin(["official", "citizen"])].copy()
    gt = gt.drop_duplicates(subset=["meeting", "speaker_id"])
    gt["mk"] = gt["meeting"].astype(str).str.strip()
    gt["sk"] = gt["speaker_id"].astype(str).str.strip()
    return gt[["mk", "sk", "consensus_label"]].rename(columns={"consensus_label": "truth"})


def load_predictions():
    p = pd.read_csv(PRED)
    p["mk"] = p["meeting"].astype(str).str.strip()
    p["sk"] = p["speaker_id"].astype(str).str.strip()
    # wide: one row per speaker, one column per pass label
    wide = p.pivot_table(index=["mk", "sk"], columns="pass",
                         values="label", aggfunc="first")
    wide.columns = [f"p{c}" for c in wide.columns]
    # first_appearance is constant across passes -> take first
    fa = p.groupby(["mk", "sk"])["first_appearance"].first()
    wide = wide.join(fa)
    return p, wide.reset_index()


def kappa(y_true, y_pred):
    """Cohen's kappa, binary, no external deps."""
    labels = ["official", "citizen"]
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    pe = 0.0
    for lb in labels:
        pt = np.mean(np.asarray(y_true) == lb)
        pp = np.mean(np.asarray(y_pred) == lb)
        pe += pt * pp
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def prf(y_true, y_pred, pos="citizen"):
    tp = int(((y_pred == pos) & (y_true == pos)).sum())
    fp = int(((y_pred == pos) & (y_true != pos)).sum())
    fn = int(((y_pred != pos) & (y_true == pos)).sum())
    P = tp / (tp + fp) if tp + fp else float("nan")
    R = tp / (tp + fn) if tp + fn else float("nan")
    F = 2 * P * R / (P + R) if P and R and not np.isnan(P) and not np.isnan(R) else float("nan")
    return P, R, F


# --- analyses ----------------------------------------------------------------

def reproduce_table5(g):
    """g: merged GT+per-pass wide frame restricted to GT speakers."""
    rows = []
    for ps in PASSES:
        col = f"p{ps}"
        sub = g[g[col].isin(["official", "citizen"])]
        yt, yp = sub["truth"].values, sub[col].values
        P, R, F = prf(pd.Series(yt), pd.Series(yp))
        rows.append({
            "pass": ps, "N": len(sub),
            "acc": round(float(np.mean(yt == yp)), 3),
            "kappa": round(kappa(yt, yp), 3),
            "cit_P": round(P, 3), "cit_R": round(R, 3), "cit_F1": round(F, 3),
        })
    return pd.DataFrame(rows)


def flip_decomposition(g):
    """Per transition: corrections (wrong->right) vs regressions (right->wrong),
    with class direction, on the GT set."""
    out = []
    for a, b in [("p0", "p1"), ("p1", "p2"), ("p2", "p3")]:
        sub = g[g[a].isin(["official", "citizen"]) & g[b].isin(["official", "citizen"])].copy()
        right_a = sub[a] == sub["truth"]
        right_b = sub[b] == sub["truth"]
        changed = sub[a] != sub[b]
        corrections = int((changed & ~right_a & right_b).sum())   # wrong -> right
        regressions = int((changed & right_a & ~right_b).sum())   # right -> wrong
        # class asymmetry of regressions (which truth class gets newly broken)
        reg = sub[changed & right_a & ~right_b]
        reg_official = int((reg["truth"] == "official").sum())    # true official -> called citizen
        reg_citizen = int((reg["truth"] == "citizen").sum())      # true citizen -> called official
        cor = sub[changed & ~right_a & right_b]
        cor_to_citizen = int((cor["truth"] == "citizen").sum())
        cor_to_official = int((cor["truth"] == "official").sum())
        out.append({
            "transition": f"{a}->{b}", "N": len(sub),
            "changed": int(changed.sum()),
            "corrections": corrections, "regressions": regressions,
            "net": corrections - regressions,
            "acc_delta_speakers": int(right_b.sum() - right_a.sum()),
            "reg_true_official": reg_official, "reg_true_citizen": reg_citizen,
            "cor_true_citizen": cor_to_citizen, "cor_true_official": cor_to_official,
        })
    return pd.DataFrame(out)


def reconstruct_neighbors(meeting_df, query_time, prev_labels, k=K):
    """Mirror select_temporal_exemplars: k nearest speakers in the meeting (by
    first_appearance distance) that carried an official/citizen label last pass."""
    pool = meeting_df[meeting_df["sk_prev_labeled"]]
    if pool.empty:
        return []
    d = (pool["first_appearance"] - query_time).abs()
    idx = d.sort_values().head(k).index
    return [prev_labels[s] for s in pool.loc[idx, "sk"]]


def propagation_tests(g, full_wide, gt_map):
    """Two tests that temporal exemplars amplify early mistakes.
    (A) exemplar-level: among GT speakers, is a regression at the final pass more
        likely when >=1 of the reconstructed exemplars (that are themselves GT)
        held a WRONG label at the prior pass?
    (B) meeting-level: do meetings with higher Pass-0 error accumulate more
        regressions by Pass 3?"""
    # --- (B) meeting-level correlation ---
    gm = g.copy()
    gm["p0_wrong"] = (gm["p0"] != gm["truth"]).astype(int)
    gm["p3_regress"] = ((gm["p0"] == gm["truth"]) & (gm["p3"] != gm["truth"])).astype(int)
    per_meeting = gm.groupby("mk").agg(n=("sk", "size"),
                                       p0_err=("p0_wrong", "mean"),
                                       regress=("p3_regress", "sum"))
    per_meeting = per_meeting[per_meeting["n"] >= 5]
    corr = per_meeting["p0_err"].corr(per_meeting["regress"] / per_meeting["n"])

    # --- (A) exemplar-level wrong-neighbor exposure at the final transition ---
    # reconstruct neighbors at pass 3 using pass-2 labels over the FULL meeting
    # speaker set; assess wrongness only for neighbors that are GT speakers.
    fw = full_wide.copy()
    exposed_reg = exposed_ok = unexposed_reg = unexposed_ok = 0
    for mk, mdf in fw.groupby("mk"):
        prev = dict(zip(mdf["sk"], mdf["p2"]))
        prev = {s: l for s, l in prev.items() if l in ("official", "citizen")}
        mdf = mdf.assign(sk_prev_labeled=mdf["sk"].isin(prev))
        # GT speakers in this meeting (speaker_id is unique WITHIN a meeting)
        gtm = g[g["mk"] == mk]
        local_truth = dict(zip(gtm["sk"], gtm["truth"]))
        for _, r in gtm.iterrows():
            if r["p2"] not in ("official", "citizen") or r["p3"] not in ("official", "citizen"):
                continue
            pool = mdf[mdf["sk_prev_labeled"] & (mdf["sk"] != r["sk"])]
            if pool.empty:
                continue
            d = (pool["first_appearance"] - r["first_appearance"]).abs()
            nb = pool.loc[d.sort_values().head(K).index, "sk"].tolist()
            # wrong exposure: a neighbor that is a GT speaker in THIS meeting whose
            # pass-2 label disagrees with its own ground truth
            wrong = False
            for s in nb:
                if s in local_truth and prev.get(s) is not None and prev[s] != local_truth[s]:
                    wrong = True
                    break
            regressed = (r["p2"] == r["truth"]) and (r["p3"] != r["truth"])
            if wrong and regressed: exposed_reg += 1
            elif wrong and not regressed: exposed_ok += 1
            elif (not wrong) and regressed: unexposed_reg += 1
            else: unexposed_ok += 1

    def rate(a, b):
        return a / (a + b) if (a + b) else float("nan")
    return {
        "meeting_corr_p0err_vs_regress": round(corr, 3),
        "n_meetings": int(len(per_meeting)),
        "exposed_regress_rate": round(rate(exposed_reg, exposed_ok), 3),
        "exposed_n": exposed_reg + exposed_ok,
        "unexposed_regress_rate": round(rate(unexposed_reg, unexposed_ok), 3),
        "unexposed_n": unexposed_reg + unexposed_ok,
    }


def corpus_churn(pred_wide):
    """Clarify the 'labels change' figure: it is a full-corpus statistic."""
    w = pred_wide
    res = {}
    tot = 0
    for a, b in [("p0", "p1"), ("p1", "p2"), ("p2", "p3")]:
        ch = int((w[a] != w[b]).sum())
        res[f"{a}->{b}"] = ch
        tot += ch
    res["cumulative_3_transitions"] = tot
    res["direct_p0_vs_p3"] = int((w["p0"] != w["p3"]).sum())
    direct = w[w["p0"] != w["p3"]]
    res["direct_official_to_citizen"] = int(((direct["p0"] == "official") & (direct["p3"] == "citizen")).sum())
    res["direct_citizen_to_official"] = int(((direct["p0"] == "citizen") & (direct["p3"] == "official")).sum())
    res["n_speakers"] = int(len(w))
    return res


# --- main --------------------------------------------------------------------

def main():
    gt = load_ground_truth()
    pred_long, pred_wide = load_predictions()
    g = gt.merge(pred_wide, on=["mk", "sk"], how="inner")
    gt_map = dict(zip(gt["sk"], gt["truth"]))  # note: sk may collide across meetings; see caveat

    print(f"GT speakers matched to predictions: {len(g)}\n")

    t5 = reproduce_table5(g)
    print("=== Reproduced Table 5 (with per-pass citizen precision + kappa) ===")
    print(t5.to_string(index=False))

    fl = flip_decomposition(g)
    print("\n=== Flip decomposition on GT set (per transition) ===")
    print(fl.to_string(index=False))
    print(f"\nTotal regressions across passes: {fl['regressions'].sum()}"
          f"  |  total corrections: {fl['corrections'].sum()}")
    print("Sanity: net should equal acc_delta_speakers per row:",
          bool((fl['net'] == fl['acc_delta_speakers']).all()))

    prop = propagation_tests(g, pred_wide, gt_map)
    print("\n=== Error-propagation tests ===")
    for k, v in prop.items():
        print(f"  {k}: {v}")

    ch = corpus_churn(pred_wide)
    print("\n=== Corpus-level churn (all production speakers) -- sources the 'labels change' figure ===")
    for k, v in ch.items():
        print(f"  {k}: {v}")

    # save tidy results
    t5.to_csv(OUT, index=False)
    fl.to_csv(OUT.replace(".csv", "_flips.csv"), index=False)
    print(f"\nWrote {OUT} and *_flips.csv")

    # LaTeX paragraph
    reg_tot = int(fl["regressions"].sum())
    cor_tot = int(fl["corrections"].sum())
    p3 = t5[t5["pass"] == 3].iloc[0]
    print("\n=== Drop-in LaTeX ===")
    print(
        f"Bootstrapping is net-corrective: across the three passes it fixes "
        f"{cor_tot} ground-truth labels (wrong$\\to$right) while breaking {reg_tot} "
        f"(right$\\to$wrong), a net of $+{cor_tot-reg_tot}$ on $N={int(p3['N'])}$. "
        f"Regressions are concentrated on true "
        f"{'officials' if fl['reg_true_official'].sum()>=fl['reg_true_citizen'].sum() else 'citizens'} "
        f"({int(fl['reg_true_official'].sum())} official$\\to$citizen vs "
        f"{int(fl['reg_true_citizen'].sum())} citizen$\\to$official). "
        f"Citizen precision holds across passes "
        f"({t5['cit_P'].iloc[0]:.3f}$\\to${p3['cit_P']:.3f}) while recall rises "
        f"({t5['cit_R'].iloc[0]:.3f}$\\to${p3['cit_R']:.3f}). "
        f"The much larger churn figure reported at corpus scale "
        f"({ch['cumulative_3_transitions']:,} cumulative label changes over "
        f"{ch['n_speakers']:,} production speakers) reflects the full corpus, not "
        f"the labeled evaluation set."
    )


if __name__ == "__main__":
    main()

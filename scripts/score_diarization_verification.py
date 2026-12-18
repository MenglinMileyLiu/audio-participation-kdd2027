#!/usr/bin/env python3
"""
Score the multi-round RA diarization verification tasks (speaker-pair verification).

For each round directory it expects:
  - ANSWER_KEY_DO_NOT_DISTRIBUTE.csv  (columns: pair_id, city, meeting, true_answer, ...)
  - one *finished* Excel workbook per RA, with one sheet per city/meeting and a
    'pair_id' + 'judgment' column (judgment in {same, different, unclear}).

Computes, overall and per round / per meeting / by same-vs-different:
  - majority-vote accuracy against the answer key
  - per-RA accuracy
  - pairwise Cohen's kappa (inter-rater reliability)
  - merge-error and split-error rates

Usage:
  python scripts/score_diarization_verification.py \
      --rounds-dir output --round-prefix RA_Diarization_Round --rounds 1 2 3 4
"""
import argparse
import glob
import os
from collections import Counter
from itertools import combinations

import pandas as pd

RA_SURNAMES = {'RA1': 'RA1', 'RA2': 'RA2', 'RA3': 'RA3'}


def read_judgments(path):
    """Read a finished RA workbook -> Series indexed by pair_id of {same,different,unclear}."""
    xl = pd.ExcelFile(path)
    rows = []
    for s in xl.sheet_names:
        if s.lower().startswith('instr'):
            continue
        raw = pd.read_excel(path, sheet_name=s, header=0)
        raw.columns = [str(c) for c in raw.columns]
        if 'pair_id' in raw.columns and 'judgment' in raw.columns:
            rows.append(raw[['pair_id', 'judgment']])
    d = pd.concat(rows, ignore_index=True).dropna(subset=['pair_id'])
    d['judgment'] = d['judgment'].astype(str).str.strip().str.lower()
    d = d[d['pair_id'].astype(str).str.contains('pair')]
    return d.set_index('pair_id')['judgment']


def finished_file(rdir, surname):
    """Pick the workbook for this RA that has the most non-null judgments."""
    best, best_n = None, -1
    for c in glob.glob(rdir + '/*.xlsx'):
        if surname[:4].lower() not in os.path.basename(c).lower():
            continue
        try:
            d = read_judgments(c)
        except Exception:
            continue
        nn = d.isin(['same', 'different', 'unclear']).sum()
        if nn > best_n:
            best_n, best = nn, c
    return best


def cohen(a, b):
    pairs = [(x, y) for x, y in zip(a, b)
             if x in ('same', 'different') and y in ('same', 'different')]
    if not pairs:
        return None, 0
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in set(list(ca) + list(cb)))
    return ((po - pe) / (1 - pe) if pe < 1 else 1.0), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds-dir', default='output')
    ap.add_argument('--round-prefix', default='RA_Diarization_Round')
    ap.add_argument('--rounds', nargs='+', type=int, default=[1, 2, 3, 4])
    args = ap.parse_args()

    rows = []
    for rnd in args.rounds:
        rdir = os.path.join(args.rounds_dir, f'{args.round_prefix}{rnd}')
        ak = pd.read_csv(os.path.join(rdir, 'ANSWER_KEY_DO_NOT_DISTRIBUTE.csv')).set_index('pair_id')
        truth = ak['true_answer'].str.strip().str.lower()
        J = {sur: read_judgments(finished_file(rdir, sur)) for sur in RA_SURNAMES}
        for pid in ak.index:
            r = {'round': rnd, 'pair_id': pid, 'city': ak.loc[pid, 'city'],
                 'meeting': ak.loc[pid, 'meeting'], 'true': truth[pid]}
            votes = []
            for sur, tag in RA_SURNAMES.items():
                j = J[sur].get(pid, None)
                r[tag] = j
                if j in ('same', 'different'):
                    votes.append(j)
            r['majority'] = Counter(votes).most_common(1)[0][0] if votes else None
            rows.append(r)
    df = pd.DataFrame(rows)
    mv = df.dropna(subset=['majority']).copy()
    mv['correct'] = mv['majority'] == mv['true']

    print(f"TOTAL pairs: {len(df)} | per round: {df.groupby('round').size().to_dict()}")
    print(f"\n=== MAJORITY-VOTE ACCURACY (n={len(mv)}) ===")
    print(f"Overall: {mv['correct'].mean()*100:.1f}%")
    for t in ['same', 'different']:
        s = mv[mv['true'] == t]
        print(f"  {t}-speaker: {s['correct'].mean()*100:.1f}%  (n={len(s)})")

    print("\n--- by round ---")
    for rnd, g in mv.groupby('round'):
        sa, di = g[g['true'] == 'same'], g[g['true'] == 'different']
        print(f"  R{rnd}: overall {g['correct'].mean()*100:.1f}%  "
              f"same {sa['correct'].mean()*100:.1f}%  diff {di['correct'].mean()*100:.1f}%  N={len(g)}")

    print("\n--- by meeting ---")
    for (c, m), g in mv.groupby(['city', 'meeting']):
        sa, di = g[g['true'] == 'same'], g[g['true'] == 'different']
        print(f"  {c:13s} {m[:38]:38s} overall {g['correct'].mean()*100:5.1f}%  "
              f"same {sa['correct'].mean()*100:5.1f}%  diff {di['correct'].mean()*100:6.1f}%  N={len(g)}")

    print("\n=== PER-RA ACCURACY (clear answers only) ===")
    for sur, tag in RA_SURNAMES.items():
        g = df[df[tag].isin(['same', 'different'])]
        print(f"  {sur:14s} {(g[tag]==g['true']).mean()*100:.1f}%  (n={len(g)})")

    print("\n=== INTER-RATER RELIABILITY (pairwise Cohen kappa) ===")
    ks = []
    for a, b in combinations(list(RA_SURNAMES.values()), 2):
        k, n = cohen(df[a].tolist(), df[b].tolist())
        ks.append(k)
        print(f"  {a} vs {b}: kappa={k:.3f} (n={n})")
    print(f"  AVERAGE kappa = {sum(ks)/len(ks):.3f}")

    same_n = len(mv[mv['true'] == 'same'])
    diff_n = len(mv[mv['true'] == 'different'])
    merge = len(mv[(mv['true'] == 'same') & (mv['majority'] == 'different')])
    split = len(mv[(mv['true'] == 'different') & (mv['majority'] == 'same')])
    print("\n=== ERROR ANALYSIS (majority vote) ===")
    print(f"  Merge errors (same judged different): {merge}/{same_n} = {merge/same_n*100:.1f}%")
    print(f"  Split errors (different judged same): {split}/{diff_n} = {split/diff_n*100:.1f}%")


if __name__ == '__main__':
    main()

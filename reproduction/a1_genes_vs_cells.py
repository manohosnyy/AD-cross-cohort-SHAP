#!/usr/bin/env python
"""Analysis 1: is the cross-cohort gene model better than the 6-cell-score baseline, per held-out cohort?
Paired comparison on the same held-out samples (results_v2/heldout_scores.npz written by model_recall.py):
  - DeLong test for two correlated AUROCs (DeLong 1988; fast version of Sun & Xu 2014)
  - stratified paired bootstrap 95% CI of AUROC(genes) - AUROC(cells), 5000 resamples
Usage: python -I a1_genes_vs_cells.py <results_v2_dir> <out_csv>"""
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

z = np.load(f"{sys.argv[1]}/heldout_scores.npz")
Y, COH, SG, SC = z["y"], z["cohort"], z["genes"], z["cells"]


def midrank(x):
    return stats.rankdata(x)


def delong(y, a, b):
    """Two-sided DeLong p-value and the two AUROCs for paired scores a, b."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    V10, V01, aucs = [], [], []
    for s in (a, b):
        tx, ty, tz = midrank(s[pos]), midrank(s[neg]), midrank(s)
        auc = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        V10.append((tz[pos] - tx) / n)          # structural components for positives
        V01.append(1 - (tz[neg] - ty) / m)      # ... and for negatives
        aucs.append(auc)
    S = np.cov(np.vstack(V10)) / m + np.cov(np.vstack(V01)) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    zstat = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], 2 * stats.norm.sf(abs(zstat))


def boot_ci(y, a, b, B=5000, seed=0):
    rng = np.random.default_rng(seed)
    ip, ineg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = np.empty(B)
    for i in range(B):
        ix = np.r_[rng.choice(ip, len(ip)), rng.choice(ineg, len(ineg))]
        d[i] = roc_auc_score(y[ix], a[ix]) - roc_auc_score(y[ix], b[ix])
    return np.percentile(d, [2.5, 97.5])


rows = []
groups = [(c, COH == c) for c in dict.fromkeys(COH)] + [("ALL (pooled)", np.ones(len(Y), bool))]
for c, ix in groups:
    y, a, b = Y[ix], SG[ix], SC[ix]
    ag, ac, p = delong(y, a, b)
    lo, hi = boot_ci(y, a, b)
    rows.append(dict(cohort=c, n=int(ix.sum()), n_AD=int(y.sum()), auroc_genes=round(ag, 3), auroc_cells=round(ac, 3),
                     diff=round(ag - ac, 3), ci_low=round(lo, 3), ci_high=round(hi, 3), delong_p=round(p, 4),
                     rho_scores=round(stats.spearmanr(a, b).statistic, 2)))
out = pd.DataFrame(rows)
out.to_csv(sys.argv[2], index=False)
print(out.to_string(index=False))

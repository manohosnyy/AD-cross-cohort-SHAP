#!/usr/bin/env python
"""Per-cohort ridge SHAP ranks (single-cohort analysis, as in most published SHAP studies), using the same
cell-type + age + sex adjusted genes as the cross-cohort analysis. For each cohort: C tuned by 5-fold CV,
model fit on the cohort, SHAP on the same cohort, gene score d = mean SHAP(AD) - mean SHAP(control).
Output: per_cohort_shap_rankpct.csv (genes x cohorts, rank percentile, 0 = top).
Usage: python per_cohort_ranks.py <work_dir> <out_dir>"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
COH = WORK / "cohorts"
COHORTS = ["GSE132903", "GSE109887", "GSE118553", "GSE15222", "GSE48350", "GSE122063", "GSE36980", "GSE29378"]
CELLS = ["Neuron", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC", "Endothelial"]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1]


def zcols(a):
    a = a - a.mean(0)
    sd = a.std(0)
    sd[sd == 0] = 1
    return a / sd


raw, ys, cells, demo = {}, {}, {}, {}
for c in COHORTS:
    gm = pd.read_csv(COH / c / "gene_matrix.csv.gz", index_col=0)
    gm = gm[~gm.index.duplicated()]
    meta = pd.read_csv(COH / c / "metadata.csv", index_col=0)
    meta.index = meta.index.astype(str)
    cs = pd.read_csv(COH / c / "cell_scores.csv", index_col=0)
    cs.index = cs.index.astype(str)
    s = [x for x in gm.columns if x in meta.index and x in cs.index]
    age = pd.to_numeric(meta.loc[s, "Age"], errors="coerce")
    age = age.fillna(age.median())
    demo[c] = np.column_stack([age.values, (meta.loc[s, "Sex"].astype(str).str.upper().str[:1] == "M").astype(float).values])
    raw[c], ys[c], cells[c] = gm[s].T.astype(float), (meta.loc[s, "Group"].values == "AD").astype(int), \
        cs.loc[s, CELLS].astype(float).values
genes = sorted(set.intersection(*[set(X.columns) for X in raw.values()]))
ok = np.ones(len(genes), bool)
for c in COHORTS:
    v = raw[c][genes]
    ok &= (v.notna().all() & (v.std() > 0)).values
genes = [g for g, k in zip(genes, ok) if k]


def weights(y):
    w = np.where(y == 1, 1.0 / y.sum(), 1.0 / (1 - y).sum())
    return w * len(w) / w.sum()


def run(c):
    x = raw[c][genes].values
    D = np.column_stack([np.ones(len(x)), zcols(cells[c]), zcols(demo[c])])
    beta, *_ = np.linalg.lstsq(D, x, rcond=None)
    x = zcols(x - D @ beta)
    y = ys[c]
    cv = StratifiedKFold(min(5, int(min(y.sum(), (1 - y).sum()))), shuffle=True, random_state=0)
    sc = {}
    for C in C_GRID:
        a = []
        for tr, te in cv.split(x, y):
            m = LogisticRegression(C=C, max_iter=3000).fit(x[tr], y[tr], sample_weight=weights(y[tr]))
            a.append(roc_auc_score(y[te], m.decision_function(x[te])))
        sc[C] = np.mean(a)
    C = max(sc, key=sc.get)
    w = weights(y)
    m = LogisticRegression(C=C, max_iter=3000).fit(x, y, sample_weight=w)
    phi = (x - np.average(x, axis=0, weights=w)) * m.coef_[0]
    d = phi[y == 1].mean(0) - phi[y == 0].mean(0)
    return c, pd.Series(d, index=genes).rank(ascending=False, pct=True) * 100


res = dict(Parallel(n_jobs=4)(delayed(run)(c) for c in COHORTS))
pd.DataFrame(res).to_csv(OUT / "per_cohort_shap_rankpct.csv")
print("wrote", OUT / "per_cohort_shap_rankpct.csv", len(genes), "genes")

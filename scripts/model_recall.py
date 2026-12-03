#!/usr/bin/env python
"""Classification recall (sensitivity), specificity and balanced accuracy at the default 0.5 threshold.
(1) final cross-cohort ridge (genes adjusted for cells+age+sex) and cell-scores-only, each cohort held out;
(2) the first single-cohort models (ridge / elastic-net / XGBoost, nested 5-fold CV, unadjusted genes).
Usage: python model_recall.py <work_dir> <results_v2_dir> <out_csv> [--single]
  Held-out scores of (1) are saved to <results_v2_dir>/heldout_scores.npz; (2) runs only with --single."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
warnings.filterwarnings("ignore")
WORK, R2, OUTF = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
COH = WORK / "cohorts"
COHORTS = ["GSE132903", "GSE109887", "GSE118553", "GSE15222", "GSE48350", "GSE122063", "GSE36980", "GSE29378"]
CELLS = ["Neuron", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC", "Endothelial"]
rows = []

def metr(y, pred, score, **kw):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    r = dict(**kw, n=len(y), n_AD=int(y.sum()), recall=tp / (tp + fn), specificity=tn / (tn + fp),
             precision=tp / max(tp + fp, 1), auroc=roc_auc_score(y, score))
    r["balanced_accuracy"] = (r["recall"] + r["specificity"]) / 2
    rows.append(r); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

def zc(a):
    a = a - a.mean(0); sd = a.std(0); sd[sd == 0] = 1; return a / sd

# ---- data (same as shap_meta.py) ----
raw, ys, cells, demo = {}, {}, {}, {}
for c in COHORTS:
    gm = pd.read_csv(COH / c / "gene_matrix.csv.gz", index_col=0); gm = gm[~gm.index.duplicated()]
    meta = pd.read_csv(COH / c / "metadata.csv", index_col=0); meta.index = meta.index.astype(str)
    cs = pd.read_csv(COH / c / "cell_scores.csv", index_col=0); cs.index = cs.index.astype(str)
    s = [x for x in gm.columns if x in meta.index and x in cs.index]
    age = pd.to_numeric(meta.loc[s, "Age"], errors="coerce"); age = age.fillna(age.median())
    demo[c] = np.column_stack([age.values, (meta.loc[s, "Sex"].astype(str).str.upper().str[:1] == "M").astype(float).values])
    raw[c] = gm[s].T.astype(float); ys[c] = (meta.loc[s, "Group"].values == "AD").astype(int)
    cells[c] = cs.loc[s, CELLS].astype(float).values
genes = sorted(set.intersection(*[set(X.columns) for X in raw.values()]))
ok = np.ones(len(genes), bool)
for c in COHORTS:
    v = raw[c][genes]; ok &= (v.notna().all() & (v.std() > 0)).values
genes = [g for g, k in zip(genes, ok) if k]
F = {}
for c in COHORTS:
    x = raw[c][genes].values
    D = np.column_stack([np.ones(len(x)), zc(cells[c]), zc(demo[c])])
    b, *_ = np.linalg.lstsq(D, x, rcond=None); F[c] = zc(x - D @ b)
X = np.vstack([F[c] for c in COHORTS]); Xc = np.vstack([zc(cells[c]) for c in COHORTS])
Y = np.concatenate([ys[c] for c in COHORTS]); CID = np.concatenate([[i] * len(ys[c]) for i, c in enumerate(COHORTS)])

def weights(y, cid):
    w = np.zeros(len(y))
    for c in np.unique(cid):
        for k in (0, 1):
            m = (cid == c) & (y == k)
            if m.any(): w[m] = 1.0 / m.sum()
    return w * len(w) / w.sum()

perf = pd.read_csv(R2 / "loco_performance.csv")
Cs = perf[(perf.model == "Ridge") & (perf.version == "celladj")].set_index("heldout").C
SAVE = {}
for name, XX in [("cross-cohort ridge, genes adjusted", X), ("cross-cohort, 6 cell scores only", Xc)]:
    S, P = np.zeros(len(Y)), np.zeros(len(Y), int)
    for h, c in enumerate(COHORTS):
        tr, te = CID != h, CID == h
        C = float(Cs[c]) if "genes" in name else 1.0
        m = LogisticRegression(C=C, max_iter=3000, tol=1e-4).fit(XX[tr], Y[tr], sample_weight=weights(Y[tr], CID[tr]))
        S[te] = m.decision_function(XX[te]); P[te] = (S[te] > 0).astype(int)
        metr(Y[te], P[te], S[te], analysis=name, cohort=c)
    metr(Y, P, S, analysis=name, cohort="ALL (pooled)")
    SAVE["genes" if "genes" in name else "cells"] = S.copy()
np.savez_compressed(R2 / "heldout_scores.npz", y=Y, cohort=np.array(COHORTS)[CID], **SAVE)
pd.DataFrame(rows).to_csv(OUTF, index=False)
if "--single" not in sys.argv:
    sys.exit(0)

# ---- first single-cohort models ----
SEED = 7
MOD = {"Ridge": (LogisticRegression(penalty="l2", max_iter=3000, random_state=SEED), {"clf__C": [1e-4, 1e-3, 1e-2]}),
       "XGB": (XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3,
                             n_jobs=4, random_state=SEED, verbosity=0), None),
       "EN_sparse": (LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, max_iter=2000, tol=1e-3,
                                        random_state=SEED), {"clf__C": [0.02, 0.1, 0.5]})}
for name, (est, grid) in MOD.items():
    for c in COHORTS:
        gm = pd.read_csv(COH / c / "gene_matrix.csv.gz", index_col=0)
        meta = pd.read_csv(COH / c / "metadata.csv", index_col=0); meta.index = meta.index.astype(str)
        s = [x for x in gm.columns if x in meta.index]
        Xs = gm[s].T.astype(float); Xs = Xs.loc[:, Xs.notna().all() & (Xs.std() > 0)]
        y = (meta.loc[s, "Group"].values == "AD").astype(int)
        S, P = np.zeros(len(y)), np.zeros(len(y), int)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xs, y):
            pipe = Pipeline([("sc", StandardScaler()), ("clf", est)])
            if grid is not None:
                pipe = GridSearchCV(pipe, grid, cv=StratifiedKFold(4, shuffle=True, random_state=SEED),
                                    scoring="roc_auc", n_jobs=-1).fit(Xs.iloc[tr], y[tr]).best_estimator_
            else:
                pipe.fit(Xs.iloc[tr], y[tr])
            pr = pipe.predict_proba(Xs.iloc[te])[:, 1]; S[te] = pr; P[te] = (pr > 0.5).astype(int)
        metr(y, P, S, analysis=f"single-cohort {name} (first analysis, 5-fold CV)", cohort=c)
    pd.DataFrame(rows).to_csv(OUTF, index=False)
pd.DataFrame(rows).to_csv(OUTF, index=False)

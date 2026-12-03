#!/usr/bin/env python
"""Fair stability test: split the 8 cohorts into two disjoint halves (4 vs 4), so no data are shared.
In each half, build a gene SHAP ranking two ways and compare the two halves:
  per-cohort : a ridge model per cohort (C tuned by 5-fold CV inside the cohort), SHAP on that cohort,
               d = mean SHAP(AD) - mean SHAP(control), averaged over the half's 4 cohorts
  cross-cohort: leave-one-cohort-out inside the half (train on 3, C tuned by inner leave-one-cohort-out,
               SHAP on the held-out cohort), d averaged over the half's 4 cohorts
Both use the same cell-type-adjusted, within-cohort z-scored genes (13k shared genes) and the same aggregation.
Outputs: split_half_stability.csv (one row per split x method).
Usage: python split_half_stability.py <work_dir> <out_dir> [n_splits=10]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import sys, itertools, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NSPLIT = int(sys.argv[3]) if len(sys.argv) > 3 else 10
COH = WORK / "cohorts"
COHORTS = ["GSE132903", "GSE109887", "GSE118553", "GSE15222", "GSE48350", "GSE122063", "GSE36980", "GSE29378"]
CELLS = ["Neuron", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC", "Endothelial"]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def zcols(a):
    a = a - a.mean(0)
    sd = a.std(0)
    sd[sd == 0] = 1
    return a / sd


raw, ys, cells, DEMO = {}, {}, {}, {}
for c in COHORTS:
    gm = pd.read_csv(COH / c / "gene_matrix.csv.gz", index_col=0)
    gm = gm[~gm.index.duplicated()]
    meta = pd.read_csv(COH / c / "metadata.csv", index_col=0)
    meta.index = meta.index.astype(str)
    cs = pd.read_csv(COH / c / "cell_scores.csv", index_col=0)
    cs.index = cs.index.astype(str)
    s = [x for x in gm.columns if x in meta.index and x in cs.index]
    _age = pd.to_numeric(meta.loc[s, "Age"], errors="coerce")
    _age = _age.fillna(_age.median())
    DEMO[c] = np.column_stack([_age.values, (meta.loc[s, "Sex"].astype(str).str.upper().str[:1] == "M").astype(float).values])
    raw[c], ys[c], cells[c] = gm[s].T.astype(float), (meta.loc[s, "Group"].values == "AD").astype(int), \
        cs.loc[s, CELLS].astype(float).values
genes = sorted(set.intersection(*[set(X.columns) for X in raw.values()]))
ok = np.ones(len(genes), bool)
for c in COHORTS:
    v = raw[c][genes]
    ok &= (v.notna().all() & (v.std() > 0)).values
genes = [g for g, k in zip(genes, ok) if k]
X = {}
for c in COHORTS:
    x = raw[c][genes].values
    D = np.column_stack([np.ones(len(x)), zcols(cells[c]), zcols(DEMO[c])])  # cells + age + sex
    beta, *_ = np.linalg.lstsq(D, x, rcond=None)
    X[c] = zcols(x - D @ beta)
log(f"genes={len(genes)}")

pub = pd.read_csv(WORK / "published_meta.csv").drop_duplicates("Gene")
PUB141 = set(pub.Gene[pub.Tier.astype(str).isin(["1.0", "2.0"]) & pub.m3_pass.astype(bool)])
is141 = np.array([g in PUB141 for g in genes])
from scipy import sparse
gidx = {g: i for i, g in enumerate(genes)}
sets = {}
for f, lo, hi in [("MSigDB_Hallmark_2020.gmt", 10, 500), ("Reactome_2022.gmt", 15, 200)]:
    for line in open(WORK / "gmt" / f):
        q = line.rstrip("\n").split("\t")
        mem = sorted({gidx[g] for g in q[2:] if g in gidx})
        if lo <= len(mem) <= hi:
            sets[q[0]] = mem
PN = list(sets)
M = sparse.csr_matrix((np.ones(sum(len(v) for v in sets.values())),
                       (np.concatenate([sets[k] for k in PN]), np.concatenate([[j] * len(sets[k]) for j, k in enumerate(PN)]))),
                      shape=(len(genes), len(PN)))
SZ = np.array([len(sets[k]) for k in PN])


def weights(y, cid):
    w = np.zeros(len(y))
    for c in np.unique(cid):
        for k in (0, 1):
            m = (cid == c) & (y == k)
            w[m] = 1.0 / max(m.sum(), 1)
    return w * len(w) / w.sum()


def fit(Xa, y, w, C):
    return LogisticRegression(C=C, max_iter=3000, tol=1e-4).fit(Xa, y, sample_weight=w)


def d_of(m, Xtr, wtr, Xte, yte):
    phi = (Xte - np.average(Xtr, axis=0, weights=wtr)) * m.coef_[0]
    return phi[yte == 1].mean(0) - phi[yte == 0].mean(0)


# ---- per-cohort models (independent of the split: computed once) ----
def per_cohort(c):
    x, y = X[c], ys[c]
    k = min(5, int(min(y.sum(), (1 - y).sum())))
    cv = StratifiedKFold(k, shuffle=True, random_state=0)
    sc = {}
    for C in C_GRID:
        a = []
        for tr, te in cv.split(x, y):
            m = fit(x[tr], y[tr], weights(y[tr], np.zeros(len(tr))), C)
            a.append(roc_auc_score(y[te], m.decision_function(x[te])))
        sc[C] = np.mean(a)
    C = max(sc, key=sc.get)
    w = weights(y, np.zeros(len(y)))
    m = fit(x, y, w, C)
    return c, d_of(m, x, w, x, y), C


PC = {c: d for c, d, C in Parallel(n_jobs=4)(delayed(per_cohort)(c) for c in COHORTS)}
log("per-cohort models done")


# ---- cross-cohort LOCO inside a half (cached by held-out cohort + training cohorts) ----
CACHE = {}


def loco_d(h, train):
    key = (h, tuple(sorted(train)))
    if key in CACHE:
        return CACHE[key]
    Xtr = np.vstack([X[c] for c in train])
    ytr = np.concatenate([ys[c] for c in train])
    cid = np.concatenate([[i] * len(ys[c]) for i, c in enumerate(train)])
    sc = {}
    for C in C_GRID:
        a = []
        for i in range(len(train)):
            tr, te = cid != i, cid == i
            m = fit(Xtr[tr], ytr[tr], weights(ytr[tr], cid[tr]), C)
            a.append(roc_auc_score(ytr[te], m.decision_function(Xtr[te])))
        sc[C] = np.mean(a)
    C = max(sc, key=sc.get)
    w = weights(ytr, cid)
    m = fit(Xtr, ytr, w, C)
    d = d_of(m, Xtr, w, X[h], ys[h])
    CACHE[key] = d
    return d


def half_scores(half):
    pcd = np.mean([PC[c] for c in half], axis=0)
    jobs = [(h, [c for c in half if c != h]) for h in half]
    ds = Parallel(n_jobs=4)(delayed(loco_d)(h, t) for h, t in jobs)
    for (h, t), d in zip(jobs, ds):
        CACHE[(h, tuple(sorted(t)))] = d
    return pcd, np.mean(ds, axis=0)


def compare(a, b, n=100):
    ta, tb = set(np.argsort(-a)[:n]), set(np.argsort(-b)[:n])
    return len(ta & tb), stats.spearmanr(a, b).statistic


def de_auc(s):
    return roc_auc_score(is141, s)


splits = sorted({tuple(sorted(s)) for s in itertools.combinations(COHORTS, 4) if COHORTS[0] in s})  # 35 unique
rng = np.random.default_rng(0)
pick = [splits[i] for i in rng.choice(len(splits), min(NSPLIT, len(splits)), replace=False)]
rows = []
SAVE = {}
for k, A in enumerate(pick):
    Bh = tuple(c for c in COHORTS if c not in A)
    pa, xa = half_scores(A)
    pb, xb = half_scores(Bh)
    SAVE[k] = dict(pa=pa, pb=pb, xa=xa, xb=xb)
    for meth, a, b in [("per-cohort", pa, pb), ("cross-cohort", xa, xb)]:
        ov, rho = compare(a, b)
        rows.append(dict(split=k, half_A="+".join(A), half_B="+".join(Bh), method=meth, top100_overlap=ov,
                         spearman=round(rho, 4), DE141_auroc_A=round(de_auc(a), 4), DE141_auroc_B=round(de_auc(b), 4),
                         **dict(zip(["pw_top50_overlap", "pw_spearman"], compare(np.asarray(a @ M) / np.sqrt(SZ), np.asarray(b @ M) / np.sqrt(SZ), 50))),
                         **dict(zip(["pwmean_top50_overlap", "pwmean_spearman"], compare(np.asarray(a @ M) / SZ, np.asarray(b @ M) / SZ, 50))),
                         size_rho_A=round(stats.spearmanr(np.asarray(a @ M) / np.sqrt(SZ), SZ).statistic, 3),
                         frac_positive_d_A=round(float((a > 0).mean()), 3)))
    log(f"split {k}: per-cohort overlap {rows[-2]['top100_overlap']} rho {rows[-2]['spearman']} | "
        f"cross-cohort overlap {rows[-1]['top100_overlap']} rho {rows[-1]['spearman']}")
    pd.DataFrame(rows).to_csv(OUT / "split_half_stability.csv", index=False)
r = pd.DataFrame(rows)
log("chance top-100 overlap ~", round(100 * 100 / len(genes), 2), "| pathway top-50 chance ~", round(50 * 50 / len(PN), 2))
pd.set_option("display.width", 250)
print(r.groupby("method")[["top100_overlap", "spearman", "pw_top50_overlap", "pw_spearman", "pwmean_top50_overlap", "pwmean_spearman", "size_rho_A", "frac_positive_d_A"]].agg(["median", "min", "max"]).round(3).to_string())

np.savez_compressed(OUT / "split_half_scores.npz", genes=np.array(genes),
                    **{f"{k}_{n}": v for k, d in SAVE.items() for n, v in d.items()})

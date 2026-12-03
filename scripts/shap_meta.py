#!/usr/bin/env python
"""Meta-analysis of SHAP values across 8 Alzheimer cohorts.

Design (one pooled model, validated leave-one-cohort-out):
  * 13k genes shared by all 8 cohorts; every gene z-scored within its cohort (removes platform/batch scale).
  * Two feature versions:
      raw     : genes residualised on age and sex within each cohort (no cell-type adjustment)
      celladj : each gene residualised on the cohort's 6 cell-type scores (Neuron, Astrocyte, Microglia,
                Oligodendrocyte, OPC, Endothelial) plus age and sex, within its cohort, without using AD/Control labels.
  * For each held-out cohort h: train on the other 7 (each cohort x class gets equal total weight),
    Ridge C chosen by inner leave-one-cohort-out CV on the 7 training cohorts; XGB uses fixed settings.
    AUROC on h. SHAP computed on h only (never seen in training).
  * Per gene, per held-out cohort: d = mean SHAP in AD minus mean SHAP in controls (log-odds units),
    signed: d>0 means the model uses the gene to push toward AD in that cohort.
    Pathway (Hallmark + Reactome) SHAP = sum of member-gene SHAP (SHAP is additive), summarised the same way.
    SE of d from bootstrap: resample training samples (within cohort x class) and test samples (within class),
    refit, recompute d.
  * Random-effects meta-analysis across the 8 held-out estimates (DerSimonian-Laird tau^2,
    Hartung-Knapp-Sidik-Jonkman CI with t_{k-1}, never narrower than DL), BH FDR.
    Hit = FDR < 0.05 and same sign in >= 6 of 8 cohorts and sign stable when any one cohort is dropped.
  * Baseline: ridge on the 6 cell scores only (how much is cell composition alone?).
  * Null: labels permuted within each cohort, full Ridge pipeline re-run, number of hits recorded.
Caveat: the 8 estimates come from 8 different but overlapping training sets, so they are not fully
independent; held-out test data are independent.

Usage: python shap_meta.py <work_dir> <out_dir> [B_ridge=50] [B_xgb=20] [n_perm=3] [gene_cap=0 (smoke test)]
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from joblib import Parallel, delayed

WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
B_R = int(sys.argv[3]) if len(sys.argv) > 3 else 50
B_X = int(sys.argv[4]) if len(sys.argv) > 4 else 20
NPERM = int(sys.argv[5]) if len(sys.argv) > 5 else 3
GCAP = int(sys.argv[6]) if len(sys.argv) > 6 else 0
NJOBS = 5
COH = WORK / "cohorts"
COHORTS = ["GSE132903", "GSE109887", "GSE118553", "GSE15222", "GSE48350", "GSE122063", "GSE36980", "GSE29378"]
CELLS = ["Neuron", "Astrocyte", "Microglia", "Oligodendrocyte", "OPC", "Endothelial"]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1] if not GCAP else [1e-3, 1e-2]
XGB_PAR = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3,
               tree_method="hist", n_jobs=10, verbosity=0)
SEED = 42
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ---------------- data ----------------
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
    raw[c] = gm[s].T.astype(float)
    ys[c] = (meta.loc[s, "Group"].values == "AD").astype(int)
    cells[c] = cs.loc[s, CELLS].astype(float).values
genes = sorted(set.intersection(*[set(X.columns) for X in raw.values()]))
ok = np.ones(len(genes), bool)
for c in COHORTS:
    v = raw[c][genes]
    ok &= (v.notna().all() & (v.std() > 0)).values
genes = [g for g, k in zip(genes, ok) if k]
if GCAP:
    genes = list(np.random.default_rng(0).choice(genes, GCAP, replace=False))
G = len(genes)
gidx = {g: i for i, g in enumerate(genes)}
log(f"{len(COHORTS)} cohorts, n={sum(len(y) for y in ys.values())}, shared genes={G}")


def zcols(a):
    a = a - a.mean(0)
    sd = a.std(0)
    sd[sd == 0] = 1
    return a / sd


FEAT = {"raw": {}, "celladj": {}}
for c in COHORTS:
    x = raw[c][genes].values
    D0 = np.column_stack([np.ones(len(x)), zcols(DEMO[c])])        # age + sex only
    b0, *_ = np.linalg.lstsq(D0, x, rcond=None)
    FEAT["raw"][c] = zcols(x - D0 @ b0)
    D = np.column_stack([np.ones(len(x)), zcols(cells[c]), zcols(DEMO[c])])   # 6 cell types + age + sex
    beta, *_ = np.linalg.lstsq(D, x, rcond=None)            # label-free, within cohort
    FEAT["celladj"][c] = zcols(x - D @ beta)
CELLZ = {c: zcols(cells[c]) for c in COHORTS}
Y = np.concatenate([ys[c] for c in COHORTS])
CID = np.concatenate([[i] * len(ys[c]) for i, c in enumerate(COHORTS)])


def stack(version):
    return np.vstack([FEAT[version][c] for c in COHORTS])


# ---------------- gene sets ----------------
sets = {}
for f, lo, hi in [("MSigDB_Hallmark_2020.gmt", 10, 500), ("Reactome_2022.gmt", 15, 200)]:
    tag = "HALLMARK" if "Hallmark" in f else "REACTOME"
    for line in open(WORK / "gmt" / f):
        p = line.rstrip("\n").split("\t")
        mem = sorted({gidx[g] for g in p[2:] if g in gidx})
        if lo <= len(mem) <= hi:
            sets[f"{tag}: {p[0]}"] = mem
PNAMES = list(sets)
rows = np.concatenate([sets[k] for k in PNAMES]) if PNAMES else np.array([], int)
cols = np.concatenate([[j] * len(sets[k]) for j, k in enumerate(PNAMES)]) if PNAMES else np.array([], int)
M = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(G, len(PNAMES)))
log(f"gene sets kept: {len(PNAMES)}")


# ---------------- models ----------------
def weights(y, cid):
    w = np.zeros(len(y))
    for c in np.unique(cid):
        for k in (0, 1):
            m = (cid == c) & (y == k)
            if m.any():
                w[m] = 1.0 / m.sum()
    return w * len(w) / w.sum()


def fit_ridge(X, y, w, C):
    return LogisticRegression(C=C, max_iter=3000, tol=1e-4).fit(X, y, sample_weight=w)


def ridge_shap(m, Xtr, wtr, Xte):
    mu = np.average(Xtr, axis=0, weights=wtr)
    return (Xte - mu) * m.coef_[0], m.decision_function(Xte)


def fit_xgb(X, y, w, seed):
    return xgb.XGBClassifier(**XGB_PAR, random_state=seed).fit(X, y, sample_weight=w)


def xgb_shap(m, Xte):
    phi = m.get_booster().predict(xgb.DMatrix(Xte), pred_contribs=True)
    return phi[:, :-1], phi.sum(1)


def summarise(phi, y):
    # pathway d is exactly the sum of member-gene d (SHAP is additive), so only gene d is kept
    d = phi[y == 1].mean(0) - phi[y == 0].mean(0)
    return d, np.abs(phi).mean(0)


def choose_C(X, y, cid):
    def score(C, h):
        tr, te = cid != h, cid == h
        m = fit_ridge(X[tr], y[tr], weights(y[tr], cid[tr]), C)
        return C, roc_auc_score(y[te], m.decision_function(X[te]))
    res = Parallel(n_jobs=NJOBS)(delayed(score)(C, h) for C in C_GRID for h in np.unique(cid))
    s = pd.DataFrame(res, columns=["C", "auc"]).groupby("C").auc.mean()
    return float(s.idxmax())


def boot_idx(rng, y, cid):
    out = []
    for c in np.unique(cid):
        for k in (0, 1):
            ix = np.where((cid == c) & (y == k))[0]
            if len(ix):
                out.append(rng.choice(ix, len(ix), replace=True))
    return np.concatenate(out)


def one_boot(model, Xtr, ytr, ctr, Xte, yte, C, seed):
    rng = np.random.default_rng(seed)
    i = boot_idx(rng, ytr, ctr)
    j = boot_idx(rng, yte, np.zeros(len(yte), int))
    w = weights(ytr[i], ctr[i])
    if model == "Ridge":
        m = fit_ridge(Xtr[i], ytr[i], w, C)
        phi, _ = ridge_shap(m, Xtr[i], w, Xte[j])
    else:
        m = fit_xgb(Xtr[i], ytr[i], w, seed)
        phi, _ = xgb_shap(m, Xte[j])
    d, _ = summarise(phi, yte[j])
    return d.astype(np.float32)


def loco(model, X, y, B, fixed_C=None, tag=""):
    """Returns per-held-out-cohort gene d, bootstrap SEs, mean|SHAP|, bootstrap d arrays, AUROC."""
    K = len(COHORTS)
    D, SE, A = np.zeros((K, G)), np.zeros((K, G)), np.zeros((K, G))
    BD, DIR = [], np.zeros((K, G))
    perf = []
    for h in range(K):
        tr, te = CID != h, CID == h
        Xtr, ytr, ctr, Xte, yte = X[tr], y[tr], CID[tr], X[te], y[te]
        w = weights(ytr, ctr)
        C = None
        if model == "Ridge":
            C = fixed_C if fixed_C is not None else choose_C(Xtr, ytr, ctr)
            m = fit_ridge(Xtr, ytr, w, C)
            phi, score = ridge_shap(m, Xtr, w, Xte)
        else:
            m = fit_xgb(Xtr, ytr, w, SEED)
            phi, score = xgb_shap(m, Xte)
        D[h], A[h] = summarise(phi, yte)
        # direction: does higher expression push toward AD (+1) or toward control (-1)?
        DIR[h] = np.sign(((Xte - Xte.mean(0)) * (phi - phi.mean(0))).sum(0))
        auc = roc_auc_score(yte, score)
        seeds = [SEED * 1000 + h * 100 + b for b in range(B)]
        if model == "Ridge":
            bs = Parallel(n_jobs=NJOBS)(delayed(one_boot)(model, Xtr, ytr, ctr, Xte, yte, C, s) for s in seeds)
        else:
            bs = [one_boot(model, Xtr, ytr, ctr, Xte, yte, C, s) for s in seeds]
        BD.append(np.vstack(bs))
        SE[h] = BD[h].std(axis=0, ddof=1)
        perf.append(dict(model=model, heldout=COHORTS[h], n=int(te.sum()), auroc=round(auc, 4), C=C))
        log(f"   {tag}{model:5s} held-out {COHORTS[h]:9s} AUROC {auc:.3f}  C={C}")
    return D, SE, A, BD, DIR, perf


# ---------------- meta-analysis ----------------
def floor_se(SE, D):
    S = SE.copy()
    for h in range(S.shape[0]):
        nz = S[h][S[h] > 0]
        fl = np.median(nz) if len(nz) else 1.0
        S[h] = np.maximum(S[h], fl * 1e-3)
        S[h][(SE[h] == 0) & (D[h] == 0)] = fl          # feature never used in that fold: no evidence
    return S


def re_meta(Yk, Sk):
    k = Yk.shape[0]
    v = Sk ** 2
    w = 1 / v
    mf = (w * Yk).sum(0) / w.sum(0)
    Q = (w * (Yk - mf) ** 2).sum(0)
    c = w.sum(0) - (w ** 2).sum(0) / w.sum(0)
    tau2 = np.maximum(0, (Q - (k - 1)) / c)
    ws = 1 / (v + tau2)
    mu = (ws * Yk).sum(0) / ws.sum(0)
    se_dl = np.sqrt(1 / ws.sum(0))
    se_hk = np.sqrt((ws * (Yk - mu) ** 2).sum(0) / ((k - 1) * ws.sum(0)))
    se = np.maximum(se_dl, se_hk)
    p = 2 * stats.t.sf(np.abs(mu / se), k - 1)
    I2 = np.where(Q > 0, np.maximum(0, (Q - (k - 1)) / np.where(Q > 0, Q, 1)), 0)
    return mu, se, p, tau2, I2


def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


def meta_table(D, SE, names, extra=None):
    S = floor_se(SE, D)
    mu, se, p, tau2, I2 = re_meta(D, S)
    fdr = bh(p)
    sgn = np.sign(mu)
    nsame = (np.sign(D) == sgn).sum(0)
    stable = np.ones(len(mu), bool)
    for h in range(D.shape[0]):
        keep = np.arange(D.shape[0]) != h
        m2, *_ = re_meta(D[keep], S[keep])
        stable &= np.sign(m2) == sgn
    t = pd.DataFrame(dict(mu=mu, se=se, p=p, FDR=fdr, tau2=tau2, I2=I2, n_same_sign=nsame,
                          loco_sign_stable=stable), index=names)
    t["hit"] = (t.FDR < 0.05) & (t.n_same_sign >= 6) & t.loco_sign_stable
    for h, c in enumerate(COHORTS):
        t[f"d_{c}"] = D[h]
    if extra is not None:
        t = t.join(extra)
    return t.sort_values("p")


# ---------------- reference: published DE meta ----------------
pub = pd.read_csv(WORK / "published_meta.csv").drop_duplicates("Gene").set_index("Gene")
PUB141 = set(pub.index[pub.Tier.astype(str).isin(["1.0", "2.0"]) & pub.m3_pass.astype(bool)])
PUB51 = set(pub.index[pub.Tier.astype(str) == "1.0"])
DEcols = pub[["mu_dl", "FDR_dl", "mu_M3", "FDR_M3", "Tier"]].rename(
    columns={"mu_dl": "DE_logFC_meta", "FDR_dl": "DE_FDR", "mu_M3": "DE_logFC_neuronadj", "FDR_M3": "DE_FDR_neuronadj",
             "Tier": "DE_Tier"})


def compare(t, label):
    tt = t.copy()
    tt["in_PUB141"] = tt.index.isin(PUB141)
    tt["in_PUB51"] = tt.index.isin(PUB51)
    hits = set(tt.index[tt.hit])
    univ = set(tt.index)
    p141 = PUB141 & univ
    ov = len(hits & p141)
    hp = stats.hypergeom.sf(ov - 1, len(univ), len(p141), len(hits)) if hits else 1.0
    both = tt.dropna(subset=["DE_logFC_meta"])
    rho = stats.spearmanr(both.signed_mu, both.DE_logFC_meta).statistic if len(both) > 10 else np.nan
    hb = both[both.hit]
    dir_agree = float((np.sign(hb.DE_logFC_meta) == hb.direction).mean()) if len(hb) else np.nan
    rk = tt.p.rank(pct=True)
    return tt, dict(analysis=label, n_genes=len(tt), n_hits=len(hits), PUB141_in_universe=len(p141),
                    hits_in_PUB141=ov, overlap_p=hp, PUB51_hits=len(hits & PUB51 & univ),
                    spearman_SHAPmeta_vs_DEmeta=round(float(rho), 3),
                    hits_same_direction_as_DE=round(dir_agree, 3) if dir_agree == dir_agree else np.nan,
                    median_SHAPmeta_p_rankpct_of_PUB141=round(float(rk[tt.in_PUB141].median()), 3) if p141 else np.nan,
                    top_hits=", ".join(list(tt.index[tt.hit])[:25]))


# ---------------- pathways: self-contained meta + competitive test vs size-matched random gene sets ----------------
R_RAND = 1000 if not GCAP else 100
SIZES = np.array([len(sets[k]) for k in PNAMES])
if len(PNAMES):
    BINS = np.unique(np.round(np.geomspace(SIZES.min(), SIZES.max(), 30)).astype(int))
    PBIN = np.abs(SIZES[:, None] - BINS[None, :]).argmin(1)      # each pathway -> nearest size bin
    _rng = np.random.default_rng(7)
    rr, rc = [], []
    for bi, s in enumerate(BINS):
        for r in range(R_RAND):
            rr.append(_rng.choice(G, s, replace=False))
            rc.append(np.full(s, bi * R_RAND + r))
    MR = sparse.csr_matrix((np.ones(sum(len(a) for a in rr)), (np.concatenate(rr), np.concatenate(rc))),
                           shape=(G, len(BINS) * R_RAND))


def path_d(D, BD, Mat):
    DP = np.asarray(D @ Mat)
    SEP = np.vstack([np.asarray(b @ Mat).std(0, ddof=1) for b in BD])
    return DP, SEP


def pathway_table(D, BD):
    DP, SEP = path_d(D, BD, M)
    pt = meta_table(DP, SEP, PNAMES)
    pt["size"] = [len(sets[k]) for k in pt.index]
    DR, SER = path_d(D, BD, MR)
    mr, sr, *_ = re_meta(DR, floor_se(SER, DR))
    zr = (mr / sr).reshape(len(BINS), R_RAND)                  # signed z of size-matched random sets
    b = PBIN[[PNAMES.index(k) for k in pt.index]]
    pt["z"] = pt.mu / pt.se
    z = pt.z.values
    pt["p_competitive_empirical"] = (1 + (np.abs(zr[b]) >= np.abs(z)[:, None]).sum(1)) / (1 + R_RAND)
    # parametric: how far the pathway's z lies from the random-set z distribution of the same size
    # (empirical p is floored at 1/(R+1), which caps what BH FDR can reach with ~1100 pathways)
    zm, zs = zr.mean(1), zr.std(1, ddof=1)
    pt["z_vs_random"] = (z - zm[b]) / zs[b]
    pt["p_competitive"] = 2 * stats.norm.sf(np.abs(pt.z_vs_random))
    pt["FDR_competitive"] = bh(pt.p_competitive.values)
    pt["hit_selfcontained"] = pt.hit
    pt["hit"] = pt.hit & (pt.FDR_competitive < 0.05)
    return pt


def fold_stability(D, label, kind):
    out = []
    for a in range(len(COHORTS)):
        for b in range(a + 1, len(COHORTS)):
            x, y = np.abs(D[a]), np.abs(D[b])
            n = min(100, max(10, len(x) // 20))
            ta, tb = set(np.argsort(-x)[:n]), set(np.argsort(-y)[:n])
            out.append(dict(analysis=label, level=kind, a=COHORTS[a], b=COHORTS[b], topN=n, overlap=len(ta & tb),
                            spearman=round(stats.spearmanr(D[a], D[b]).statistic, 3)))
    return out


# ---------------- run ----------------
perf_all, comp, stab = [], [], []
# resume: keep results of model/version runs already finished in OUT
DONE = {p.stem.replace("arrays_", "") for p in OUT.glob("arrays_*.npz")}
if DONE and (OUT / "loco_performance.csv").exists():
    perf_all = pd.read_csv(OUT / "loco_performance.csv").to_dict("records")
    comp = [r for r in pd.read_csv(OUT / "shap_meta_summary.csv").to_dict("records") if r["analysis"] in DONE]
    stab = [r for r in pd.read_csv(OUT / "fold_stability.csv").to_dict("records") if r["analysis"] in DONE]
    perf_all = [r for r in perf_all if r["model"] == "CellScoresOnly" or f"{r['model']}_{r['version']}" in DONE]
    log("resuming; already done:", sorted(DONE))

# baseline: cell scores only
Xc = np.vstack([CELLZ[c] for c in COHORTS])
for h, c in enumerate(COHORTS if not perf_all else []):
    tr, te = CID != h, CID == h
    m = fit_ridge(Xc[tr], Y[tr], weights(Y[tr], CID[tr]), 1.0)
    perf_all.append(dict(model="CellScoresOnly", version="cells", heldout=c, n=int(te.sum()),
                         auroc=round(roc_auc_score(Y[te], m.decision_function(Xc[te])), 4), C=1.0))
log("cell-scores-only LOCO AUROC:", {r["heldout"]: r["auroc"] for r in perf_all})

chosen_C = {}
for version in ["celladj", "raw"]:
    X = stack(version)
    log(f"== version {version}")
    for model, B in [("Ridge", B_R), ("XGB", B_X)]:
        if f"{model}_{version}" in os.environ.get("SKIP", "").split(","):
            log(f"   {model}_{version} skipped on request")
            continue
        if f"{model}_{version}" in DONE:
            if model == "Ridge":
                chosen_C[version] = float(np.median([r["C"] for r in perf_all
                                                     if r["model"] == "Ridge" and r["version"] == version]))
            log(f"   {model}_{version} already done, skipped")
            continue
        D, SE, A, BD, DIR, perf = loco(model, X, Y, B, tag=f"{version} ")
        for r in perf:
            r["version"] = version
        perf_all += perf
        if model == "Ridge":
            chosen_C[version] = float(np.median([r["C"] for r in perf]))
        label = f"{model}_{version}"
        np.savez_compressed(OUT / f"arrays_{label}.npz", D=D, SE=SE, A=A, DIR=DIR, BD=np.stack(BD),
                            genes=np.array(genes), cohorts=np.array(COHORTS))
        gt = meta_table(D, SE, genes, DEcols)
        gt["mean_abs_shap"] = pd.Series(A.mean(0), index=genes)
        gt["n_cohorts_high_expr_to_AD"] = pd.Series((DIR > 0).sum(0), index=genes)
        gt["n_cohorts_high_expr_to_CTL"] = pd.Series((DIR < 0).sum(0), index=genes)
        gt["direction"] = np.sign(gt.n_cohorts_high_expr_to_AD - gt.n_cohorts_high_expr_to_CTL)
        gt["signed_mu"] = gt.mu * gt.direction          # comparable to DE logFC sign
        gt, cmp = compare(gt, label)
        gt.to_csv(OUT / f"shap_meta_genes_{label}.csv")
        comp.append(cmp)
        if len(PNAMES):
            pt = pathway_table(D, BD)
            pt.to_csv(OUT / f"shap_meta_pathways_{label}.csv")
            cmp["n_pathway_hits_selfcontained"] = int(pt.hit_selfcontained.sum())
            cmp["n_pathway_hits"] = int(pt.hit.sum())
            cmp["top_pathways"] = " | ".join(list(pt.index[pt.hit])[:15])
            stab += fold_stability(np.asarray(D @ M), label, "pathway")
        stab += fold_stability(D, label, "gene")
        log(f"   {label}: gene hits {cmp['n_hits']}, pathway hits {cmp.get('n_pathway_hits')}, "
            f"hits in published 141: {cmp['hits_in_PUB141']}, rho vs DE meta {cmp['spearman_SHAPmeta_vs_DEmeta']}")
        pd.DataFrame(perf_all).to_csv(OUT / "loco_performance.csv", index=False)
        pd.DataFrame(comp).to_csv(OUT / "shap_meta_summary.csv", index=False)
        pd.DataFrame(stab).to_csv(OUT / "fold_stability.csv", index=False)

# permutation null (Ridge, cell-adjusted, C fixed at the median chosen above)
null, NULLP = [], []
X = stack("celladj")
for r in range(NPERM):
    rng = np.random.default_rng(1000 + r)
    yp = Y.copy()
    for h in range(len(COHORTS)):
        ix = np.where(CID == h)[0]
        yp[ix] = rng.permutation(Y[ix])
    NULL_B = int(os.environ.get("NULL_B", min(B_R, 20)))           # bootstraps per null run
    D, SE, A, BD, DIR, perf = loco("Ridge", X, yp, NULL_B, fixed_C=chosen_C["celladj"], tag=f"perm{r} ")
    gt = meta_table(D, SE, genes)
    NULLP.append(gt.p.reindex(genes).values.astype(np.float32))      # per-gene null p-values, gene order = `genes`
    np.savez_compressed(OUT / "permutation_null_pvalues.npz", P=np.vstack(NULLP), genes=np.array(genes))
    PW = len(PNAMES) and not os.environ.get("NULL_NO_PATHWAYS")
    pt = pathway_table(D, BD) if PW else pd.DataFrame(columns=["hit", "hit_selfcontained", "FDR"])
    null.append(dict(perm=r, gene_hits=int(gt.hit.sum()), pathway_hits=int(pt.hit.sum()),
                     pathway_selfcontained_hits=int(pt.hit_selfcontained.sum()) if len(pt) else 0,
                     genes_p_below_0001=int((gt.p < 0.001).sum()), genes_p_below_001=int((gt.p < 0.01).sum()),
                     pathways_FDR_below_005=int((pt.FDR < 0.05).sum()) if len(pt) else 0,
                     mean_auroc=round(np.mean([q["auroc"] for q in perf]), 3)))
    log(f"   null perm {r}: gene hits {null[-1]['gene_hits']}, pathway hits {null[-1]['pathway_hits']}, "
        f"AUROC {null[-1]['mean_auroc']}")
    pd.DataFrame(null).to_csv(OUT / "permutation_null.csv", index=False)

json.dump(dict(genes=G, gene_sets=len(PNAMES), B_ridge=B_R, B_xgb=B_X, n_perm=NPERM, chosen_C=chosen_C,
               n_samples=int(len(Y))), open(OUT / "run_info.json", "w"), indent=1)
log("DONE")

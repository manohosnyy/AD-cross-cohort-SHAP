#!/usr/bin/env python
"""Compare an independent re-run of the pipeline with the published numbers.

Every headline number is recomputed here directly from the raw outputs of run_all.sh and checked against
tables/*.csv and tables/key_numbers.json.

Usage: python -I compare_to_published.py <package_dir> <results_v2_dir> <work_dir>
Writes <results_v2_dir>/../compare_report.csv and prints a summary.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

H, R, W = (Path(a) for a in sys.argv[1:4])
T = H / "tables"
K = json.load(open(T / "key_numbers.json"))
COHORTS = ["GSE132903", "GSE109887", "GSE118553", "GSE15222", "GSE48350", "GSE122063", "GSE36980", "GSE29378"]
rows = []

# Tolerances: the pipeline seeds every RNG, so differences should come only from library versions
# (numpy/scikit-learn/pandas differ from the pinned versions). Rates may move in the 2nd-3rd decimal; counts of
# genes passing a threshold can shift by a few genes near the cutoff.
TOL_RATE = 0.01      # AUROC, recall, specificity, precision, AMP-AD precision
TOL_COUNT = 0.05     # relative tolerance for gene counts (e.g. 116 -> 110..122)


def chk(section, metric, expected, ours, kind="rate"):
    if ours is None:
        ok = False
    elif kind == "exact":
        ok = expected == ours
    elif kind == "rate":
        ok = abs(float(expected) - float(ours)) <= TOL_RATE
    else:  # count
        ok = abs(float(expected) - float(ours)) <= max(1.0, TOL_COUNT * abs(float(expected)))
    rows.append(dict(section=section, metric=metric, published=expected, rerun=ours, match=bool(ok)))


# ---------------- 1. data ----------------
t1 = pd.read_csv(T / "Table1_cohorts.csv").set_index("cohort")
for c in COHORTS:
    m = pd.read_csv(W / "cohorts" / c / "metadata.csv")
    chk("1 data", f"{c} n_AD/n_control", f"{t1.loc[c, 'n_AD']}/{t1.loc[c, 'n_control']}",
        f"{(m.Group == 'AD').sum()}/{(m.Group == 'Control').sum()}", "exact")
info = json.load(open(R / "run_info.json"))
chk("1 data", "shared genes", K["data"]["shared_genes"], info["genes"], "exact")
chk("1 data", "samples", K["data"]["samples"], info["n_samples"], "exact")

# ---------------- 2. held-out performance (Table S1) ----------------
s1 = pd.read_csv(T / "TableS1_heldout_performance.csv").set_index("heldout_cohort")
mr = pd.read_csv(R / "model_recall.csv")
gm = mr[mr.analysis.str.startswith("cross-cohort ridge")].set_index("cohort")
cm = mr[mr.analysis.str.contains("cell scores only")].set_index("cohort")
for c in COHORTS + ["ALL (pooled)"]:
    for col in ["auroc", "recall", "specificity"]:
        chk("2 performance", f"{c} {col}", s1.loc[c, col], round(float(gm.loc[c, col]), 3))
    chk("2 performance", f"{c} auroc cell-scores-only", s1.loc[c, "auroc_cell_scores_only"],
        round(float(cm.loc[c, "auroc"]), 3))

# ---------------- 3. SHAP meta-analysis, gene level (Table S3) ----------------
s3 = pd.read_csv(T / "TableS3_shap_meta_all_genes.csv", index_col=0)
g = pd.read_csv(R / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
U = s3.index.intersection(g.index)
chk("3 SHAP meta", "genes in both tables", len(s3), len(U), "exact")
rho_mu = stats.spearmanr(s3.loc[U, "shap_meta_effect"], g.loc[U, "mu"]).statistic
rho_p = stats.spearmanr(s3.loc[U, "shap_meta_p"], g.loc[U, "p"]).statistic
rows.append(dict(section="3 SHAP meta", metric="Spearman of per-gene effect (want ~1)", published=1.0,
                 rerun=round(float(rho_mu), 4), match=bool(rho_mu > 0.99)))
rows.append(dict(section="3 SHAP meta", metric="Spearman of per-gene p (want ~1)", published=1.0,
                 rerun=round(float(rho_p), 4), match=bool(rho_p > 0.99)))
ntop = int(round(len(U) * 0.05))
top_h = set(s3.loc[U, "shap_meta_effect"].sort_values(ascending=False).index[:ntop])
top_o = set(g.loc[U, "mu"].sort_values(ascending=False).index[:ntop])
chk("3 SHAP meta", f"top-5% gene list overlap (of {ntop})", ntop, len(top_h & top_o), "count")

# DE meta-analysis genes (Fig. 7): how many of the measured 141 fall in the SHAP top 5%
pub = pd.read_csv(W / "published_meta.csv").drop_duplicates("Gene").set_index("Gene")
p141 = set(pub.index[pub.Tier.astype(str).isin(["1.0", "2.0"]) & pub.m3_pass.astype(bool)]) & set(g.index)
pct = g.mu.rank(ascending=False, pct=True) * 100
chk("3 SHAP meta", "DE-meta genes measured", K["repo_141_in_top5pct"][1], len(p141), "exact")
chk("3 SHAP meta", "DE-meta genes in SHAP top 5% (Fig 7)", K["repo_141_in_top5pct"][0],
    int((pct[list(p141)] <= 5).sum()), "count")

# ---------------- 4. split-half replication (Table S2, Fig 3a/4a) ----------------
z = np.load(R / "split_half_scores.npz")
genes = z["genes"]
G = len(genes)
q5 = int(G * 0.05)
nsplit = len({k.split("_")[0] for k in z.files if k != "genes"})


def shared(a, b, n):
    return len(set(np.argsort(-a)[:n]) & set(np.argsort(-b)[:n]))


ov = {m: [shared(z[f"{k}_{a}"], z[f"{k}_{b}"], q5) for k in range(nsplit)]
      for m, (a, b) in {"single": ("pa", "pb"), "cross": ("xa", "xb")}.items()}
sh = K["split_half"]
chk("4 split-half", "number of splits", sh["splits"], nsplit, "exact")
chk("4 split-half", "top-5% size", sh["top5pct_size"], q5, "exact")
chk("4 split-half", "median shared, single-cohort", sh["single_cohort_median"], float(np.median(ov["single"])), "count")
chk("4 split-half", "median shared, cross-cohort", sh["cross_cohort_median"], float(np.median(ov["cross"])), "count")
rep = pd.read_csv(R / "split_half_gene_replication.csv", index_col=0)
REP = set(rep.index[rep["cross-cohort"] >= 0.7])
t2 = pd.read_csv(T / "Table2_replicated_genes.csv")
chk("4 split-half", "replicated genes (>=70%), cross-cohort", sh["replicated_genes_ge70pct"], len(REP), "count")
chk("4 split-half", "replicated genes (>=70%), single-cohort", sh["replicated_genes_single_cohort_ge70pct"],
    int((rep["per-cohort"] >= 0.7).sum()), "count")
same = set(t2.gene) & REP
rows.append(dict(section="4 split-half", metric="published 21 genes also replicated in rerun",
                 published=len(t2), rerun=len(same), match=len(same) == len(t2)))
extra, missing = sorted(REP - set(t2.gene)), sorted(set(t2.gene) - REP)
if extra or missing:
    rows.append(dict(section="4 split-half", metric="gene-list differences",
                     published="missing in rerun: " + ", ".join(missing), rerun="new in rerun: " + ", ".join(extra),
                     match=False))

# ---------------- 5. permutation null and FDR (Table S4, Fig 6) ----------------
pf = json.load(open(R / "permutation_fdr_summary.json"))
pk = K["permutation_calibrated_FDR"]
chk("5 permutation", "permutations", pk["n_permutations"], pf["n_permutations"], "exact")
chk("5 permutation", "genes q < 0.05", pk["genes_q_lt_005"], pf["genes_q_lt_005"], "count")
chk("5 permutation", "genes q < 0.10", pk["genes_q_lt_010"], pf["genes_q_lt_010"], "count")
for cut in ["p<0.001", "p<0.01"]:
    chk("5 permutation", f"real genes {cut}", pk["counts"][cut]["real"], pf["counts"][cut]["real"], "count")
    chk("5 permutation", f"null mean genes {cut}", pk["counts"][cut]["null_mean"], pf["counts"][cut]["null_mean"], "count")
pfdr = pd.read_csv(R / "permutation_fdr.csv", index_col=0)
chk("5 permutation", "published 21 genes with q < 0.05", int(sum(v < 0.05 for v in pk["replicated_genes_q"].values())),
    int((pfdr.q_permutation.reindex(t2.gene) < 0.05).sum()), "count")

# ---------------- 6. external validation (AMP-AD) ----------------
EVF = R / "external_validation.json"
if not EVF.exists():
    rows.append(dict(section="6 AMP-AD", metric="external_validation.json missing (Agora download failed)",
                     published="", rerun="not run", match=None))
else:
    ev = json.load(open(EVF))
    ka, oa = K["external_validation"]["ampad"], ev["ampad"]
    chk("6 AMP-AD", "genes compared", ka["n_genes_compared"], oa["n_genes_compared"], "count")
    chk("6 AMP-AD", "base rate", ka["base_rate"], oa["base_rate"])
    chk("6 AMP-AD", "precision top 5%, cross-cohort", ka["precision_top_cross_cohort"], oa["precision_top_cross_cohort"])
    chk("6 AMP-AD", "precision top 5%, DE meta", ka["precision_top_DE_meta"], oa["precision_top_DE_meta"])
    chk("6 AMP-AD", "replicated genes confirmed, same direction", ka["replicated_confirmed_same_direction"],
        oa["replicated_confirmed_same_direction"], "count")
    chk("6 AMP-AD", "not confirmed", ", ".join(ka["not_confirmed"]), ", ".join(oa["not_confirmed"]), "exact")

# ---------------- report ----------------
rep_df = pd.DataFrame(rows)
rep_df.to_csv(R.parent / "compare_report.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 200)
print(rep_df.to_string(index=False))
scored = rep_df[rep_df.match.notna()]
print(f"\nMATCHED {int(scored.match.sum())} of {len(scored)} checks")
for s, d in scored.groupby("section"):
    print(f"  {s:18s} {int(d.match.sum())}/{len(d)}")

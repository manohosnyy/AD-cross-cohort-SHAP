#!/usr/bin/env python
"""Analysis 3: sensitivity of the headline results to removing GSE48350 (probable batch shortcut; single-cohort AUROC 0.952
with near-zero canonical DE). Compares results_v2 (8 cohorts) with results_no48350 (7 cohorts, same code otherwise).
Split-half without GSE48350 = 20 of the 35 possible 4-vs-3 splits (C(6,3): the anchor cohort GSE132903 is fixed in the four-cohort half),
so replication fractions are over 20 splits, not 35; overlap sizes are not strictly comparable with 4-vs-4 splits.
No permutations were run for the 7-cohort analysis, so nominal p-value counts are shown instead of permutation q.
Usage: python -I a3_without_gse48350.py <work_dir> <results_v2> <results_no48350> <tables_dir> <out_csv>"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

W, R8, R7, T = (Path(a) for a in sys.argv[1:5])
OUT = sys.argv[5]
t2 = pd.read_csv(T / "Table2_replicated_genes.csv").gene.tolist()
g8 = pd.read_csv(R8 / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
g7 = pd.read_csv(R7 / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
rep8 = pd.read_csv(R8 / "split_half_gene_replication.csv", index_col=0)
rep7 = pd.read_csv(R7 / "split_half_gene_replication.csv", index_col=0)
mr8, mr7 = pd.read_csv(R8 / "model_recall.csv"), pd.read_csv(R7 / "model_recall.csv")
am = pd.read_csv(W / "ampad_agora_DE_summary.csv", index_col=0)
pub = pd.read_csv(W / "published_meta.csv").drop_duplicates("Gene").set_index("Gene")
P141 = set(pub.index[pub.Tier.astype(str).isin(["1.0", "2.0"]) & pub.m3_pass.astype(bool)])

U = g8.index.intersection(g7.index)
pct8 = g8.mu.rank(ascending=False, pct=True) * 100
pct7 = g7.mu.rank(ascending=False, pct=True) * 100
ntop = int(round(len(U) * 0.05))
top8 = set(g8.loc[U, "mu"].sort_values(ascending=False).index[:ntop])
top7 = set(g7.loc[U, "mu"].sort_values(ascending=False).index[:ntop])


def ampad_prec(g):
    Ua = g.index.intersection(am.index)
    lab = am.loc[Ua, "ampad_hit"].astype(bool)
    n = int(round(len(g) * 0.05))
    return round(float(lab[g.mu.loc[Ua].sort_values(ascending=False).index[:n]].mean()), 3), round(float(lab.mean()), 3)


def perf(mr, kind):
    d = mr[mr.analysis.str.startswith(kind)].set_index("cohort")
    return d.auroc


rows = []
add = lambda sec, m, a, b: rows.append(dict(section=sec, metric=m, with_GSE48350=a, without_GSE48350=b))
# performance on the 7 shared held-out cohorts
p8, p7 = perf(mr8, "cross-cohort ridge"), perf(mr7, "cross-cohort ridge")
c8, c7 = perf(mr8, "cross-cohort, 6 cell"), perf(mr7, "cross-cohort, 6 cell")
for c in p7.index:
    add("held-out AUROC, genes", c, round(p8.get(c, np.nan), 3), round(p7[c], 3))
for c in ["ALL (pooled)"]:
    add("held-out AUROC, cell scores only", c, round(c8[c], 3), round(c7[c], 3))
# gene ranking
add("SHAP ranking", "Spearman of per-gene effect, 8 vs 7 cohorts", 1.0, round(stats.spearmanr(g8.loc[U, "mu"], g7.loc[U, "mu"]).statistic, 3))
add("SHAP ranking", f"top-5% genes shared (of {ntop})", ntop, len(top8 & top7))
add("SHAP ranking", "genes with nominal p < 0.001", int((g8.p < 0.001).sum()), int((g7.p < 0.001).sum()))
add("SHAP ranking", "genes with nominal p < 0.01", int((g8.p < 0.01).sum()), int((g7.p < 0.01).sum()))
pm = sorted(P141 & set(U))
add("agreement with DE meta", f"DE-meta genes in SHAP top 5% (of {len(pm)})", int((pct8[pm] <= 5).sum()), int((pct7[pm] <= 5).sum()))
a8, b8 = ampad_prec(g8); a7, b7 = ampad_prec(g7)
add("AMP-AD", f"precision of SHAP top 5% (base rate {b8:.3f})", a8, a7)
# the 21 replicated genes
add("21 replicated genes", "in SHAP top 5%", int((pct8[t2] <= 5).sum()), int((pct7[t2] <= 5).sum()))
add("21 replicated genes", "in SHAP top 1%", int((pct8[t2] <= 1).sum()), int((pct7[t2] <= 1).sum()))
add("21 replicated genes", "median SHAP rank percentile", round(pct8[t2].median(), 2), round(pct7[t2].median(), 2))
add("21 replicated genes", "same SHAP direction", 21, int((np.sign(g8.loc[t2, "direction"]) == np.sign(g7.loc[t2, "direction"])).sum()))
add("21 replicated genes", "replicated in >=70% of splits", int((rep8.loc[t2, "cross-cohort"] >= 0.7).sum()),
    int((rep7.loc[t2, "cross-cohort"] >= 0.7).sum()))
add("21 replicated genes", "replicated in >=50% of splits", int((rep8.loc[t2, "cross-cohort"] >= 0.5).sum()),
    int((rep7.loc[t2, "cross-cohort"] >= 0.5).sum()))
# split-half overall
add("split-half (35 4v4 vs 20 4v3)", "genes replicated >=70%, cross-cohort", int((rep8["cross-cohort"] >= 0.7).sum()),
    int((rep7["cross-cohort"] >= 0.7).sum()))
add("split-half (35 4v4 vs 20 4v3)", "genes replicated >=70%, single-cohort", int((rep8["per-cohort"] >= 0.7).sum()),
    int((rep7["per-cohort"] >= 0.7).sum()))
z7 = np.load(R7 / "split_half_scores.npz")
K = len({k.split("_")[0] for k in z7.files if k != "genes"})
q5 = int(len(z7["genes"]) * 0.05)
sh = lambda a, b: len(set(np.argsort(-a)[:q5]) & set(np.argsort(-b)[:q5]))
add("split-half (35 4v4 vs 20 4v3)", "median top-5% shared, single-cohort", 51.0, float(np.median([sh(z7[f"{k}_pa"], z7[f"{k}_pb"]) for k in range(K)])))
add("split-half (35 4v4 vs 20 4v3)", "median top-5% shared, cross-cohort", 69.0, float(np.median([sh(z7[f"{k}_xa"], z7[f"{k}_xb"]) for k in range(K)])))

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False))
lost = [x for x in t2 if rep7.loc[x, "cross-cohort"] < 0.7]
new = sorted(set(rep7.index[rep7["cross-cohort"] >= 0.7]) - set(t2))
print("\nher 21 genes below 70% without GSE48350:", {x: round(rep7.loc[x, "cross-cohort"], 2) for x in lost})
print("newly replicated (>=70%) without GSE48350:", new)
print("rank percentile of the 21, 8 vs 7 cohorts:\n",
      pd.DataFrame({"pct_8": pct8[t2].round(2), "pct_7": pct7[t2].round(2), "rep_8": rep8.loc[t2, "cross-cohort"].round(2),
                    "rep_7": rep7.loc[t2, "cross-cohort"].round(2)}).to_string())

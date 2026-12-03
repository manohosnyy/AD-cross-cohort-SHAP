#!/usr/bin/env python
"""Permutation-calibrated FDR for the cross-cohort SHAP meta-analysis (SAM-style).
For a p-value cutoff t:  FDR(t) = mean over permutations of #(null p <= t)  /  #(real p <= t)   (pi0 = 1, conservative)
Each gene's q-value is the smallest FDR(t) over cutoffs t >= its own p (monotone).
When no permuted p-value reaches a cutoff, the expected false count is set to 1/n_permutations (upper bound).
Null p-values come from the full cross-cohort pipeline re-run with diagnosis labels shuffled within each cohort.
Usage: python perm_fdr.py <results_v2_dir>"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

R2 = Path(sys.argv[1])
g = pd.read_csv(R2 / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
z = np.load(R2 / "permutation_null_pvalues.npz")
P0, genes = z["P"].astype(float), z["genes"]
p = g.p.reindex(genes).values
nperm = P0.shape[0]

order = np.argsort(p)
ps = p[order]
null_sorted = np.sort(P0.ravel())
R = np.arange(1, len(ps) + 1)                                   # real genes with p <= ps[i]
V = np.searchsorted(null_sorted, ps, side="right") / nperm       # expected false calls at that cutoff
V = np.maximum(V, 1.0 / nperm)        # never claim zero: at least one false call across all permutations
fdr = np.minimum(1.0, V / R)
q_sorted = np.minimum.accumulate(fdr[::-1])[::-1]
q = np.empty_like(q_sorted)
q[order] = q_sorted

out = pd.DataFrame({"p": p, "q_permutation": q, "q_BH_parametric": g.FDR.reindex(genes).values}, index=genes)
out.index.name = "gene"
out = out.sort_values("p")
out.to_csv(R2 / "permutation_fdr.csv")

rep = pd.read_csv(R2 / "split_half_gene_replication.csv", index_col=0)
REP = rep.index[rep["cross-cohort"] >= 0.7].tolist()
cut = {f"p<{t}": dict(real=int((p <= t).sum()), null_mean=round(float((P0 <= t).sum(1).mean()), 2),
                      null_max=int((P0 <= t).sum(1).max())) for t in [1e-4, 1e-3, 1e-2]}
summ = dict(n_permutations=int(nperm),
            genes_q_lt_005=int((q < 0.05).sum()), genes_q_lt_010=int((q < 0.10).sum()), genes_q_lt_020=int((q < 0.20).sum()),
            counts=cut,
            null_calibration=dict(expected_p_lt_001_if_uniform=round(0.01 * len(p)), observed_null_mean=cut["p<0.01"]["null_mean"]),
            replicated_genes_q={x: round(float(out.loc[x, "q_permutation"]), 3) for x in REP},
            replicated_genes_q_lt_010=int(sum(out.loc[x, "q_permutation"] < 0.10 for x in REP)))
json.dump(summ, open(R2 / "permutation_fdr_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
print(out.head(25).round(4).to_string())

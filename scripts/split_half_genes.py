#!/usr/bin/env python
"""Per-gene split-half replication: the fraction of the 35 disjoint 4-vs-4 cohort splits in which a gene is in the
top 5% of BOTH halves, for single-cohort and cross-cohort SHAP rankings (reads split_half_scores.npz).
Usage: python split_half_genes.py <results_dir>"""
import sys
import numpy as np
import pandas as pd

R = sys.argv[1]
z = np.load(f"{R}/split_half_scores.npz")
genes = z["genes"]
G = len(genes)
K = len({k.split("_")[0] for k in z.files if k != "genes"})
q = int(G * 0.05)
out = {}
for m, (a, b) in {"per-cohort": ("pa", "pb"), "cross-cohort": ("xa", "xb")}.items():
    both = np.zeros(G)
    for k in range(K):
        ta = np.zeros(G, bool); ta[np.argsort(-z[f"{k}_{a}"])[:q]] = True
        tb = np.zeros(G, bool); tb[np.argsort(-z[f"{k}_{b}"])[:q]] = True
        both += ta & tb
    out[m] = pd.Series(both / K, index=genes)
pd.DataFrame(out).to_csv(f"{R}/split_half_gene_replication.csv")
print("replicated genes (>=70% of splits):", {m: int((v >= 0.7).sum()) for m, v in out.items()})

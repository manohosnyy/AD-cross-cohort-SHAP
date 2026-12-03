#!/usr/bin/env python
"""Analysis 4: does the split-half comparison (cross-cohort vs single-cohort SHAP) depend on how the ridge penalty
is chosen? Compares the published design (penalty tuned by inner CV, separately for every single-cohort model and
every cross-cohort fit) with runs where one fixed penalty is used for both arms. All runs: 8 cohorts, 35 4-vs-4 splits.
Inputs are the results folders written by split_half_stability.py + split_half_genes.py (see run_sensitivity.sh).
Usage: python -I a4_penalty_sensitivity.py <tables_dir> <out_csv> <label>=<results_dir> [<label>=<results_dir> ...]"""
import sys
import numpy as np
import pandas as pd

t2 = pd.read_csv(f"{sys.argv[1]}/Table2_replicated_genes.csv").gene.tolist()
rows = []
for arg in sys.argv[3:]:
    label, R = arg.rsplit("=", 1)          # labels may contain "=", paths do not
    z = np.load(f"{R}/split_half_scores.npz")
    q = int(len(z["genes"]) * 0.05)
    K = len({k.split("_")[0] for k in z.files if k != "genes"})
    top = lambda a: set(np.argsort(-a)[:q])
    s = [len(top(z[f"{k}_pa"]) & top(z[f"{k}_pb"])) for k in range(K)]
    x = [len(top(z[f"{k}_xa"]) & top(z[f"{k}_xb"])) for k in range(K)]
    rep = pd.read_csv(f"{R}/split_half_gene_replication.csv", index_col=0)
    rows.append(dict(penalty=label, single_median_shared=np.median(s), cross_median_shared=np.median(x),
                     cross_wins_splits=f"{sum(a > b for a, b in zip(x, s))}/{K}",
                     single_replicated_ge70=int((rep["per-cohort"] >= .7).sum()),
                     cross_replicated_ge70=int((rep["cross-cohort"] >= .7).sum()),
                     her21_still_ge70=int((rep.reindex(t2)["cross-cohort"] >= .7).sum())))
d = pd.DataFrame(rows)
d.to_csv(sys.argv[2], index=False)
print(f"top-5% = {q} genes; chance overlap ~{q * q / len(z['genes']):.0f}\n" + d.to_string(index=False))

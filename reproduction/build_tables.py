#!/usr/bin/env python
"""Rebuild the paper tables (Table 1, Table 2, Tables S1-S4) from the raw outputs of run_all.sh, as a stand-in for the
original table-building code (not part of this package), and diff each cell against the published tables.
Region labels in Table 1 are hand-written in the published table and are copied from it, not recomputed.
Usage: python -I build_tables.py <work_dir> <results_v2_dir> <tables_dir> <out_dir>"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

W, R, H, O = (Path(a) for a in sys.argv[1:5])
O.mkdir(parents=True, exist_ok=True)
ORDER = ["GSE15222", "GSE132903", "GSE118553", "GSE109887", "GSE48350", "GSE29378", "GSE36980", "GSE122063"]

# ---------- Table 1 ----------
pub1 = pd.read_csv(H / "Table1_cohorts.csv").set_index("cohort")
t1 = []
for c in ORDER:
    m = pd.read_csv(W / "cohorts" / c / "metadata.csv", index_col=0)
    s = json.load(open(W / "cohorts" / c / "summary.json"))
    t1.append(dict(cohort=c, region=pub1.loc[c, "region"], n_AD=int((m.Group == "AD").sum()),
                   n_control=int((m.Group == "Control").sum()), n_samples=len(m), n_genes_measured=s["n_genes"],
                   median_age=round(float(m.Age.median()), 1),
                   pct_male=round(100 * float((m.Sex.astype(str).str.upper().str[0] == "M").mean()), 1)))
t1 = pd.DataFrame(t1)

# ---------- Table S1 ----------
mr = pd.read_csv(R / "model_recall.csv")
gm = mr[mr.analysis.str.startswith("cross-cohort ridge")].set_index("cohort")
cm = mr[mr.analysis.str.contains("cell scores only")].set_index("cohort")
s1 = gm.loc[ORDER + ["ALL (pooled)"], ["n", "n_AD", "auroc", "recall", "specificity", "precision", "balanced_accuracy"]].copy()
s1["auroc_cell_scores_only"] = cm.auroc
s1 = s1.round(3).rename_axis("heldout_cohort").reset_index()

# ---------- Table S3 and Table 2 ----------
g = pd.read_csv(R / "shap_meta_genes_Ridge_celladj.csv", index_col=0)
q = pd.read_csv(R / "permutation_fdr.csv", index_col=0).q_permutation
rep = pd.read_csv(R / "split_half_gene_replication.csv", index_col=0)
am = pd.read_csv(W / "ampad_agora_DE_summary.csv", index_col=0)
s3 = pd.DataFrame(index=g.index)
s3["shap_meta_effect"], s3["shap_meta_se"], s3["shap_meta_p"] = g.mu, g.se, g.p
s3["shap_meta_FDR_BH_parametric"], s3["shap_meta_q_permutation"] = g.FDR, q.reindex(g.index)
s3["I2"], s3["cohorts_same_sign_of_8"] = g.I2, g.n_same_sign
s3["direction_high_expression_pushes_to"] = np.where(g.direction > 0, "AD", "control")
s3["shap_rank"] = g.mu.rank(ascending=False, method="first").astype(int)
s3["replication_cross_cohort_pct_splits"] = (100 * rep["cross-cohort"]).round(1).reindex(g.index)
s3["replication_single_cohort_pct_splits"] = (100 * rep["per-cohort"]).round(1).reindex(g.index)
s3["ampad_regions_significant_of_8"] = am.n_sig_same.reindex(g.index).astype(float)
amd = np.where(am.n_sig_same == 0, "no significant change", np.where(am.ampad_dir > 0, "up in AD", "down in AD"))
s3["ampad_direction"] = pd.Series(amd, index=am.index).reindex(g.index)
s3["ampad_AD_gene"] = am.ampad_hit.reindex(g.index)
s3["in_repo_141_DE_genes"] = g.in_PUB141
s3["repo_DE_meta_logFC"], s3["repo_DE_meta_FDR"] = g.DE_logFC_meta, g.DE_FDR
for c in ORDER:
    s3[f"shap_effect_{c}"] = g[f"d_{c}"]
s3 = s3.sort_values("shap_rank").rename_axis("gene")
t2 = s3[s3.replication_cross_cohort_pct_splits >= 70].copy()
dirmap = {"AD": 1, "control": -1}
t2["confirmed_in_AMPAD_same_direction"] = [bool(r.ampad_AD_gene) and
                                           ((r.ampad_direction == "up in AD") == (dirmap[r.direction_high_expression_pushes_to] > 0))
                                           for r in t2.itertuples()]
t2 = t2[[c for c in t2.columns if not c.startswith("shap_effect_")]]

# ---------- Tables S2 and S4 ----------
sh = pd.read_csv(R / "split_half_stability.csv")
z = np.load(R / "split_half_scores.npz")
G = len(z["genes"]); q5 = int(G * 0.05)
top = lambda a, n: set(np.argsort(-a)[:n])
s2 = []
for k, d in sh.groupby("split"):
    d = d.set_index("method")
    s2.append(dict(split=k, half_A=d.half_A.iloc[0], half_B=d.half_B.iloc[0],
                   single_cohort_top5pct_shared=len(top(z[f"{k}_pa"], q5) & top(z[f"{k}_pb"], q5)),
                   single_cohort_top100_shared=int(d.loc["per-cohort", "top100_overlap"]),
                   cross_cohort_top5pct_shared=len(top(z[f"{k}_xa"], q5) & top(z[f"{k}_xb"], q5)),
                   cross_cohort_top100_shared=int(d.loc["cross-cohort", "top100_overlap"])))
s2 = pd.DataFrame(s2)
s4 = pd.read_csv(R / "permutation_null.csv")[["perm", "genes_p_below_0001", "genes_p_below_001", "mean_auroc"]]

# ---------- write and diff ----------
mine = {"Table1_cohorts.csv": (t1, "cohort"), "TableS1_heldout_performance.csv": (s1, "heldout_cohort"),
        "Table2_replicated_genes.csv": (t2.reset_index(), "gene"), "TableS3_shap_meta_all_genes.csv": (s3.reset_index(), "gene"),
        "TableS2_split_half_replication.csv": (s2, "split"), "TableS4_permutation_null.csv": (s4, "perm")}
report = []
for name, (df, key) in mine.items():
    df.to_csv(O / name, index=False)
    h = pd.read_csv(H / name)
    a, b = df.set_index(key), h.set_index(key)
    a.index, b.index = a.index.astype(str), b.index.astype(str)
    rows_ok = set(a.index) == set(b.index)
    cols_missing = sorted(set(b.columns) - set(a.columns))
    bad = []
    for col in b.columns.intersection(a.columns):
        x, y = a[col].reindex(b.index), b[col]
        if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
            xv, yv = pd.to_numeric(x, errors="coerce").astype(float), y.astype(float)
            diff = ~(np.isclose(xv, yv, rtol=1e-6, atol=1e-9) | (xv.isna() & yv.isna()))
        else:
            diff = x.astype(str).str.lower() != y.astype(str).str.lower()
        if diff.any():
            bad.append(f"{col} ({int(diff.sum())} cells, e.g. {diff[diff].index[0]}: ours={x[diff].iloc[0]} published={y[diff].iloc[0]})")
    report.append(dict(table=name, rows=len(b), same_rows=rows_ok, columns=len(b.columns),
                       columns_we_cannot_build=", ".join(cols_missing) or "-",
                       mismatching_columns="; ".join(bad) or "none"))
rep_df = pd.DataFrame(report)
rep_df.to_csv(O / "table_diff_report.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 200)
print(rep_df.to_string(index=False))
